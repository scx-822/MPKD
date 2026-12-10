"""Evaluate sparse post-KD edits of ResNet20's last convolution on CIFAR-100."""

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torchvision.transforms.functional import gaussian_blur

from mdistiller.distillers.KD import kd_loss
from tools.targeted_weight_edit import (
    BATCH_SIZE,
    STUDENT,
    TEACHER,
    TEMPERATURE,
    data_split,
    load_data,
    load_model,
    normalize,
    percentage,
)


SIGMA = 0.6
REGRESSION_CAPS = (0.25, 0.5)
SCALES = (0.0, 0.0625, 0.125, 0.1875, 0.25, 0.375, 0.5, 0.625, 0.75, 1.0)
FINE_SCALES = tuple(i / 64 for i in range(17)) + SCALES[5:]
PARAMETER = "layer3.2.conv2.weight"


class LastConvolution:
    def __init__(self, model):
        self.model = model.requires_grad_(False).eval()
        self.block = model.layer3[-1]
        if self.block.downsample is not None:
            raise ValueError("Expected an identity shortcut in the last block.")
        self.weight = self.block.conv2.weight.detach().contiguous()

    def logits(self, inputs, delta=None):
        activated, residual = inputs
        weight = self.weight if delta is None else self.weight + delta.reshape_as(self.weight)
        out = F.conv2d(activated, weight, padding=1)
        pooled = self.model.avgpool((self.block.bn2(out) + residual).relu()).flatten(1)
        return self.model.fc(pooled)

    @torch.no_grad()
    def cache(self, images, blurred=False, teacher=None):
        activations, shortcuts, logits, teacher_logits = [], [], [], []
        device = self.weight.device
        for batch in images.split(BATCH_SIZE):
            batch = batch.to(device=device, dtype=torch.float32) / 255
            if blurred:
                batch = gaussian_blur(batch, [7, 7], [SIGMA, SIGMA])
            images_normalized = normalize(batch).contiguous(memory_format=torch.channels_last)
            student = self.model
            residual = student.relu(student.bn1(student.conv1(images_normalized)))
            residual, _ = student.layer1(residual)
            residual, _ = student.layer2(residual)
            for block in list(student.layer3)[:-1]:
                residual = block(residual)
            activated = self.block.bn1(self.block.conv1(residual)).relu()
            batch_logits = self.logits((activated, residual))
            if not logits:
                torch.testing.assert_close(batch_logits, student(images_normalized)[0], atol=2e-5, rtol=2e-5)
            activations.append(activated)
            shortcuts.append(residual)
            logits.append(batch_logits)
            if teacher is not None:
                teacher_logits.append(teacher(images_normalized)[0])
        return (torch.cat(activations), torch.cat(shortcuts)), torch.cat(logits), (
            torch.cat(teacher_logits) if teacher is not None else None
        )


def take(inputs, indices):
    return tuple(tensor[indices] for tensor in inputs)


def decision_margin(logits, labels):
    truth = logits.gather(1, labels[:, None]).squeeze(1)
    competing = logits.masked_fill(F.one_hot(labels, logits.size(1)).bool(), -torch.inf).amax(1)
    return truth - competing


def repair_loss(logits, labels):
    return (0.1 - decision_margin(logits, labels)).relu()


def retention_sensitivity(tail, inputs, logits, generator):
    delta = torch.zeros(tail.weight.numel(), device=tail.weight.device, requires_grad=True)
    predictions = logits.topk(2, dim=1).indices
    margins = logits.gather(1, predictions).diff(dim=1).neg().squeeze(1)
    inverse_gap = (1 + margins).reciprocal()
    current = tail.logits(inputs, delta).gather(1, predictions).diff(dim=1).squeeze(1)
    # Random signs estimate the diagonal of the sum of squared per-example gradients.
    probes = 24
    diagonal = torch.zeros_like(delta)
    for i in range(probes):
        signs = torch.randint(0, 2, current.shape, device=delta.device, generator=generator) * 2 - 1
        (gradient,) = torch.autograd.grad(
            current, delta, signs * inverse_gap, retain_graph=i < probes - 1
        )
        diagonal += gradient.square()
    return diagonal / (probes * len(logits))


def localized_indices(tail, inputs, labels, sensitivity, budget):
    delta = torch.zeros(tail.weight.numel(), device=tail.weight.device, requires_grad=True)
    margins = repair_loss(tail.logits(inputs, delta), labels)
    (gradient,) = torch.autograd.grad(margins.mean(), delta)
    risk = sensitivity + (0.1 * sensitivity.mean()).clamp_min(1e-12)
    return (gradient.abs() / risk.sqrt()).topk(budget).indices, gradient.abs().topk(budget).indices


@torch.no_grad()
def refresh_retention(tail, candidates, delta, selection):
    selected_inputs, selected_logits = [], []
    for inputs, logits in candidates:
        count = min(512, len(logits))
        if selection == "resample":
            indices = torch.arange(count, device=logits.device)
        else:
            predicted = logits.argmax(1)
            margin = decision_margin(logits, predicted)
            score = -margin
            if selection == "risk":
                scores = []
                for start in range(0, len(logits), BATCH_SIZE):
                    batch = slice(start, start + BATCH_SIZE)
                    updated = tail.logits(take(inputs, batch), delta)
                    scores.append(0.9 * margin[batch] - decision_margin(updated, predicted[batch]))
                score = torch.cat(scores)
            priority = score.argsort(descending=True, stable=True)[:count // 2]
            available = torch.ones(len(logits), dtype=torch.bool, device=logits.device)
            available[priority] = False
            rest = available.nonzero(as_tuple=True)[0][:count - len(priority)]
            indices = torch.stack((priority, rest[:len(priority)]), dim=1).flatten()
            indices = torch.cat((indices, rest[len(priority):]))
        selected_inputs.append(take(inputs, indices))
        selected_logits.append(logits[indices])
    return interleave_retention(selected_inputs, selected_logits)


def fit_edit(tail, inputs, labels, teacher_logits, keep, indices, method, steps, norm_cap,
             guard=False, refresh=None, candidates=None):
    values = torch.zeros(len(indices), device=tail.weight.device, requires_grad=True)
    optimizer = torch.optim.Adam([values], lr=norm_cap / len(indices)**0.5 / 8)
    if method == "flip":
        base_gap = -decision_margin(tail.logits(inputs), labels)
        flip_temperature = (0.4 * base_gap).clamp_min(0.15)
    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        delta = torch.zeros_like(tail.weight).flatten().scatter(0, indices, values)
        if refresh and step == 10:
            keep = refresh_retention(tail, candidates, delta.detach(), refresh)
        updated = tail.logits(inputs, delta)
        if method == "label":
            target_loss = F.cross_entropy(updated, labels)
        elif method == "kd":
            target_loss = 0.1 * F.cross_entropy(updated, labels) + 0.9 * kd_loss(
                updated, teacher_logits, TEMPERATURE
            )
        elif method == "flip":
            target_loss = ((0.05 - decision_margin(updated, labels)) / flip_temperature).sigmoid().mean()
        else:
            error = repair_loss(updated, labels)
            target_loss = F.smooth_l1_loss(error, torch.zeros_like(error))
        offset = (step * 64) % len(keep[1])
        keep_batch = slice(offset, offset + 64)
        kept = tail.logits(take(keep[0], keep_batch), delta)
        base = keep[1][keep_batch]
        restore = kd_loss(kept, base, 1.0)
        loss = target_loss + 2.0 * restore
        if guard:
            protected = base.argmax(1)
            margin = decision_margin(base, protected).clamp_min(0)
            remaining = decision_margin(kept, protected)
            loss = loss + 4 * ((0.9 * margin - remaining).relu() / (1 + margin)).square().mean()
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            values.mul_((norm_cap / values.norm().clamp_min(1e-12)).clamp(max=1))
    assert values.norm().item() <= norm_cap * 1.00001
    assert values.isfinite().all()
    return torch.zeros_like(tail.weight).flatten().scatter(0, indices, values.detach())


def retention_candidates(clean, blurred, labels, generator, limit):
    data = []
    for inputs, logits, _ in (clean, blurred):
        eligible = logits.argmax(1).eq(labels).nonzero(as_tuple=True)[0]
        indices = eligible[torch.randperm(len(eligible), device=labels.device, generator=generator)[:limit]]
        data.append((take(inputs, indices), logits[indices]))
    return data


def interleave_retention(inputs, logits):
    total = len(logits[0]) + len(logits[1])
    common = min(len(logits[0]), len(logits[1]))
    device = logits[0].device
    order = torch.stack((torch.arange(common, device=device),
                         len(logits[0]) + torch.arange(common, device=device)), dim=1).flatten()
    order = torch.cat((order, torch.arange(common, len(logits[0]), device=device),
                       torch.arange(len(logits[0]) + common, total, device=device)))
    return tuple(torch.cat(parts)[order] for parts in zip(*inputs, strict=True)), torch.cat(logits)[order]


def positive_retention(clean, blurred, labels, generator):
    data = retention_candidates(clean, blurred, labels, generator, 512)
    inputs = tuple(torch.cat((a, b)) for a, b in zip(data[0][0], data[1][0], strict=True))
    logits = torch.cat((data[0][1], data[1][1]))
    order = torch.randperm(len(logits), device=labels.device, generator=generator)
    return take(inputs, order), logits[order]


@torch.no_grad()
def evaluate(tail, weights, clean, blurred, labels, target, confuser):
    outcomes = {}
    before_clean = clean[1].argmax(1)
    before_blur = blurred[1].argmax(1)
    target_errors = labels.eq(target) & before_blur.eq(confuser)
    correct_clean = before_clean.eq(labels)
    correct_blur = before_blur.eq(labels)
    clean_confuser = correct_clean & labels.eq(confuser)
    blur_confuser = correct_blur & labels.eq(confuser)
    for scale, delta in weights.items():
        if scale:
            after = [
                torch.cat([
                    tail.logits(take(inputs, slice(start, start + BATCH_SIZE)), delta).argmax(1)
                    for start in range(0, len(labels), BATCH_SIZE)
                ])
                for inputs, _, _ in (clean, blurred)
            ]
        else:
            after = before_clean, before_blur
        clean_correct, blur_correct = (prediction.eq(labels) for prediction in after)
        outcomes[str(scale)] = {
            "target_errors": int(target_errors.sum()),
            "repaired": int(blur_correct[target_errors].sum()),
            "clean_top1": percentage(clean_correct),
            "blur_top1": percentage(blur_correct),
            "clean_regression_pct": percentage(~clean_correct[correct_clean]),
            "blur_regression_pct": percentage(~blur_correct[correct_blur]),
            "clean_confuser_correct": int(clean_confuser.sum()),
            "blur_confuser_correct": int(blur_confuser.sum()),
            "clean_confuser_regressed": int((clean_confuser & ~clean_correct).sum()),
            "blur_confuser_regressed": int((blur_confuser & ~blur_correct).sum()),
            "blur_non_target_prediction_change_pct": percentage(
                after[1][~target_errors].ne(before_blur[~target_errors])
            ),
            "delta_norm": float(delta.norm()),
        }
    return outcomes


def pool(rows):
    target_errors = sum(row["target_errors"] for row in rows)
    repaired = sum(row["repaired"] for row in rows)
    metrics = {key: round(sum(row[key] for row in rows) / len(rows), 6) for key in (
        "clean_top1", "blur_top1", "clean_regression_pct", "blur_regression_pct",
        "blur_non_target_prediction_change_pct", "delta_norm"
    )}
    for key in ("clean_confuser_correct", "blur_confuser_correct",
                "clean_confuser_regressed", "blur_confuser_regressed"):
        metrics[key] = sum(row[key] for row in rows)
    return dict(metrics, repaired=repaired, target_errors=target_errors,
                repair_pct=round(100 * repaired / target_errors, 4) if target_errors else None)


def select_scale(curve, cap, confuser_cap=None):
    def allowed(row):
        if row["blur_regression_pct"] > cap or row["clean_regression_pct"] > cap:
            return False
        if confuser_cap is None:
            return True
        return all(100 * row[f"{view}_confuser_regressed"] <= confuser_cap * row[f"{view}_confuser_correct"]
                   for view in ("clean", "blur"))

    return max(
        (scale for scale, row in curve.items() if allowed(row)),
        key=lambda scale: (curve[scale]["repaired"], -float(scale)),
    )


def run(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    generator = torch.Generator(device=device).manual_seed(args.seed)
    metadata = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    if metadata.get("seed") != args.seed:
        raise ValueError("The split seed must match the KD checkpoint.")
    tail = LastConvolution(load_model(STUDENT, args.checkpoint, device))
    teacher = load_model(TEACHER, None, device).eval()
    if args.budget > tail.weight.numel():
        raise ValueError("Budget exceeds layer size.")
    norm_cap = 0.05 * tail.weight.norm().item()
    scales = FINE_SCALES if args.refine or args.boundary_retention else SCALES
    images, labels, classes = load_data(train=True)
    _, edit_ids, val_ids = data_split(labels, args.seed)
    y, y_val = labels[edit_ids].to(device), labels[val_ids].to(device)
    edit_clean = tail.cache(images[edit_ids])
    edit_blur = tail.cache(images[edit_ids], blurred=True, teacher=teacher)
    keep = positive_retention(edit_clean, edit_blur, y, generator)
    candidates = None
    if args.boundary_retention:
        candidate_generator = torch.Generator(device=device).manual_seed(args.seed + 10_000)
        candidates = retention_candidates(edit_clean, edit_blur, y, candidate_generator, 2048)
    del edit_clean
    sensitivity = retention_sensitivity(tail, take(keep[0], slice(0, 512)), keep[1][:512], generator)
    val_clean, val_blur = tail.cache(images[val_ids]), tail.cache(images[val_ids], blurred=True)
    del images, teacher
    pred = edit_blur[1].argmax(1)
    eligible = pred.ne(y) & edit_blur[2].argmax(1).eq(y)
    counts = torch.bincount(100 * y[eligible] + pred[eligible], minlength=100**2)
    pairs = counts.argsort(descending=True, stable=True)
    pairs = pairs[counts[pairs] >= 8][:args.pairs].tolist()
    if args.pair_report:
        anchor = json.loads(args.pair_report.read_text(encoding="utf-8"))
        if anchor["seed"] != args.seed:
            raise ValueError("The pair report must use the same split seed.")
        pairs = anchor.get("requested_pairs")
        if pairs is None:
            pairs = [100 * row["target"] + row["confuser"] for row in anchor["pairs"]]
        if any(counts[pair] == 0 for pair in pairs):
            raise ValueError("A matched pair has no eligible edit examples in this student.")
    if not pairs:
        raise RuntimeError("No calibration confusion pair has eight eligible examples.")
    entries, deltas = [], []
    for pair in pairs:
        target, confuser = divmod(pair, 100)
        selected = eligible & y.eq(target) & pred.eq(confuser)
        inputs, truth, teacher_logits = take(edit_blur[0], selected), y[selected], edit_blur[2][selected]
        localized, gradient_only = localized_indices(tail, inputs, truth, sensitivity, args.budget)
        methods = {
            "label_finetune": (localized, "label"),
            "kd_finetune": (localized, "kd"),
            "gradient_boundary": (gradient_only, "boundary"),
            "directed_boundary": (localized, "boundary"),
        }
        for i in range(3):
            methods[f"random_boundary_{i + 1}"] = (
                torch.randperm(tail.weight.numel(), device=device, generator=generator)[:args.budget], "boundary"
            )
        refresh = {}
        if args.boundary_retention:
            methods = {
                "gradient_label_guard": (gradient_only, "label"),
                "gradient_kd_guard": (gradient_only, "kd"),
                "directed_label_guard": (localized, "label"),
                "gradient_flip_guard": (gradient_only, "flip"),
                "directed_flip_guard": (localized, "flip"),
                "directed_flip": (localized, "flip"),
                "random_flip_guard": (methods["random_boundary_1"][0], "flip"),
            }
            refresh = {f"retention_{mode}_guard": mode for mode in ("resample", "margin", "risk")}
            methods.update({name: (gradient_only, "flip") for name in refresh})
        elif args.refine:
            methods.update({
                "gradient_label": (gradient_only, "label"),
                "directed_label_guard": (localized, "label"),
                "directed_flip": (localized, "flip"),
                "directed_flip_guard": (localized, "flip"),
                "gradient_flip_guard": (gradient_only, "flip"),
            })
            for i in range(1, 4):
                random_indices, _ = methods[f"random_boundary_{i}"]
                methods[f"random_flip_{i}_guard"] = (random_indices, "flip")
        case = {"target": target, "confuser": confuser, "classes": [classes[target], classes[confuser]],
                "edit_count": int(selected.sum()), "fit_seconds": {}, "validation": {}}
        fitted = {}
        for name, (indices, objective) in methods.items():
            if device.type == "cuda":
                torch.cuda.synchronize()
            start = time.perf_counter()
            update = fit_edit(
                tail, inputs, truth, teacher_logits, keep, indices, objective, args.steps, norm_cap,
                guard=name.endswith("_guard"), refresh=refresh.get(name), candidates=candidates,
            )
            if device.type == "cuda":
                torch.cuda.synchronize()
            case["fit_seconds"][name] = round(time.perf_counter() - start, 3)
            assert int(update.count_nonzero()) <= args.budget
            fitted[name] = update
            case["validation"][name] = evaluate(
                tail, {scale: update * scale for scale in scales}, val_clean, val_blur, y_val, target, confuser
            )
        entries.append(case)
        deltas.append(fitted)
        print(f"{classes[target]} -> {classes[confuser]} | {int(selected.sum())} edit examples", flush=True)

    curves = {
        name: {str(scale): pool([case["validation"][name][str(scale)] for case in entries]) for scale in scales}
        for name in methods
    }
    selected_scales = {
        str(cap): {name: select_scale(curve, cap) for name, curve in curves.items()}
        for cap in REGRESSION_CAPS
    }
    report = {
        "dataset": "CIFAR-100", "teacher": TEACHER, "student": STUDENT, "kd_epochs": metadata["epochs"],
        "seed": args.seed, "checkpoint": str(args.checkpoint), "blur_sigma": SIGMA, "layer": PARAMETER,
        "budget": args.budget, "layer_parameters": tail.weight.numel(), "max_delta_norm": norm_cap,
        "student_training": metadata.get("method", "kd"), "matched_pair_report": str(args.pair_report or ""),
        "boundary_retention": args.boundary_retention,
        "validation_confuser_cap_pct": args.confuser_cap,
        "steps": args.steps, "refined_objectives": args.refine, "validation_curves": curves,
        "selected_scales": selected_scales,
        "validation_at_caps": {cap: {name: curves[name][scale] for name, scale in choice.items()}
                               for cap, choice in selected_scales.items()},
        "pairs": entries,
    }
    if args.test:
        del val_clean, val_blur, edit_blur, keep, candidates
        test_images, test_labels, _ = load_data(train=False)
        test_clean = tail.cache(test_images)
        test_blur = tail.cache(test_images, blurred=True)
        test_labels = test_labels.to(device)
        for case, fitted in zip(entries, deltas, strict=True):
            case["test"] = {}
            case["local_scales"] = {
                str(cap): {name: select_scale(curve, cap, args.confuser_cap)
                           for name, curve in case["validation"].items()}
                for cap in REGRESSION_CAPS
            }
            for name, update in fitted.items():
                scales = {0.0, *(float(choice[name]) for choice in selected_scales.values()),
                          *(float(choice[name]) for choice in case["local_scales"].values())}
                case["test"][name] = evaluate(
                    tail, {scale: update * scale for scale in scales}, test_clean, test_blur,
                    test_labels, case["target"], case["confuser"]
                )
        report["test_at_validation_selected_scales"] = {
            cap: {name: pool([case["test"][name][scale] for case in entries]) for name, scale in choice.items()}
            for cap, choice in selected_scales.items()
        }
        report["test_at_pair_validation_selected_scales"] = {
            str(cap): {
                name: pool([case["test"][name][case["local_scales"][str(cap)][name]] for case in entries])
                for name in methods
            }
            for cap in REGRESSION_CAPS
        }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    with args.report.open("x", encoding="utf-8") as output:
        json.dump(report, output, indent=2)
    torch.save({
        "checkpoint": str(args.checkpoint), "layer": PARAMETER, "selected_scales": selected_scales,
        "pairs": [{"target": case["target"], "confuser": case["confuser"],
                   "updates": {name: update.reshape_as(tail.weight).cpu() for name, update in fitted.items()}}
                  for case, fitted in zip(entries, deltas, strict=True)],
    }, args.report.with_suffix(".pt"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--budget", type=int, default=512)
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--pairs", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--refine", action="store_true", help="test flip and margin retention objectives on a finer grid")
    parser.add_argument("--boundary-retention", action="store_true",
                        help="compare edit-aware retention with matched baselines")
    parser.add_argument("--pair-report", type=Path, help="reuse confusion pairs from a same-split run")
    parser.add_argument("--confuser-cap", type=float, help="add a per-pair class regression cap for test scale selection")
    parser.add_argument("--test", action="store_true", help="evaluate validation-selected scales on official test data")
    args = parser.parse_args()
    if args.report.suffix != ".json" or min(args.budget, args.steps, args.pairs) < 1:
        parser.error("Use a .json report and positive budget, steps, and pairs.")
    if args.boundary_retention and args.steps <= 10:
        parser.error("The retention refresh requires more than 10 steps.")
    if args.confuser_cap is not None and not 0 <= args.confuser_cap <= 100:
        parser.error("--confuser-cap must be in [0, 100].")
    if args.report.exists() or args.report.with_suffix(".pt").exists():
        parser.error("Output already exists.")
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    run(args)


if __name__ == "__main__":
    main()

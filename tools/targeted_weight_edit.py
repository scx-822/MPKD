"""Standard CIFAR-100 KD followed by a targeted classifier-head edit."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torchvision.datasets import CIFAR100
from torchvision.transforms.functional import gaussian_blur

from mdistiller.dataset.cifar100 import get_cifar100_test_transform, get_data_folder
from mdistiller.distillers.KD import kd_loss
from mdistiller.models.cifar import cifar_model_dict


BATCH_SIZE = 256
TEMPERATURE = 4
TEACHER = "resnet56"
STUDENT = "resnet20"
EDIT_RIDGE = 0.02
PRESERVATION_WEIGHT = 1.0


def data_split(labels, seed):
    generator = torch.Generator().manual_seed(seed)
    partitions = []
    for category in labels.unique():
        indices = (labels == category).nonzero(as_tuple=True)[0]
        partitions.append(indices[torch.randperm(len(indices), generator=generator)])
    by_class = torch.stack(partitions)
    return tuple(indices.flatten() for indices in by_class.split([350, 100, 50], dim=1))


def load_data(train):
    dataset = CIFAR100(get_data_folder(), train=train, download=False)
    return torch.from_numpy(dataset.data).permute(0, 3, 1, 2), torch.tensor(dataset.targets), dataset.classes


def load_model(name, checkpoint, device):
    constructor, default_checkpoint = cifar_model_dict[name]
    model = constructor(num_classes=100)
    if checkpoint or default_checkpoint:
        scalar = np.dtype("float64").type(0).__reduce__()[0]
        legacy_metadata = [(scalar, "numpy.core.multiarray.scalar"), np.dtype, type(np.dtype("float64")),
                           type(np.dtype("float32")), type(np.dtype("int64"))]
        with torch.serialization.safe_globals(legacy_metadata):
            state = torch.load(checkpoint or default_checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(state.get("model", state))
    return model.to(device=device, memory_format=torch.channels_last)


def normalize(images):
    values = get_cifar100_test_transform().transforms[-1]
    return (images - images.new_tensor(values.mean)[None, :, None, None]) / images.new_tensor(
        values.std
    )[None, :, None, None]


def augment(images):
    # Standard CIFAR zero-padded crop and horizontal flip, sampled per image.
    batch = images.shape[0]
    device = images.device
    offsets = torch.randint(0, 9, (2, batch, 1), device=device)
    coords = torch.arange(32, device=device)
    columns = torch.where(torch.rand(batch, 1, device=device) < 0.5, coords, 31 - coords)
    padded = F.pad(images.permute(0, 2, 3, 1), (0, 0, 4, 4, 4, 4))
    cropped = padded[
        torch.arange(batch, device=device)[:, None, None],
        (offsets[0] + coords)[:, :, None],
        (offsets[1] + columns)[:, None, :],
    ]
    return cropped.permute(0, 3, 1, 2)


def fit(args, device):
    if args.checkpoint.exists():
        raise FileExistsError(args.checkpoint)
    images, labels, _ = load_data(train=True)
    training, _, _ = data_split(labels, args.seed)
    images, labels = images[training].to(device), labels[training].to(device)
    teacher = load_model(args.teacher, None, device).eval()
    student = load_model(args.student, None, device).train()
    optimizer = torch.optim.SGD(student.parameters(), lr=0.2, momentum=0.9, weight_decay=5e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    for epoch in range(args.epochs):
        correct = torch.zeros((), device=device)
        for indices in torch.randperm(len(labels), device=device).split(BATCH_SIZE):
            inputs = normalize(augment(images[indices]).float() / 255)
            truth = labels[indices]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                with torch.no_grad():
                    teacher_logits, _ = teacher(inputs)
                logits, _ = student(inputs)
            loss = 0.1 * F.cross_entropy(logits.float(), truth) + 0.9 * kd_loss(
                logits.float(), teacher_logits.float(), TEMPERATURE
            )
            loss.backward()
            optimizer.step()
            correct += logits.detach().argmax(1).eq(truth).sum()
        schedule.step()
        print(f"KD epoch {epoch + 1}/{args.epochs} | train top-1 {100 * correct.item()/len(labels):.2f}%", flush=True)
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": student.cpu().state_dict(), "seed": args.seed, "epochs": args.epochs,
                "teacher": args.teacher, "student": args.student}, args.checkpoint)


def probe_image(batch, probe):
    if probe == "flip":
        return batch.flip(-1)
    if probe == "unsharp":
        return (1.75 * batch - 0.75 * gaussian_blur(batch, [5, 5], [0.75, 0.75])).clamp(0, 1)
    return batch


@torch.inference_mode()
def collect(images, student, device, teacher=None, blur_sigma=None, probe=None, noise=None):
    features, logits, teacher_logits = [], [], []
    for offset, batch in enumerate(images.split(BATCH_SIZE)):
        batch = batch.to(device).float() / 255
        if blur_sigma is not None:
            batch = gaussian_blur(batch, [9, 9], [blur_sigma, blur_sigma])
        if noise is not None:
            generator = torch.Generator(device=device).manual_seed(20_260_430 + offset)
            batch = (batch + noise * torch.randn(batch.shape, device=device, generator=generator)).clamp(0, 1)
        batch = probe_image(batch, probe)
        inputs = normalize(batch).contiguous(memory_format=torch.channels_last)
        out, activations = student(inputs)
        features.append(activations["pooled_feat"].cpu())
        logits.append(out.cpu())
        if teacher is not None:
            teacher_logits.append(teacher(inputs)[0].cpu())
    return torch.cat(features), torch.cat(logits), torch.cat(teacher_logits) if teacher is not None else None


def solve_margin_edit(features, residual, gram, penalty):
    """Match a new pairwise margin while penalizing changes on retained features."""
    cross = features.T @ residual / len(features)
    return torch.linalg.solve(gram + penalty, cross)


def pair_direction(num_classes, target, confuser):
    direction = torch.zeros(num_classes)
    direction[target] = 0.5
    direction[confuser] = -0.5
    return direction


def apply_edit(features, logits, direction, delta):
    return logits + (features @ delta).unsqueeze(1) * direction


def fit_head_control(features, logits, teacher_logits, labels, direction, penalty, use_kd):
    delta = torch.zeros(features.shape[1], requires_grad=True)
    optimizer = torch.optim.LBFGS([delta], max_iter=80, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        edited = apply_edit(features, logits, direction, delta)
        ce = F.cross_entropy(edited, labels)
        loss = (0.1 * ce + 0.9 * kd_loss(edited, teacher_logits, TEMPERATURE)) if use_kd else ce
        loss = loss + delta @ penalty @ delta
        loss.backward()
        return loss

    optimizer.step(closure)
    return delta.detach()


def percentage(mask):
    return round(100 * mask.float().mean().item(), 6) if mask.numel() else None


def edit_metrics(clean, blurred, labels, direction, delta, target, confuser):
    clean_features, clean_logits, _ = clean
    blur_features, blur_logits, _ = blurred
    clean_before = clean_logits.argmax(1)
    blur_before = blur_logits.argmax(1)
    targeted = labels.eq(target) & blur_before.eq(confuser)
    if delta is None:
        clean_after, blur_after = clean_before, blur_before
    else:
        clean_after = apply_edit(clean_features, clean_logits, direction, delta).argmax(1)
        blur_after = apply_edit(blur_features, blur_logits, direction, delta).argmax(1)
    return {
        "test_target_errors": int(targeted.sum()),
        "repaired_target_errors": int(blur_after[targeted].eq(labels[targeted]).sum()),
        "target_repair_pct": percentage(blur_after[targeted].eq(labels[targeted])),
        "clean_top1": percentage(clean_after.eq(labels)),
        "blur_top1": percentage(blur_after.eq(labels)),
        "clean_regression_pct": percentage(clean_after[clean_before.eq(labels)].ne(labels[clean_before.eq(labels)])),
        "non_target_blur_regression_pct": percentage(
            blur_after[blur_before.eq(labels) & ~targeted].ne(labels[blur_before.eq(labels) & ~targeted])
        ),
        "non_target_blur_prediction_change_pct": percentage(blur_after[~targeted].ne(blur_before[~targeted])),
        "head_delta_norm": round(float(delta.norm() * direction.norm()), 6) if delta is not None else 0.0,
    }


def summarize(cases, key):
    metrics = ("clean_top1", "blur_top1", "clean_regression_pct", "non_target_blur_regression_pct",
               "non_target_blur_prediction_change_pct", "head_delta_norm")
    summary = {}
    for name in cases[0][key]:
        results = [case[key][name] for case in cases]
        total = sum(row["test_target_errors"] for row in results)
        repaired = sum(row["repaired_target_errors"] for row in results)
        summary[name] = {field: round(sum(row[field] for row in results) / len(results), 4) for field in metrics}
        summary[name].update(
            target_errors=total, repaired=repaired, target_repair_pct=round(100 * repaired / total, 4) if total else None
        )
    return summary


def edit(args, device):
    weights_path = args.report.with_suffix(".pt")
    for path in (args.report, weights_path):
        if path.exists():
            raise FileExistsError(path)
    student = load_model(STUDENT, args.checkpoint, device).eval()
    teacher = load_model(TEACHER, None, device).eval()
    metadata = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if metadata.get("seed") != args.seed:
        raise ValueError("Use the same --seed as fit so the calibration partitions stay separate.")
    train_images, train_labels, classes = load_data(train=True)
    _, calibration, retention = data_split(train_labels, args.seed)
    features, logits, teacher_logits = collect(
        train_images[calibration], student, device, teacher, blur_sigma=args.blur_sigma
    )
    keep_clean, _, _ = collect(train_images[retention], student, device)
    keep_blur, keep_logits, _ = collect(train_images[retention], student, device, blur_sigma=args.blur_sigma)
    labels = train_labels[calibration]
    student_predictions = logits.argmax(1)
    eligible = student_predictions.ne(labels) & teacher_logits.argmax(1).eq(labels)
    counts = torch.bincount(100 * labels[eligible] + student_predictions[eligible], minlength=100**2)
    pairs = counts.argsort(descending=True, stable=True)
    pairs = pairs[counts[pairs] >= args.min_examples][:args.pairs]
    if not len(pairs):
        raise RuntimeError("No supported class confusion meets --min-examples.")

    test_images, test_labels, _ = load_data(train=False)
    clean = collect(test_images, student, device)
    blurred = collect(test_images, student, device, blur_sigma=args.blur_sigma)
    cases, weights = [], []
    for pair in pairs.tolist():
        target, confuser = divmod(pair, 100)
        selected = eligible & labels.eq(target) & student_predictions.eq(confuser)
        direction = pair_direction(100, target, confuser)
        edit_features, edit_logits, edit_teacher = features[selected], logits[selected], teacher_logits[selected]
        current_margin = edit_logits[:, target] - edit_logits[:, confuser]
        teacher_margin = edit_teacher[:, target] - edit_teacher[:, confuser]
        retained = torch.cat((
            keep_clean,
            keep_blur[~(train_labels[retention].eq(target) & keep_logits.argmax(1).eq(confuser))],
        ))
        gram = edit_features.T @ edit_features / len(edit_features)
        ridge = torch.eye(gram.size(0)) * EDIT_RIDGE * gram.diag().mean().clamp_min(1e-8)
        penalty = ridge + PRESERVATION_WEIGHT * (retained.T @ retained / len(retained))
        deltas = {
            "kd": None,
            "label_finetune": fit_head_control(
                edit_features, edit_logits, edit_teacher, labels[selected], direction, penalty, use_kd=False
            ),
            "kd_finetune": fit_head_control(
                edit_features, edit_logits, edit_teacher, labels[selected], direction, penalty, use_kd=True
            ),
            "constant_margin_edit": solve_margin_edit(
                edit_features, teacher_margin.mean() - current_margin, gram, penalty
            ),
            "teacher_margin_no_retention": solve_margin_edit(
                edit_features, teacher_margin - current_margin, gram, ridge
            ),
            "teacher_margin_edit": solve_margin_edit(
                edit_features, teacher_margin - current_margin, gram, penalty
            ),
        }
        # The cap is chosen on calibration data. Scaling down isolates edit direction at a common norm.
        norms = [delta.norm() for delta in deltas.values() if delta is not None]
        common_norm = min(norms)
        matched = {
            name: delta * (common_norm / delta.norm().clamp_min(1e-12)) if delta is not None else None
            for name, delta in deltas.items()
        }
        case = {
            "target": classes[target],
            "confuser": classes[confuser],
            "calibration_examples": int(selected.sum()),
        }
        for key, edits in (("results", deltas), ("matched_norm_results", matched)):
            case[key] = {
                name: edit_metrics(clean, blurred, test_labels, direction, delta, target, confuser)
                for name, delta in edits.items()
            }
        cases.append(case)
        delta = deltas["teacher_margin_edit"]
        weights.append({
            "target": target,
            "confuser": confuser,
            "delta": direction[:, None] * delta[None, :],
            "matched_norm_delta": direction[:, None] * matched["teacher_margin_edit"][None, :],
        })

    summary = summarize(cases, "results")
    matched_summary = summarize(cases, "matched_norm_results")
    report = {
        "dataset": "CIFAR-100",
        "teacher": TEACHER,
        "student": STUDENT,
        "kd_epochs": metadata["epochs"],
        "seed": args.seed,
        "student_checkpoint": str(args.checkpoint),
        "blur_sigma": args.blur_sigma,
        "pair_selection": "Most frequent calibration errors with correct blurred-view teacher prediction",
        "aggregation": "Independent edits per pair. Overall metrics are pair means. Repairs are summed across pairs.",
        "summary": summary,
        "matched_norm_summary": matched_summary,
        "pairs": cases,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"base_checkpoint": str(args.checkpoint), "classifier_weight": "fc.weight", "edits": weights}, weights_path)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"summary": summary, "matched_norm_summary": matched_summary}, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("fit", help="train a standard KD baseline on the training partition")
    train.add_argument("--checkpoint", required=True, type=Path)
    train.add_argument("--epochs", default=20, type=int)
    train.add_argument("--seed", default=42, type=int)
    train.add_argument("--teacher", default=TEACHER, choices=tuple(
        name for name, (_, checkpoint) in cifar_model_dict.items() if checkpoint
    ))
    train.add_argument("--student", default=STUDENT, choices=tuple(
        name for name, (_, checkpoint) in cifar_model_dict.items() if checkpoint is None
    ))
    run = commands.add_parser("edit", help="fit and evaluate independent edits on selected confusion pairs")
    run.add_argument("--checkpoint", required=True, type=Path)
    run.add_argument("--report", required=True, type=Path)
    run.add_argument("--pairs", default=5, type=int)
    run.add_argument("--min-examples", default=10, type=int)
    run.add_argument("--blur-sigma", default=1.0, type=float)
    run.add_argument("--seed", default=42, type=int)
    args = parser.parse_args()
    if args.command == "fit" and args.epochs < 1:
        parser.error("--epochs must be positive")
    if args.command == "edit" and min(args.pairs, args.min_examples) < 1:
        parser.error("--pairs and --min-examples must be positive")
    if args.command == "edit" and not (args.report.suffix == ".json" and 0 < args.blur_sigma <= 2):
        parser.error("--report must end in .json and --blur-sigma must be in (0, 2]")

    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.command == "fit":
        fit(args, device)
    else:
        torch.set_num_threads(4)
        edit(args, device)


if __name__ == "__main__":
    main()

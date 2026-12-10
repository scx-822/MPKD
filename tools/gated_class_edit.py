"""Evaluate a confusion-specific classifier edit on withheld CIFAR-100 images."""

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from tools.targeted_weight_edit import (
    STUDENT, TEACHER, collect, data_split, load_data, load_model, percentage,
    normalize, probe_image,
)


CAPS = (0.25, 0.5)


def fit_ridge(features, positive, penalty=0.1):
    """Fit a balanced two-class discriminator with an intercept."""
    groups = features[positive], features[~positive]
    centers = [group.mean(0) for group in groups]
    shifted = [group - center for group, center in zip(groups, centers, strict=True)]
    cov = sum(group.T @ group / len(group) for group in shifted) / 2
    cov.diagonal().add_(penalty * cov.diag().mean().clamp_min(1e-6))
    direction = torch.linalg.solve(cov, centers[0] - centers[1])
    return direction, -((centers[0] + centers[1]) / 2) @ direction


def fit_scores(clean, blur, labels, target, confuser):
    # Whiten channels by the variation observed on training-derived edit views.
    all_features = torch.cat((clean[0], blur[0]))
    mean = all_features.mean(0)
    std = all_features.std(0).clamp_min(1e-4)
    masks = [logits.argmax(1).eq(confuser) for _, logits, _ in (clean, blur)]
    features = torch.cat([((view[0][mask] - mean) / std)
                          for view, mask in zip((clean, blur), masks, strict=True)])
    logits = torch.cat([view[1][mask] for view, mask in zip((clean, blur), masks, strict=True)])
    targets = torch.cat([labels[mask].eq(target) for mask in masks])
    pair_margin = (logits[:, target] - logits[:, confuser]).unsqueeze(1)
    m_mean, m_std = pair_margin.mean(), pair_margin.std().clamp_min(1e-4)
    pair_margin = (pair_margin - m_mean) / m_std
    both = torch.cat((features, pair_margin), dim=1)
    feature_weight, feature_bias = fit_ridge(features, targets)
    joint_weight, joint_bias = fit_ridge(both, targets)
    # Add shared target examples to estimate its feature density around this
    # confusion before fitting the local decision boundary.
    target_features = ((blur[0][labels.eq(target)] - mean) / std)
    bridges = (target_features.mean(0) - features[targets].mean(0)).unsqueeze(1)
    target_direction = F.normalize(bridges, dim=0)
    cross = (features @ target_direction)
    route_features = torch.cat((both, cross.square()), dim=1)
    route_weight, route_bias = fit_ridge(route_features, targets)
    negatives = ~targets
    # Confuser features determine which channels explain residual confusion
    # after the original classifier margin is accounted for.
    x = features[negatives]
    m = pair_margin[negatives]
    slope = (x - x.mean(0)).T @ (m - m.mean(0)) / (
        (m - m.mean(0)).square().sum().clamp_min(1e-6)
    )
    residual = features - pair_margin @ slope.T
    residual_weight, residual_bias = fit_ridge(residual, targets)

    def scores(view):
        feature = (view[0] - mean) / std
        margin = view[1][:, target] - view[1][:, confuser]
        joint = torch.cat((feature, ((margin - m_mean) / m_std).unsqueeze(1)), dim=1)
        route = torch.cat((joint, (feature @ target_direction).square()), dim=1)
        residual_score = (feature - joint[:, -1:] @ slope.T) @ residual_weight + residual_bias
        return {
            "logit_margin": margin,
            "feature_linear": feature @ feature_weight + feature_bias,
            "joint_linear": joint @ joint_weight + joint_bias,
            "confusion_projection": route @ route_weight + route_bias,
            "residual_025": joint[:, -1] + 0.25 * residual_score,
            "residual_05": joint[:, -1] + 0.5 * residual_score,
        }

    return scores


def scores_with_probes(logits, probe_logits, target, confuser):
    def margin(value):
        return value[:, target] - value[:, confuser]

    original = margin(logits)
    flip, sharp = probe_logits
    sharp_average = (logits + sharp) / 2
    dual_average = (logits + flip + sharp) / 3
    return {
        "logit_margin": original,
        "flip_margin": (original + margin(flip)) / 2,
        "unsharp_margin": (original + margin(sharp)) / 2,
        "probe_margin": (original + margin(flip) + margin(sharp)) / 3,
        "unsharp_tta": margin(sharp_average).masked_fill(sharp_average.argmax(1).ne(target), -torch.inf),
        "dual_tta": margin(dual_average).masked_fill(dual_average.argmax(1).ne(target), -torch.inf),
    }


def grouped_gates(scores, logits, confuser, thresholds):
    valid = logits.argmax(1).eq(confuser)
    return (valid & scores.isfinite()).unsqueeze(0) & (scores.unsqueeze(0) >= thresholds.unsqueeze(1))


class ConfusionEdit:
    """One directed edit. Images are NCHW floats in [0, 1]."""

    def __init__(self, target, confuser, threshold, score="probe_margin"):
        if target == confuser:
            raise ValueError("An edit requires two different classes.")
        if score not in {"logit_margin", "flip_margin", "unsharp_margin", "probe_margin"}:
            raise ValueError(f"Unknown inference score: {score}")
        self.target = target
        self.confuser = confuser
        self.threshold = float("inf") if threshold is None else threshold
        self.score = score

    @torch.inference_mode()
    def predict(self, model, images):
        def classify(batch):
            return model(normalize(batch).contiguous(memory_format=torch.channels_last))[0]

        logits = classify(images)
        predictions = logits.argmax(1)
        eligible = predictions.eq(self.confuser)
        if self.threshold == float("inf") or not eligible.any():
            return predictions
        inputs, logits = images[eligible], logits[eligible]
        score = logits[:, self.target] - logits[:, self.confuser]
        if self.score == "probe_margin":
            probes = tuple(classify(probe_image(inputs, view)) for view in ("flip", "unsharp"))
            score = scores_with_probes(logits, probes, self.target, self.confuser)[self.score]
        elif self.score != "logit_margin":
            probe = self.score.removesuffix("_margin")
            alternate = classify(probe_image(inputs, probe))
            score = (score + (alternate[:, self.target] - alternate[:, self.confuser])) / 2
        predictions[eligible] = torch.where(score >= self.threshold, self.target, self.confuser)
        return predictions


def summarize_gate(activation, logits, labels, target, confuser):
    before = logits.argmax(1)
    errors = labels.eq(target) & before.eq(confuser)
    correct = before.eq(labels)
    repaired = activation[:, errors].sum(1)
    regressed = activation[:, correct & labels.ne(target)].sum(1)
    non_target_changes = activation[:, ~errors].sum(1)
    return (repaired, regressed, non_target_changes, int(errors.sum()), int(correct.sum()))


def select_threshold(clean_scores, blur_scores, clean, blur, labels, target, confuser, cap, class_cap=None):
    usable = torch.cat((clean_scores[clean.argmax(1).eq(confuser)],
                        blur_scores[blur.argmax(1).eq(confuser)]))
    values = torch.cat((usable[usable.isfinite()].unique(), usable.new_tensor([float("inf")])))
    clean_stats = summarize_gate(grouped_gates(clean_scores, clean, confuser, values), clean, labels, target, confuser)
    blur_stats = summarize_gate(grouped_gates(blur_scores, blur, confuser, values), blur, labels, target, confuser)
    allowed = (100 * clean_stats[1] <= cap * clean_stats[-1]) & (100 * blur_stats[1] <= cap * blur_stats[-1])
    if class_cap is not None:
        clean_confuser = (clean.argmax(1).eq(confuser) & labels.eq(confuser)).sum()
        blur_confuser = (blur.argmax(1).eq(confuser) & labels.eq(confuser)).sum()
        allowed &= ((100 * clean_stats[1] <= class_cap * clean_confuser) &
                    (100 * blur_stats[1] <= class_cap * blur_confuser))
    best = blur_stats[0][allowed].max()
    cutoff = float(values[allowed & blur_stats[0].eq(best)].max())
    return cutoff, int(best)


def evaluate(scores, logits, labels, target, confuser, threshold):
    gate = grouped_gates(scores, logits, confuser, scores.new_tensor([threshold]))
    repaired, regress, non_target, errors, correct = summarize_gate(gate, logits, labels, target, confuser)
    return {
        "target_errors": errors, "repaired": int(repaired.item()), "correct_before": correct,
        "regressed": int(regress.item()), "non_target_changes": int(non_target.item()),
        "activated": int(gate.sum()), "top1_before": percentage(logits.argmax(1).eq(labels)),
        "true_confuser_correct_before": int((logits.argmax(1).eq(confuser) & labels.eq(confuser)).sum()),
        "top1_after": percentage(torch.where(gate[0], target, logits.argmax(1)).eq(labels)),
        "n": len(labels),
    }


def average_view_result(view, probes, labels, target, confuser):
    logits = view[1]
    before = logits.argmax(1)
    after = (logits + sum(probes)).argmax(1)
    target_errors = labels.eq(target) & before.eq(confuser)
    correct = before.eq(labels)
    return {
        "target_errors": int(target_errors.sum()), "repaired": int((after.eq(target) & target_errors).sum()),
        "correct_before": int(correct.sum()), "regressed": int((correct & after.ne(labels)).sum()),
        "non_target_changes": int((~target_errors & after.ne(before)).sum()),
        "activated": len(labels), "top1_before": percentage(correct),
        "top1_after": percentage(after.eq(labels)), "n": len(labels),
    }


def run(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    meta = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if meta.get("seed") != args.seed:
        raise ValueError("The checkpoint and edit split must use the same seed.")
    student_name = meta.get("student", STUDENT)
    teacher_name = meta.get("teacher", TEACHER)
    student = load_model(student_name, args.checkpoint, device).eval()
    teacher = load_model(teacher_name, None, device).eval()
    images, labels, classes = load_data(train=True)
    _, edit_ids, val_ids = data_split(labels, args.seed)
    edit_y, val_y = labels[edit_ids], labels[val_ids]
    edit = (collect(images[edit_ids], student, device),
            collect(images[edit_ids], student, device, teacher, blur_sigma=0.6))
    val = (collect(images[val_ids], student, device),
           collect(images[val_ids], student, device, blur_sigma=0.6))
    val_probes = ()
    if args.probes:
        val_probes = tuple(
            tuple(collect(images[val_ids], student, device, blur_sigma=sigma, probe=name)[1]
                  for name in ("flip", "unsharp"))
            for sigma in (None, 0.6)
        )
    pred = edit[1][1].argmax(1)
    eligible = pred.ne(edit_y) & edit[1][2].argmax(1).eq(edit_y)
    counts = torch.bincount(100 * edit_y[eligible] + pred[eligible], minlength=100**2)
    if args.pair_report:
        anchor = json.loads(args.pair_report.read_text(encoding="utf-8"))
        if anchor["seed"] != args.seed:
            raise ValueError("The pair report must use the same split seed.")
        pairs = [100 * row["target"] + row["confuser"] for row in anchor["pairs"]]
    else:
        pairs = counts.argsort(descending=True, stable=True)[:8].tolist()
    fitted = []
    for pair in pairs:
        target, confuser = divmod(pair, 100)
        # Shared task pairs can have zero residual examples in another student.
        support = (edit_y.eq(target) & pred.eq(confuser)).sum()
        negative = (edit_y.ne(target) & pred.eq(confuser)).sum()
        if not args.probes and min(support.item(), negative.item()) < 2:
            print(f"No fit for {classes[target]} -> {classes[confuser]} ({int(support)} positives).", flush=True)
            continue
        if args.probes:
            clean, blur = (scores_with_probes(view[1], probes, target, confuser)
                           for view, probes in zip(val, val_probes, strict=True))
            scores = None
        else:
            scores = fit_scores(*edit, edit_y, target, confuser)
            clean, blur = (scores(view) for view in val)
        thresholds = {}
        for cap in CAPS:
            trials = {method: select_threshold(clean[method], blur[method], val[0][1],
                                                val[1][1], val_y, target, confuser, cap, args.confuser_cap)
                      for method in clean}
            # The deployed method may fall back to the original margin.
            thresholds[str(cap)] = {method: (method, entry[0]) for method, entry in trials.items()}
            if not args.probes:
                selected = max(("logit_margin", "residual_025", "residual_05"),
                               key=lambda method: trials[method][1])
                thresholds[str(cap)]["validation_selected"] = (selected, trials[selected][0])
        fitted.append((target, confuser, scores, thresholds, int(support)))

    # Lock all thresholds before official test images are read.
    test_images, test_y, _ = load_data(train=False)
    conditions = {"clean": {}, **{f"blur_{sigma}": {"blur_sigma": sigma} for sigma in (0.6, 0.8, 1.0)}}
    if args.probes:
        conditions.update({"noise_0.05": {"noise": 0.05}, "noise_0.10": {"noise": 0.1}})
    views = {name: collect(test_images, student, device, **params) for name, params in conditions.items()}
    test_probes = {}
    if args.probes:
        test_probes = {
            name: tuple(collect(test_images, student, device, probe=probe, **params)[1]
                        for probe in ("flip", "unsharp"))
            for name, params in conditions.items()
        }
    cases = []
    for target, confuser, scores, thresholds, support in fitted:
        if args.probes:
            test_scores = {name: scores_with_probes(view[1], test_probes[name], target, confuser)
                           for name, view in views.items()}
        else:
            test_scores = {name: scores(view) for name, view in views.items()}
        cases.append({
            "target": target, "confuser": confuser, "classes": [classes[target], classes[confuser]],
            "edit_support": support,
            "thresholds": {c: {label: {"score": m, "threshold": v if v != float("inf") else None}
                               for label, (m, v) in vals.items()}
                           for c, vals in thresholds.items()},
            "test": {cap: {label: {name: evaluate(test_scores[name][method], view[1], test_y,
                                                   target, confuser, threshold)
                                   for name, view in views.items()}
                           for label, (method, threshold) in vals.items()}
                     for cap, vals in thresholds.items()},
        })
        if args.probes:
            cases[-1]["uncapped_view_average"] = {
                name: average_view_result(view, test_probes[name], test_y, target, confuser)
                for name, view in views.items()
            }
    with args.report.open("x", encoding="utf-8") as file:
        json.dump({"seed": args.seed, "checkpoint": str(args.checkpoint), "method": meta.get("method", "kd"),
                   "teacher": teacher_name, "student": student_name,
                   "requested_pairs": pairs, "probe_views": args.probes,
                   "validation_confuser_cap_pct": args.confuser_cap, "cases": cases},
                  file, indent=2, allow_nan=False)
    print(f"{args.seed}: {len(cases)}/{len(pairs)} fitted pairs -> {args.report}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--pair-report", type=Path)
    parser.add_argument("--probes", action="store_true", help="evaluate frozen multi-view gating rules")
    parser.add_argument("--confuser-cap", type=float, help="additional validation cap for the original confuser class")
    args = parser.parse_args()
    if args.report.exists():
        parser.error("Output already exists.")
    if args.confuser_cap is not None and not 0 <= args.confuser_cap <= 100:
        parser.error("--confuser-cap must be in [0, 100].")
    torch.set_num_threads(4)
    run(args)

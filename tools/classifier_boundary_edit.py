"""Evaluate fixed rank-one classifier edits on selected CIFAR-100 confusions."""

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from mdistiller.distillers.KD import kd_loss
from tools.targeted_residual_edit import FINE_SCALES, REGRESSION_CAPS, SIGMA, pool, select_scale
from tools.targeted_weight_edit import (
    STUDENT, TEACHER, TEMPERATURE, apply_edit, collect, data_split, load_data, load_model,
    pair_direction, percentage,
)


METHODS = ("label", "kd", "boundary_no_guard", "boundary_correct_guard", "boundary", "probe_boundary")
CLASS_BOUNDARY_MINIMUM = 20


def saved_direction_vector(case, method):
    update = case["updates"][method]
    if update.ndim == 1:
        return update
    if update.ndim == 2:
        if update.shape[0] == 2:
            return update[0] * 2
        return update[case["target"]] * 2
    raise ValueError("A saved classifier update must be a vector or weight matrix.")


def split_edit_calibration(labels, edit_ids, seed):
    generator = torch.Generator().manual_seed(seed + 31_415)
    fit_ids, calibration_ids = [], []
    for category in labels.unique():
        selected = edit_ids[labels[edit_ids].eq(category)]
        selected = selected[torch.randperm(len(selected),generator=generator)]
        if len(selected)!=100:
            raise ValueError("Expanded calibration requires 100 held-out examples per class.")
        fit_ids.append(selected[:50])
        calibration_ids.append(selected[50:])
    return torch.cat(fit_ids),torch.cat(calibration_ids)


def retention(views, labels, direction, target, confuser):
    all_indices, correct_indices = [], []
    all_features, all_positive, all_negative = [], [], []
    correct_features, correct_positive, correct_negative = [], [], []
    for x, logits, _ in views:
        winner = logits.argmax(1)
        runner = logits.topk(2,dim=1).indices[:,1]
        correct = winner.eq(labels)
        margins = logits.gather(1, winner[:, None]) - logits
        slopes = direction[winner, None] - direction[None, :]
        positive = torch.where(slopes < 0, margins / -slopes, torch.inf).amin(1)
        negative = torch.where(slopes > 0, margins / slopes, torch.inf).amin(1)
        related = correct & (labels.eq(target) | labels.eq(confuser))
        candidates = (correct & ~related).nonzero(as_tuple=True)[0]
        nearby = candidates[torch.minimum(positive, negative)[candidates].argsort()[:128]]
        requested_errors = labels.eq(target) & winner.eq(confuser)
        affected_errors = (~correct & ~requested_errors &
                           (winner.eq(target) | winner.eq(confuser) |
                            runner.eq(target) | runner.eq(confuser)))
        false_candidates = affected_errors.nonzero(as_tuple=True)[0]
        false_nearby = false_candidates[
            torch.minimum(positive,negative)[false_candidates].argsort()[:128]
        ]
        preserved = torch.cat((related.nonzero(as_tuple=True)[0],nearby))
        all_keep = torch.cat((preserved,false_nearby))
        all_features.append(x[all_keep])
        all_positive.append(positive[all_keep])
        all_negative.append(negative[all_keep])
        correct_features.append(x[preserved])
        correct_positive.append(positive[preserved])
        correct_negative.append(negative[preserved])
    return (
        tuple(torch.cat(parts) for parts in (all_features,all_positive,all_negative)),
        tuple(torch.cat(parts) for parts in (correct_features,correct_positive,correct_negative)),
    )


def fit(features, logits, teacher, labels, direction, retained, probe, target, confuser, steps, cap, method):
    dx = torch.zeros(features.shape[1], requires_grad=True)
    optim = torch.optim.Adam([dx], lr=cap / (4 * dx.numel()**0.5))
    all_retained,correct_retained=retained
    keep,positive_limits,negative_limits=(
        correct_retained if method=="boundary_correct_guard" else all_retained
    )
    rival = logits.clone()
    rival[:, [target, confuser]] = -torch.inf
    rival = rival.amax(1)
    initial_gap = logits[:, target] - torch.maximum(logits[:, confuser], rival)
    softness = (0.4 * initial_gap.abs()).clamp_min(0.15)

    for _ in range(steps):
        optim.zero_grad(set_to_none=True)
        shift = features @ dx
        if method == "label" or method == "kd":
            updated = apply_edit(features, logits, direction, dx)
            objective = F.cross_entropy(updated, labels)
            if method == "kd":
                objective = 0.1 * objective + 0.9 * kd_loss(updated, teacher, TEMPERATURE)
        else:
            target_score = logits[:, target] + 0.5 * shift
            competitor = torch.maximum(logits[:, confuser] - 0.5 * shift, rival)
            objective = ((0.05 - target_score + competitor) / softness).sigmoid().mean()
            if method == "probe_boundary":
                probe_x, residual = probe
                objective = objective + 0.1 * F.smooth_l1_loss(probe_x @ dx, residual)

        if method not in {"boundary_no_guard"}:
            keep_shift = keep @ dx
            positive_risk = (keep_shift - 0.5 * positive_limits).relu() / (1 + positive_limits)
            negative_risk = (-keep_shift - 0.5 * negative_limits).relu() / (1 + negative_limits)
            penalty = (positive_risk.square() + negative_risk.square()).mean()
            objective = objective + 8 * penalty
        objective = objective + 0.01 * (dx.norm() / cap).square()
        objective.backward()
        optim.step()
        with torch.no_grad():
            dx.mul_((cap / dx.norm().clamp_min(1e-12)).clamp(max=1))
    return dx.detach()


def decisions(view, direction, delta, scales, target, confuser):
    features, logits, _ = view
    others = logits.clone()
    others[:, [target, confuser]] = -torch.inf
    best, winner = others.max(1)
    shift = features @ delta * logits.new_tensor(scales)[:, None]
    for cls in (target, confuser):
        score = logits[:, cls] + shift * direction[cls]
        take = score.gt(best) | (score.eq(best) & winner.gt(cls))
        best = torch.where(take, score, best)
        winner = torch.where(take, cls, winner)
    return winner


@torch.no_grad()
def apply_classifier_edit(model, case, method, cap="0.5"):
    """Apply one saved class-pair edit to a copy of its source model."""
    target, confuser = case["target"], case["confuser"]
    if not 0 <= target < model.fc.out_features or not 0 <= confuser < model.fc.out_features:
        raise ValueError("The edit's class indices do not match this classifier.")
    if target == confuser or method not in case["updates"]:
        raise ValueError("Select a valid class pair and saved update method.")
    scale = case["local_scales"].get(str(cap), {}).get(method)
    if scale is None or not 0 <= float(scale) <= 1:
        raise ValueError("No validation-selected edit scale exists for this method and cap.")
    update = saved_direction_vector(case, method).to(model.fc.weight)
    if update.shape != (model.fc.in_features,):
        raise ValueError("The saved update does not match this classifier.")
    model.fc.weight[target].add_(0.5 * float(scale) * update)
    model.fc.weight[confuser].sub_(0.5 * float(scale) * update)
    return model


def evaluate(views, labels, direction, delta, scales, target, confuser):
    predictions = [decisions(view, direction, delta, scales, target, confuser) for view in views]
    baseline = [view[1].argmax(1) for view in views]
    target_errors = labels.eq(target) & baseline[1].eq(confuser)
    correct = [pred.eq(labels) for pred in baseline]
    confuser_correct = [mask & labels.eq(confuser) for mask in correct]
    results = {}
    for i, scale in enumerate(scales):
        row = {
            "target_errors": int(target_errors.sum()),
            "repaired": int(predictions[1][i][target_errors].eq(target).sum()),
            "blur_non_target_prediction_change_pct": percentage(predictions[1][i][~target_errors].ne(
                baseline[1][~target_errors]
            )),
            "delta_norm": float(scale * delta.norm() * direction.norm()),
            "updated_parameters": int((scale * delta).count_nonzero()),
        }
        for j, condition in enumerate(("clean", "blur")):
            after = predictions[j][i].eq(labels)
            before_prediction = baseline[j]
            after_prediction = predictions[j][i]
            originally_wrong = ~correct[j]
            newly_wrong = correct[j] & ~after
            row[f"{condition}_top1"] = percentage(after)
            row[f"{condition}_regression_pct"] = percentage(~after[correct[j]])
            row[f"{condition}_confuser_correct"] = int(confuser_correct[j].sum())
            row[f"{condition}_confuser_regressed"] = int((~after & confuser_correct[j]).sum())
            row[f"{condition}_new_errors"] = int(newly_wrong.sum())
            row[f"{condition}_other_errors_corrected"] = int((originally_wrong & after).sum())
            row[f"{condition}_errors_changed_to_wrong"] = int(
                (originally_wrong & ~after & after_prediction.ne(before_prediction)).sum()
            )
            row[f"{condition}_class_correct"] = torch.bincount(
                labels[correct[j]],minlength=direction.numel()
            ).tolist()
            row[f"{condition}_class_regressed"] = torch.bincount(
                labels[newly_wrong],minlength=direction.numel()
            ).tolist()
        results[str(scale)] = row
    return results


def select_class_stratified_scale(curve, overall_cap, confuser_cap):
    def allowed(scale,row):
        if float(scale)==0:
            return True
        if row["blur_regression_pct"]>overall_cap or row["clean_regression_pct"]>overall_cap:
            return False
        if any(100*row[f"{view}_confuser_regressed"]>
               confuser_cap*row[f"{view}_confuser_correct"] for view in ("clean","blur")):
            return False
        for view in ("clean","blur"):
            for count,failures in zip(row[f"{view}_class_correct"],row[f"{view}_class_regressed"],strict=True):
                if count<CLASS_BOUNDARY_MINIMUM:
                    continue
                if failures/count>confuser_cap/100:
                    return False
        return True
    return max((scale for scale,row in curve.items() if allowed(scale,row)),
               key=lambda scale:(curve[scale]["repaired"],-float(scale)))


def summarize_test(rows):
    summed=("target_errors","repaired","clean_confuser_correct","clean_confuser_regressed",
            "blur_confuser_correct","blur_confuser_regressed","clean_new_errors","blur_new_errors",
            "clean_other_errors_corrected","blur_other_errors_corrected",
            "clean_errors_changed_to_wrong","blur_errors_changed_to_wrong")
    result={name:sum(row[name] for row in rows) for name in summed}
    for view in ("clean","blur"):
        correct=[0]*100
        regressed=[0]*100
        for row in rows:
            correct=[a+b for a,b in zip(correct,row[f"{view}_class_correct"],strict=True)]
            regressed=[a+b for a,b in zip(regressed,row[f"{view}_class_regressed"],strict=True)]
        result[f"{view}_class_correct"]=correct
        result[f"{view}_class_regressed"]=regressed
    for metric in ("clean_regression_pct","blur_regression_pct","clean_top1","blur_top1"):
        result[metric]=round(sum(row[metric] for row in rows)/len(rows),6)
    result["regression_class_count_over_cap"]={
        view:sum(regress/max(count,1)>0.1 for count,regress in zip(
            result[f"{view}_class_correct"],result[f"{view}_class_regressed"],strict=True))
        for view in ("clean","blur")
    }
    return result


def transfer(args, device):
    saved = torch.load(args.transfer_weights, weights_only=True, map_location="cpu")
    if saved["layer"] != "fc.weight" or not saved["pairs"]:
        raise ValueError("Use a saved classifier-head edit with at least one pair.")
    if Path(saved["checkpoint"]).resolve() != args.checkpoint.resolve():
        raise ValueError("The transfer checkpoint must match the source of the frozen edits.")
    metadata = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    if metadata.get("seed") != args.seed:
        raise ValueError("The checkpoint must match the split seed.")
    student = load_model(metadata.get("student", STUDENT), args.checkpoint, device).eval()
    images, labels, _ = load_data(train=False)
    clean = collect(images, student, device)
    conditions = {}
    for sigma in (SIGMA, 0.8, 1.0):
        blur = collect(images, student, device, blur_sigma=sigma)
        cases = []
        for case in saved["pairs"]:
            target, confuser = case["target"], case["confuser"]
            direction = pair_direction(100, target, confuser)
            cases.append({str(limit): {
                method: evaluate((clean, blur), labels, direction, saved_direction_vector(case, method),
                                 (float(scale),), target, confuser)[scale]
                for method, scale in case["local_scales"][str(limit)].items()
            } for limit in REGRESSION_CAPS})
        conditions[str(sigma)] = {str(limit): {method: pool([case[str(limit)][method] for case in cases])
                                               for method in METHODS} for limit in REGRESSION_CAPS}

    args.report.parent.mkdir(parents=True, exist_ok=True)
    with args.report.open("x", encoding="utf-8") as output:
        json.dump({"checkpoint": str(args.checkpoint), "weights": str(args.transfer_weights),
                   "seed": args.seed, "calibration_blur_sigma": SIGMA, "test": conditions},
                  output, indent=2, allow_nan=False)


def run(args, device):
    metadata = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    if metadata.get("seed") != args.seed:
        raise ValueError("The checkpoint must match the edit split seed.")
    if args.pair_report:
        source = json.loads(args.pair_report.read_text(encoding="utf-8"))
        if source.get("seed") != args.seed:
            raise ValueError("The pair report must match the edit split seed.")
        if source.get("checkpoint") and Path(source["checkpoint"]).resolve() != args.checkpoint.resolve():
            raise ValueError("The pair report must come from the selected checkpoint.")
        pair_ids = source.get("requested_pairs")
        if pair_ids is None:
            pair_ids = [100 * row["target"] + row["confuser"] for row in source["pairs"]]
    else:
        if not args.expanded_calibration:
            raise ValueError("New pair selection requires the disjoint expanded calibration split.")
        pair_ids = None
    if pair_ids is not None and (
        not pair_ids or any(not isinstance(pair, int) or not 0 <= pair < 100**2 or
                            pair // 100 == pair % 100 for pair in pair_ids)
    ):
        raise ValueError("Supply at least one distinct-class CIFAR-100 pair.")
    if pair_ids is not None and len(set(pair_ids)) != len(pair_ids):
        raise ValueError("Duplicate pairs would count the same edit more than once.")
    student_name = metadata.get("student", STUDENT)
    teacher_name = metadata.get("teacher", TEACHER)
    student = load_model(student_name, args.checkpoint, device).eval()
    teacher = load_model(teacher_name, None, device).eval()
    images, labels, classes = load_data(train=True)
    _, edit_ids, val_ids = data_split(labels, args.seed)
    fit_ids=edit_ids
    calibration_ids=val_ids
    if args.expanded_calibration:
        fit_ids,extra_calibration=split_edit_calibration(labels,edit_ids,args.seed)
        calibration_ids=torch.cat((extra_calibration,val_ids))
    edit_ids=fit_ids
    val_ids=calibration_ids
    edit_y, val_y = labels[edit_ids], labels[val_ids]
    edit = (collect(images[edit_ids], student, device),
            collect(images[edit_ids], student, device, teacher, blur_sigma=SIGMA))
    val = (collect(images[val_ids], student, device), collect(images[val_ids], student, device, blur_sigma=SIGMA))
    probe_logits = collect(images[edit_ids], student, device, blur_sigma=SIGMA, probe="unsharp")[1]
    del images, teacher
    features, logits, teacher_logits = edit[1]
    predictions = logits.argmax(1)
    eligible = teacher_logits.argmax(1).eq(edit_y)
    if pair_ids is None:
        counts = torch.bincount(100 * edit_y[eligible & predictions.ne(edit_y)] +
                                predictions[eligible & predictions.ne(edit_y)],minlength=100**2)
        pair_ids = counts.argsort(descending=True,stable=True)[:8].tolist()
        print(f"Pairs selected on the fit half only: {pair_ids}",flush=True)
    cap = 0.05 * float(student.fc.weight.detach().norm()) / (0.5**0.5)
    cases, updates, skipped_pairs = [], [], []
    for pair in pair_ids:
        target, confuser = divmod(pair, 100)
        direction = pair_direction(100, target, confuser)
        selected = eligible & edit_y.eq(target) & predictions.eq(confuser)
        if not selected.any():
            skipped_pairs.append({"target":target,"confuser":confuser,"reason":"no eligible edit examples"})
            print(f"Skipping {classes[target]} -> {classes[confuser]} | no eligible edit examples",flush=True)
            continue
        retained = retention(edit, edit_y, direction, target, confuser)
        affected = predictions.eq(confuser)
        residual = 0.5 * ((probe_logits[:, target] - probe_logits[:, confuser])
                          - (logits[:, target] - logits[:, confuser]))
        probe = features[affected], residual[affected].clamp(-1, 1)
        fitted = {
            method: fit(features[selected], logits[selected], teacher_logits[selected], edit_y[selected],
                        direction, retained, probe, target, confuser, args.steps, cap, method)
            for method in METHODS
        }
        validation = {name: evaluate(val, val_y, direction, value, FINE_SCALES, target, confuser)
                      for name, value in fitted.items()}
        scales = {str(limit): {name: select_scale(curve, limit, args.confuser_cap)
                              for name, curve in validation.items()} for limit in REGRESSION_CAPS}
        class_scales = {
            str(limit): {
                name: select_class_stratified_scale(curve,limit,args.confuser_cap)
                for name,curve in validation.items()
            }
            for limit in REGRESSION_CAPS
        }
        cases.append({"target": target, "confuser": confuser, "classes": [classes[target], classes[confuser]],
                      "edit_count": int(selected.sum()), "local_scales": scales,
                      "class_stratified_scales":class_scales,
                      "validation": {limit: {name: validation[name][scale] for name, scale in choice.items()}
                                     for limit, choice in scales.items()}})
        updates.append(fitted)
        print(f"{classes[target]} -> {classes[confuser]} | {int(selected.sum())} edit examples", flush=True)

    report = {"seed": args.seed, "student": student_name, "teacher": teacher_name,
              "requested_pairs":pair_ids,"skipped_pairs":skipped_pairs,
              "fit_split":"50% of edit-development data" if args.expanded_calibration else "edit-development data",
              "student_training": metadata.get("method", "kd"), "checkpoint": str(args.checkpoint),
              "layer": "fc.weight", "steps": args.steps, "blur_sigma": SIGMA,
              "class_stratified_minimum":CLASS_BOUNDARY_MINIMUM,
              "class_stratified_rule":"empirical class regression cap on validation; test is reported without a confidence guarantee",
              "expanded_calibration":args.expanded_calibration,
              "fit_images":len(edit_ids),"calibration_images":len(val_ids),
              "max_delta_norm": cap * (0.5**0.5), "max_updated_parameters": 2 * student.fc.in_features,
              "validation_confuser_cap_pct": args.confuser_cap, "pairs": cases}
    if args.test:
        images, test_y, _ = load_data(train=False)
        test = (collect(images, student, device), collect(images, student, device, blur_sigma=SIGMA))
        for case, fitted in zip(cases, updates, strict=True):
            target, confuser = case["target"], case["confuser"]
            direction = pair_direction(100, target, confuser)
            case["test"] = {limit: {name: evaluate(test, test_y, direction, fitted[name], (float(scale),),
                                                   target, confuser)[scale] for name, scale in choice.items()}
                            for limit, choice in case["local_scales"].items()}
            case["class_stratified_test"] = {
                limit:{name:evaluate(test,test_y,direction,fitted[name],(float(scale),),
                                     target,confuser)[scale]
                       for name,scale in choice.items()}
                for limit,choice in case["class_stratified_scales"].items()
            }
        report["test_at_pair_validation_selected_scales"] = {
            str(limit): {name: summarize_test([case["test"][str(limit)][name] for case in cases]) for name in METHODS}
            for limit in REGRESSION_CAPS
        }
        report["test_at_class_stratified_scales"] = {
            str(limit):{name:summarize_test([case["class_stratified_test"][str(limit)][name] for case in cases])
                        for name in METHODS}
            for limit in REGRESSION_CAPS
        }

    args.report.parent.mkdir(parents=True, exist_ok=True)
    with args.report.open("x", encoding="utf-8") as output:
        json.dump(report, output, indent=2, allow_nan=False)
    with args.report.with_suffix(".pt").open("xb") as output:
        torch.save({"layer": "fc.weight", "checkpoint": str(args.checkpoint), "pairs": [
            {"target": case["target"], "confuser": case["confuser"], "local_scales": case["local_scales"],
             "class_stratified_scales":case["class_stratified_scales"],
             "updates": {name: value.cpu() for name, value in fitted.items()},
             "row_updates": {name: {
                 case["target"]: (0.5 * value).cpu(),
                 case["confuser"]: (-0.5 * value).cpu(),
             } for name, value in fitted.items()}}
            for case, fitted in zip(cases, updates, strict=True)
        ]}, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    inputs = parser.add_mutually_exclusive_group(required=False)
    inputs.add_argument("--pair-report", type=Path)
    inputs.add_argument("--select-pairs",action="store_true",
                        help="select the top eight eligible confusion pairs on edit-fit data only")
    inputs.add_argument("--transfer-weights", type=Path, help="score frozen edits at blur σ=0.6/0.8/1.0")
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--confuser-cap", type=float, default=10)
    parser.add_argument("--expanded-calibration",action="store_true",
                        help="split the 10k edit-development set into disjoint fit and calibration halves")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--test", action="store_true", help="evaluate only after validation has selected all scales")
    args = parser.parse_args()
    if args.report.suffix != ".json" or args.steps < 1 or not 0 <= args.confuser_cap <= 100:
        parser.error("Use a .json output, positive step count and a confuser cap in [0, 100].")
    if not args.transfer_weights and not args.pair_report and not args.select_pairs:
        parser.error("Provide --pair-report, or select pairs with --select-pairs --expanded-calibration.")
    if args.select_pairs and args.pair_report:
        parser.error("--select-pairs and --pair-report are mutually exclusive.")
    if args.select_pairs and not args.expanded_calibration:
        parser.error("--select-pairs requires --expanded-calibration.")
    if args.report.exists() or (args.pair_report and args.report.with_suffix(".pt").exists()):
        parser.error("Output already exists.")
    torch.set_num_threads(4)
    action = transfer if args.transfer_weights else run
    action(args, torch.device(args.device))


if __name__ == "__main__":
    main()

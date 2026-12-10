"""Save/apply one validation-selected, confusion-specific classifier-head edit."""

import argparse
import hashlib
import json
from pathlib import Path

import torch

from tools.classifier_boundary_edit import METHODS
from tools.targeted_weight_edit import STUDENT, load_model


def compact(source, destination):
    report = json.loads(source.read_text(encoding="utf-8"))
    weights = torch.load(source.with_suffix(".pt"), map_location="cpu", weights_only=True)
    if weights.get("layer") != "fc.weight" or len(report.get("pairs", [])) != len(weights.get("pairs", [])):
        raise ValueError("The report and classifier weights do not match.")
    pairs = []
    for row, result in zip(weights["pairs"], report["pairs"], strict=True):
        target, confuser = row["target"], row["confuser"]
        if (target, confuser) != (result["target"], result["confuser"]):
            raise ValueError("The report pair order does not match the saved weights.")
        updates = {}
        for method, vector in row["updates"].items():
            if method not in METHODS or not torch.isfinite(vector).all():
                raise ValueError("The source contains an invalid edit vector.")
            if vector.ndim == 2:
                if vector.shape[0] <= max(target, confuser):
                    raise ValueError("The source update does not contain both edited class rows.")
                target_row, confuser_row = vector[target], vector[confuser]
                residual = vector.clone()
                residual[[target, confuser]] = 0
                if torch.count_nonzero(residual) or not torch.allclose(confuser_row, -target_row):
                    raise ValueError("The source update is not a two-row pair edit.")
                vector = target_row * 2
            if vector.ndim != 1:
                raise ValueError("Each compact edit must be a one-dimensional vector.")
            updates[method] = torch.stack((0.5 * vector, -0.5 * vector))
        pairs.append({
            "target": target,
            "confuser": confuser,
            "local_scales": row["local_scales"],
            "updated_rows": (target, confuser),
            "updates": updates,
        })
    source_checkpoint = Path(report["checkpoint"])
    if not source_checkpoint.is_absolute():
        source_checkpoint = source.parents[2] / source_checkpoint
    source_checkpoint = source_checkpoint.resolve()
    digest = hashlib.sha256(source_checkpoint.read_bytes()).hexdigest()
    artifact = {
        "format_version": 1,
        "checkpoint": str(source_checkpoint),
        "checkpoint_sha256": digest,
        "student": report["student"],
        "teacher": report["teacher"],
        "seed": report["seed"],
        "validation_blur_sigma": report["blur_sigma"],
        "validation_confuser_cap_pct": report["validation_confuser_cap_pct"],
        "budget_parameters": weights["pairs"][0]["updates"][METHODS[0]].numel() * 2,
        "pairs": pairs,
    }
    with destination.open("xb") as output:
        torch.save(artifact, output)
    print(f"Saved {len(pairs)} sparse class-pair edits to {destination}")


def apply(artifact_path, checkpoint, target, confuser, method, cap, device):
    artifact = torch.load(artifact_path, map_location="cpu", weights_only=True)
    model_name = artifact["student"]
    if checkpoint is None:
        checkpoint = Path(artifact["checkpoint"])
    checkpoint = Path(checkpoint).resolve()
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != artifact["checkpoint_sha256"]:
        raise ValueError("The edit artifact was generated for different student weights.")
    model = load_model(model_name, checkpoint, device)
    match = next((row for row in artifact["pairs"]
                  if row["target"] == target and row["confuser"] == confuser), None)
    if match is None:
        raise ValueError("The artifact does not contain this directed class pair.")
    scale = match["local_scales"].get(str(cap), {}).get(method)
    if scale is None or not 0 <= float(scale) <= 1:
        raise ValueError("No validation-selected scale exists for this method and regression cap.")
    scale = float(scale)
    delta = match["updates"][method].to(model.fc.weight)
    with torch.no_grad():
        model.fc.weight.index_add_(0, torch.tensor([target, confuser], device=device), scale * delta)
    model.eval()
    print(f"Applied {method} edit {target}->{confuser} at scale {scale:g}")
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    make = commands.add_parser("pack", help="store only the two modified classifier rows per edit")
    make.add_argument("--report", required=True, type=Path)
    make.add_argument("--output", required=True, type=Path)
    use = commands.add_parser("apply", help="return a model with one selected directed edit")
    use.add_argument("--artifact", required=True, type=Path)
    use.add_argument("--checkpoint", type=Path, help="defaults to the saved source checkpoint")
    use.add_argument("--target", required=True, type=int)
    use.add_argument("--confuser", required=True, type=int)
    use.add_argument("--method", choices=METHODS, default="probe_boundary")
    use.add_argument("--cap", type=float, choices=(0.25, 0.5), default=0.5)
    use.add_argument("--device", choices=("cpu", "cuda"),
                     default="cuda" if torch.cuda.is_available() else "cpu")
    use.add_argument("--output", required=True, type=Path, help="save the edited model state")
    args = parser.parse_args()

    if args.command == "pack":
        if args.output.exists():
            parser.error("The output must not exist.")
        compact(args.report, args.output)
    else:
        if not 0 <= args.target < 100 or not 0 <= args.confuser < 100 or args.target == args.confuser:
            parser.error("Target and confuser must be different CIFAR-100 class indices.")
        if args.output.suffix != ".pt" or args.output.exists():
            parser.error("--output must be a new .pt file.")
        artifact = torch.load(args.artifact, map_location="cpu", weights_only=True)
        case = next((row for row in artifact["pairs"]
                     if row["target"] == args.target and row["confuser"] == args.confuser), None)
        if case is None or args.method not in case["updates"]:
            parser.error("The artifact does not contain this directed edit.")
        model = apply(args.artifact, args.checkpoint, args.target, args.confuser,
                      args.method, args.cap, torch.device(args.device))
        with args.output.open("xb") as output:
            torch.save({"model": model.cpu().state_dict(), "teacher": artifact["teacher"],
                        "student": artifact["student"], "seed": artifact["seed"],
                        "edit": {"target": args.target, "confuser": args.confuser,
                                 "method": args.method, "cap": args.cap}}, output)
        print(f"Saved edited model to {args.output}")


if __name__ == "__main__":
    main()

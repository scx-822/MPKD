"""Screen teacher-guided classifier-head editing on a held-out CIFAR-100 split."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import CIFAR100

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mdistiller.dataset.cifar100 import get_cifar100_test_transform
from mdistiller.models import cifar_model_dict


STUDENT_CKPT = ROOT / "output/cifar100_baselines/crld_proto,res32x4,res8x4/student_best"
TEACHER_CKPT = ROOT / "download_ckpts/cifar_teachers/resnet32x4_vanilla/ckpt_epoch_240.pth"
OUTPUT_DIR = ROOT / "output/weight_edit_smoke"


def load_model(name: str, checkpoint_path: Path, device: torch.device) -> torch.nn.Module:
    model = cifar_model_dict[name][0](num_classes=100)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state = checkpoint.get("model", checkpoint)
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


@torch.inference_mode()
def collect(model, dataset, indices, batch_size, device):
    loader = DataLoader(
        Subset(dataset, indices), batch_size=batch_size, shuffle=False, num_workers=0
    )
    features, logits, labels = [], [], []
    for images, target in loader:
        output, aux = model(images.to(device))
        features.append(aux["pooled_feat"].float().cpu())
        logits.append(output.float().cpu())
        labels.append(target.long())
    return torch.cat(features), torch.cat(logits), torch.cat(labels)


def stratified_split(targets, edit_per_class, val_per_class, seed):
    rng = np.random.default_rng(seed)
    edit, validation = [], []
    targets = np.asarray(targets)
    for cls in range(100):
        indices = np.flatnonzero(targets == cls)
        rng.shuffle(indices)
        if len(indices) < edit_per_class + val_per_class:
            raise ValueError(f"Class {cls} has too few samples for the requested split")
        edit.extend(indices[:edit_per_class])
        validation.extend(indices[edit_per_class : edit_per_class + val_per_class])
    return edit, validation


def metrics(logits: torch.Tensor, labels: torch.Tensor):
    top = logits.topk(5, dim=1).indices
    return {
        "top1": float((top[:, 0] == labels).float().mean().item() * 100),
        "top5": float((top == labels[:, None]).any(dim=1).float().mean().item() * 100),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--edit-per-class", type=int, default=80)
    parser.add_argument("--val-per-class", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--ridge", type=float, default=100.0)
    parser.add_argument("--preserve-weight", type=float, default=0.25)
    args = parser.parse_args()

    for checkpoint in (STUDENT_CKPT, TEACHER_CKPT):
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(min(8, torch.get_num_threads()))
    dataset = CIFAR100(
        root=str(ROOT / "data"),
        train=True,
        download=False,
        transform=get_cifar100_test_transform(),
    )
    edit_indices, val_indices = stratified_split(
        dataset.targets, args.edit_per_class, args.val_per_class, args.seed
    )
    teacher = load_model("resnet32x4", TEACHER_CKPT, device)
    student = load_model("resnet8x4", STUDENT_CKPT, device)

    edit_features, edit_student, edit_labels = collect(
        student, dataset, edit_indices, args.batch_size, device
    )
    _, edit_teacher, _ = collect(
        teacher, dataset, edit_indices, args.batch_size, device
    )
    val_features, val_student, val_labels = collect(
        student, dataset, val_indices, args.batch_size, device
    )
    _, val_teacher, _ = collect(
        teacher, dataset, val_indices, args.batch_size, device
    )

    teacher_correct = edit_teacher.argmax(1).eq(edit_labels)
    student_wrong = edit_student.argmax(1).ne(edit_labels)
    edit_mask = teacher_correct & student_wrong
    if edit_mask.sum().item() < 20:
        raise RuntimeError(
            f"Only {edit_mask.sum().item()} eligible correction samples; "
            "increase --edit-per-class before interpreting this test."
        )

    x = torch.cat([edit_features, torch.ones(len(edit_features), 1)], dim=1).double()
    residual = (edit_teacher - edit_student).double()
    weights = torch.full((len(x),), args.preserve_weight, dtype=torch.double)
    weights[edit_mask] = 1.0
    sqrt_weights = weights.sqrt().unsqueeze(1)
    xw = x * sqrt_weights
    rw = residual * sqrt_weights
    gram = xw.T @ xw
    ridge = torch.eye(gram.size(0), dtype=torch.double) * args.ridge
    ridge[-1, -1] = args.ridge * 0.01
    edit_map = torch.linalg.solve(gram + ridge, xw.T @ rw).float()

    val_x = torch.cat([val_features, torch.ones(len(val_features), 1)], dim=1)
    delta_logits = val_x @ edit_map
    selected = []
    for scale in (0.0, 0.1, 0.25, 0.5, 0.75, 1.0):
        edited = val_student + scale * delta_logits
        result = {
            "scale": scale,
            **metrics(edited, val_labels),
            "teacher_top1": metrics(val_teacher, val_labels)["top1"],
        }
        selected.append(result)
    best = max(selected, key=lambda row: (row["top1"], row["top5"], -row["scale"]))
    chosen_logits = val_student + best["scale"] * delta_logits

    test_dataset = CIFAR100(
        root=str(ROOT / "data"),
        train=False,
        download=False,
        transform=get_cifar100_test_transform(),
    )
    test_indices = list(range(len(test_dataset)))
    test_features, test_student, test_labels = collect(
        student, test_dataset, test_indices, args.batch_size, device
    )
    _, test_teacher, _ = collect(
        teacher, test_dataset, test_indices, args.batch_size, device
    )
    test_x = torch.cat([test_features, torch.ones(len(test_features), 1)], dim=1)
    test_edited = test_student + best["scale"] * (test_x @ edit_map)
    test_edit_like = test_teacher.argmax(1).eq(test_labels) & test_student.argmax(1).ne(test_labels)
    test_preserve = ~test_edit_like

    val_teacher_correct = val_teacher.argmax(1).eq(val_labels)
    val_student_wrong = val_student.argmax(1).ne(val_labels)
    val_edit_like = val_teacher_correct & val_student_wrong
    val_preserve = ~val_edit_like
    report = {
        "split_seed": args.seed,
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "dataset": "CIFAR-100 train split for edit/scale selection; official test evaluated once afterward",
        "split_note": "The MPKD checkpoint was trained on the full CIFAR-100 training set, so the edit/validation samples are not unseen by the base student.",
        "teacher_checkpoint": str(TEACHER_CKPT.relative_to(ROOT)),
        "student_checkpoint": str(STUDENT_CKPT.relative_to(ROOT)),
        "edit_samples": len(edit_indices),
        "validation_samples": len(val_indices),
        "eligible_edit_samples": int(edit_mask.sum().item()),
        "eligible_edit_fraction": float(edit_mask.float().mean().item()),
        "edited_parameter_count": int(edit_map.numel()),
        "student_parameter_count": sum(p.numel() for p in student.parameters()),
        "edited_parameter_fraction": float(
            edit_map.numel() / sum(p.numel() for p in student.parameters())
        ),
        "ridge": args.ridge,
        "preserve_weight": args.preserve_weight,
        "scale_sweep": selected,
        "selected_scale_on_validation": best["scale"],
        "baseline_validation": metrics(val_student, val_labels),
        "edited_validation": metrics(chosen_logits, val_labels),
        "teacher_validation": metrics(val_teacher, val_labels),
        "edit_like_validation_count": int(val_edit_like.sum().item()),
        "edit_like_baseline_top1": metrics(val_student[val_edit_like], val_labels[val_edit_like])["top1"]
        if val_edit_like.any()
        else None,
        "edit_like_edited_top1": metrics(chosen_logits[val_edit_like], val_labels[val_edit_like])["top1"]
        if val_edit_like.any()
        else None,
        "preserve_validation_count": int(val_preserve.sum().item()),
        "preserve_baseline_top1": metrics(val_student[val_preserve], val_labels[val_preserve])["top1"],
        "preserve_edited_top1": metrics(chosen_logits[val_preserve], val_labels[val_preserve])["top1"],
        "official_test_exploratory_only": {
            "note": "Evaluated once after selecting edit scale; no test-set tuning.",
            "baseline": metrics(test_student, test_labels),
            "edited": metrics(test_edited, test_labels),
            "teacher": metrics(test_teacher, test_labels),
            "edit_like_count": int(test_edit_like.sum().item()),
            "edit_like_baseline_top1": metrics(test_student[test_edit_like], test_labels[test_edit_like])["top1"]
            if test_edit_like.any()
            else None,
            "edit_like_edited_top1": metrics(test_edited[test_edit_like], test_labels[test_edit_like])["top1"]
            if test_edit_like.any()
            else None,
            "preserve_count": int(test_preserve.sum().item()),
            "preserve_baseline_top1": metrics(test_student[test_preserve], test_labels[test_preserve])["top1"],
            "preserve_edited_top1": metrics(test_edited[test_preserve], test_labels[test_preserve])["top1"],
        },
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    report_path = OUTPUT_DIR / f"head_edit_smoke_seed{args.seed}.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    with (OUTPUT_DIR / f"head_edit_scale_sweep_seed{args.seed}.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=selected[0].keys())
        writer.writeheader()
        writer.writerows(selected)

    print(json.dumps(report, indent=2))
    print(f"Saved: {report_path}")


if __name__ == "__main__":
    main()

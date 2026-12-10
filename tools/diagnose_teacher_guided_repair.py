"""Measure whether MPKD targets reliably point toward residual student errors."""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision.datasets import CIFAR100

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mdistiller.dataset import get_dataset_strong
from mdistiller.dataset.cifar100 import get_cifar100_train_transform_strong
from mdistiller.engine.cfg import CFG, merge_cfg_from_file
from mdistiller.models import cifar_model_dict
from tools.train_proto import (
    aggregate_prototype_logits,
    build_multicenter_prototypes,
    mine_reliable_teacher_features,
    positive_gain_proto_fusion,
    set_training_seed,
    split_logits_and_pooled_feature,
)


CONFIG = ROOT / "configs/cifar100/mpkd/res32x4_res8x4.yaml"
STUDENT_CKPT = ROOT / "output/cifar100_baselines/crld_proto,res32x4,res8x4/student_best"
TEACHER_CKPT = ROOT / "download_ckpts/cifar_teachers/resnet32x4_vanilla/ckpt_epoch_240.pth"
OUTPUT_DIR = ROOT / "output/weight_edit_diagnosis"


def load_student(checkpoint_path: Path, device: torch.device):
    model = cifar_model_dict["resnet8x4"][0](num_classes=100)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint.get("model", checkpoint), strict=True)
    return model.to(device).eval()


def load_teacher(checkpoint_path: Path, device: torch.device):
    model = cifar_model_dict["resnet32x4"][0](num_classes=100)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state = checkpoint.get("model", checkpoint)
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


def summarize(base: torch.Tensor, correct: torch.Tensor):
    count = int((base & correct).sum().item())
    base_count = int(base.sum().item())
    return {
        "count": count,
        "fraction_all_percent": 100.0 * count / max(1, base.numel()),
        "fraction_student_errors_percent": (
            100.0 * count / base_count if base_count else None
        ),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--max-test-samples", type=int, default=0)
    args = parser.parse_args()

    for path in (CONFIG, STUDENT_CKPT, TEACHER_CKPT):
        if not path.is_file():
            raise FileNotFoundError(path)

    set_training_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(min(8, torch.get_num_threads()))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    config = CFG.clone()
    merge_cfg_from_file(config, str(CONFIG))
    config.defrost()
    config.SOLVER.BATCH_SIZE = args.batch_size
    config.DATASET.NUM_WORKERS = 0
    config.freeze()
    train_loader, _, _, num_classes = get_dataset_strong(config)

    teacher = load_teacher(TEACHER_CKPT, device)
    student = load_student(STUDENT_CKPT, device)
    with torch.inference_mode():
        probe = torch.zeros(1, 3, 32, 32, device=device)
        _, pooled = split_logits_and_pooled_feature(teacher(probe))
    feature_dim = int(pooled.flatten(1).shape[1])

    print("Building MPKD prototypes from filtered weak-view training features...")
    class_features = mine_reliable_teacher_features(
        teacher=teacher,
        train_loader=train_loader,
        num_classes=num_classes,
        device=device,
        tau_w=float(config.MPKD.PROTO_TAU_W),
        max_features_per_class=None,
        apply_sample_filter=True,
    )
    prototypes = build_multicenter_prototypes(
        class_features=class_features,
        num_classes=num_classes,
        K=int(config.MPKD.PROTO_K),
        device=device,
        feature_dim=feature_dim,
    )
    del class_features

    test_data = CIFAR100(
        root=str(ROOT / "data"),
        train=False,
        download=False,
        transform=get_cifar100_train_transform_strong(),
    )
    test_count = len(test_data) if args.max_test_samples <= 0 else min(
        len(test_data), args.max_test_samples
    )
    test_loader = DataLoader(
        torch.utils.data.Subset(test_data, range(test_count)),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )

    rows = []
    teacher_temp = float(config.MPKD.TEMPERATURE)
    proto_temp = float(config.MPKD.PROTO_TEMP)
    proto_k = int(config.MPKD.PROTO_K)
    fusion_scale = float(config.MPKD.PROTO_FUSION_SCALE)
    fusion_mode = str(config.MPKD.PROTO_FUSION_MODE)
    use_uncertainty = bool(config.MPKD.PROTO_GATE_UNCERTAINTY)
    use_agreement = bool(config.MPKD.PROTO_GATE_AGREEMENT)
    use_positive_gain = bool(config.MPKD.PROTO_GATE_POSITIVE_GAIN)
    use_confidence = bool(config.MPKD.PROTO_GATE_CONFIDENCE)
    max_entropy = float(np.log(num_classes))
    offset = 0

    with torch.inference_mode():
        for views, labels in test_loader:
            image_weak, image_strong = views[0].to(device), views[1].to(device)
            labels = labels.to(device)

            logits_tw, _ = split_logits_and_pooled_feature(teacher(image_weak))
            logits_ts, feature_ts = split_logits_and_pooled_feature(teacher(image_strong))
            logits_ss, _ = split_logits_and_pooled_feature(student(image_strong))

            p_tw = F.softmax(logits_tw, dim=1)
            p_ts_raw = F.softmax(logits_ts, dim=1)
            p_ts = F.softmax(logits_ts / teacher_temp, dim=1)
            p_student = F.softmax(logits_ss, dim=1)

            feature_ts = F.normalize(feature_ts.flatten(1), dim=1)
            flat_prototypes = prototypes.reshape(num_classes * proto_k, feature_dim)
            similarities = (feature_ts @ flat_prototypes.t()).view(-1, num_classes, proto_k)
            prototype_logits = aggregate_prototype_logits(
                similarities / proto_temp,
                str(config.MPKD.PROTO_AGGREGATION),
            )
            p_proto = F.softmax(prototype_logits, dim=1)

            weak_anchor = p_tw.argmax(dim=1)
            entropy_ts = -(
                p_ts_raw * p_ts_raw.clamp_min(1e-8).log()
            ).sum(dim=1)
            uncertainty = entropy_ts / max_entropy
            p_fused = positive_gain_proto_fusion(
                p_ts,
                p_proto,
                weak_anchor,
                uncertainty,
                fusion_scale=fusion_scale,
                fusion_mode=fusion_mode,
                use_uncertainty=use_uncertainty,
                use_agreement=use_agreement,
                use_positive_gain=use_positive_gain,
                use_proto_confidence=use_confidence,
            )

            # Mirror the configured reliability gate so the diagnostic can
            # distinguish a correct prototype target from a zero-weight target.
            anchor_index = weak_anchor[:, None]
            agreement = p_proto.argmax(dim=1).eq(weak_anchor).float()
            teacher_anchor = p_ts.gather(1, anchor_index).squeeze(1)
            proto_anchor = p_proto.gather(1, anchor_index).squeeze(1)
            positive_gain = (
                (proto_anchor - teacher_anchor).clamp_min(0.0)
                / (proto_anchor + 1e-8)
            ).clamp(0.0, 1.0)
            proto_entropy = -(
                p_proto * p_proto.clamp_min(1e-8).log()
            ).sum(dim=1)
            proto_confidence = (
                1.0 - proto_entropy / max_entropy
            ).clamp(0.0, 1.0)
            gate = torch.full_like(uncertainty, fusion_scale)
            if fusion_mode == "gated":
                if use_uncertainty:
                    gate *= uncertainty
                if use_agreement:
                    gate *= agreement
                if use_positive_gain:
                    gate *= positive_gain
                if use_confidence:
                    gate *= proto_confidence
            gate.clamp_(0.0, 1.0)

            pred_sw = logits_ss.argmax(dim=1)
            pred_tw = logits_tw.argmax(dim=1)
            pred_ts = logits_ts.argmax(dim=1)
            pred_proto = p_proto.argmax(dim=1)
            pred_fused = p_fused.argmax(dim=1)
            student_wrong = pred_sw.ne(labels)
            weak_teacher_correct = pred_tw.eq(labels)
            fused_correct = pred_fused.eq(labels)
            direction_candidate = student_wrong & weak_teacher_correct & gate.gt(0)

            for i in range(labels.numel()):
                rows.append(
                    {
                        "index": offset + i,
                        "label": int(labels[i]),
                        "student_strong_pred": int(pred_sw[i]),
                        "teacher_weak_pred": int(pred_tw[i]),
                        "teacher_strong_pred": int(pred_ts[i]),
                        "prototype_pred": int(pred_proto[i]),
                        "fused_target_pred": int(pred_fused[i]),
                        "student_wrong": int(student_wrong[i]),
                        "teacher_weak_correct": int(weak_teacher_correct[i]),
                        "teacher_strong_correct": int(pred_ts[i].eq(labels[i])),
                        "prototype_correct": int(pred_proto[i].eq(labels[i])),
                        "fused_target_correct": int(fused_correct[i]),
                        "fused_target_true_prob": float(p_fused[i, labels[i]]),
                        "raw_teacher_true_prob": float(p_ts[i, labels[i]]),
                        "gate": float(gate[i]),
                        "direction_candidate": int(direction_candidate[i]),
                    }
                )
            offset += labels.numel()

    def tensor(key, dtype=torch.bool):
        return torch.tensor([row[key] for row in rows], dtype=dtype)

    student_wrong = tensor("student_wrong")
    weak_correct = tensor("teacher_weak_correct")
    fused_correct = tensor("fused_target_correct")
    proto_correct = tensor("prototype_correct")
    teacher_strong_correct = tensor("teacher_strong_correct")
    candidate = tensor("direction_candidate")
    gates = tensor("gate", dtype=torch.float32)

    summary = {
        "seed": args.seed,
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "dataset": "CIFAR-100 official test, weak/strong paired views",
        "caveat": "Exploratory diagnosis only: this checkpoint's best epoch was selected using test_acc; do not treat these figures as an independent final evaluation.",
        "checkpoint": str(STUDENT_CKPT.relative_to(ROOT)),
        "prototype_config": {
            "tau_w": float(config.MPKD.PROTO_TAU_W),
            "K": int(config.MPKD.PROTO_K),
            "temperature": proto_temp,
            "fusion_mode": fusion_mode,
            "fusion_scale": fusion_scale,
        },
        "samples": len(rows),
        "student_strong_top1_percent": 100.0 * (1.0 - float(student_wrong.float().mean())),
        "teacher_weak_top1_percent": 100.0 * float(weak_correct.float().mean()),
        "student_error_count": int(student_wrong.sum()),
        "student_error_rate_percent": 100.0 * float(student_wrong.float().mean()),
        "among_student_errors": {
            "weak_teacher_correct": summarize(student_wrong, weak_correct),
            "strong_teacher_correct": summarize(student_wrong, teacher_strong_correct),
            "prototype_target_correct": summarize(student_wrong, proto_correct),
            "fused_mpkd_target_correct": summarize(student_wrong, fused_correct),
            "fused_correct_and_positive_gate": summarize(student_wrong, candidate & fused_correct),
        },
        "direction_candidate_count": int(candidate.sum()),
        "direction_candidate_fused_target_correct_percent": (
            100.0 * float(fused_correct[candidate].float().mean()) if candidate.any() else None
        ),
        "gate": {
            "positive_fraction_percent": 100.0 * float(gates.gt(0).float().mean()),
            "mean_all": float(gates.mean()),
            "mean_student_errors": float(gates[student_wrong].mean()) if student_wrong.any() else None,
            "mean_direction_candidates": float(gates[candidate].mean()) if candidate.any() else None,
        },
        "interpretation": "A target is only a plausible repair signal when the student is wrong, the weak-view teacher supports the label, the fused MPKD target supports the label, and the gate is nonzero.",
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    summary_path = OUTPUT_DIR / f"residual_diagnosis_seed{args.seed}.json"
    rows_path = OUTPUT_DIR / f"residual_diagnosis_samples_seed{args.seed}.csv"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with rows_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(summary, indent=2))
    print(f"Saved summary: {summary_path}")
    print(f"Saved samples: {rows_path}")


if __name__ == "__main__":
    main()

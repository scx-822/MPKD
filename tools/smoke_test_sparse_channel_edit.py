"""Compare small post-MPKD classifier edits under matched channel budgets."""

from __future__ import annotations

import argparse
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
from mdistiller.dataset.cifar100 import get_cifar100_test_transform, get_cifar100_train_transform_strong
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
OUTPUT_DIR = ROOT / "output/weight_edit_smoke"


def load_model(name, path, device):
    model = cifar_model_dict[name][0](num_classes=100)
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint.get("model", checkpoint), strict=True)
    return model.to(device).eval()


def target_and_gate(logits_w, logits_s, feature_s, prototypes, cfg):
    classes, k, dim = prototypes.shape
    p_w = F.softmax(logits_w, dim=1)
    p_s_raw = F.softmax(logits_s, dim=1)
    p_s = F.softmax(logits_s / float(cfg.MPKD.TEMPERATURE), dim=1)
    feature_s = F.normalize(feature_s.flatten(1), dim=1)
    sim = (feature_s @ prototypes.reshape(classes * k, dim).t()).view(-1, classes, k)
    proto_logits = aggregate_prototype_logits(
        sim / float(cfg.MPKD.PROTO_TEMP), str(cfg.MPKD.PROTO_AGGREGATION)
    )
    p_proto = F.softmax(proto_logits, dim=1)
    weak_anchor = p_w.argmax(dim=1)
    entropy_s = -(p_s_raw * p_s_raw.clamp_min(1e-8).log()).sum(dim=1)
    uncertainty = entropy_s / float(np.log(classes))
    p_fused = positive_gain_proto_fusion(
        p_s,
        p_proto,
        weak_anchor,
        uncertainty,
        fusion_scale=float(cfg.MPKD.PROTO_FUSION_SCALE),
        fusion_mode=str(cfg.MPKD.PROTO_FUSION_MODE),
        use_uncertainty=bool(cfg.MPKD.PROTO_GATE_UNCERTAINTY),
        use_agreement=bool(cfg.MPKD.PROTO_GATE_AGREEMENT),
        use_positive_gain=bool(cfg.MPKD.PROTO_GATE_POSITIVE_GAIN),
        use_proto_confidence=bool(cfg.MPKD.PROTO_GATE_CONFIDENCE),
    )

    anchor_index = weak_anchor[:, None]
    agreement = p_proto.argmax(1).eq(weak_anchor).float()
    teacher_anchor = p_s.gather(1, anchor_index).squeeze(1)
    proto_anchor = p_proto.gather(1, anchor_index).squeeze(1)
    gain = ((proto_anchor - teacher_anchor).clamp_min(0.0) / (proto_anchor + 1e-8)).clamp(0, 1)
    proto_entropy = -(p_proto * p_proto.clamp_min(1e-8).log()).sum(1)
    proto_confidence = (1.0 - proto_entropy / float(np.log(classes))).clamp(0, 1)
    gate = torch.full_like(uncertainty, float(cfg.MPKD.PROTO_FUSION_SCALE))
    if str(cfg.MPKD.PROTO_FUSION_MODE) == "gated":
        if cfg.MPKD.PROTO_GATE_UNCERTAINTY:
            gate *= uncertainty
        if cfg.MPKD.PROTO_GATE_AGREEMENT:
            gate *= agreement
        if cfg.MPKD.PROTO_GATE_POSITIVE_GAIN:
            gate *= gain
        if cfg.MPKD.PROTO_GATE_CONFIDENCE:
            gate *= proto_confidence
    return p_fused, gate.clamp(0, 1), weak_anchor


def gather_training_calibration(loader, teacher, student, prototypes, cfg, batches, device):
    features, student_logits, teacher_weak, targets, target_probs, gates = [], [], [], [], [], []
    for batch_id, batch in enumerate(loader):
        if batch_id >= batches:
            break
        views, labels = batch[0], batch[1].to(device)
        image_w, image_s = views[0].to(device), views[1].to(device)
        with torch.no_grad():
            logits_w, _ = split_logits_and_pooled_feature(teacher(image_w))
            logits_s, feature_s = split_logits_and_pooled_feature(teacher(image_s))
            logits_student, feature_student = split_logits_and_pooled_feature(student(image_s))
            p_fused, gate, _ = target_and_gate(logits_w, logits_s, feature_s, prototypes, cfg)
        features.append(feature_student.flatten(1).detach())
        student_logits.append(logits_student.detach())
        teacher_weak.append(logits_w.detach())
        targets.append(labels.detach())
        target_probs.append(p_fused.detach())
        gates.append(gate.detach())
    return tuple(torch.cat(items) for items in (features, student_logits, teacher_weak, targets, target_probs, gates))


def channel_scores(features, logits, labels, targets, eligible, weight, bias, temperature):
    h = features[eligible].detach().requires_grad_(True)
    y = labels[eligible]
    q = targets[eligible]
    predicted = F.linear(h, weight, bias)
    ce = F.cross_entropy(predicted, y)
    kd = F.kl_div(
        F.log_softmax(predicted / temperature, dim=1), q, reduction="none"
    ).sum(1).mean() * temperature**2
    grad = torch.autograd.grad(ce + kd, h)[0]
    return (h * grad).abs().mean(0)


def fit_masked_edit(
    features, logits, labels, targets, eligible, mask, weight, bias,
    steps, lr, temperature, mode, max_relative_delta,
):
    delta = torch.zeros_like(weight, requires_grad=True)
    channel_mask = mask.to(weight.dtype).view(1, -1)
    parameter_mask = channel_mask.expand_as(weight)
    max_delta_norm = max_relative_delta * weight[parameter_mask.bool()].norm()
    delta.register_hook(lambda grad: grad * parameter_mask)
    optimizer = torch.optim.Adam([delta], lr=lr)
    edit_idx = eligible.nonzero(as_tuple=False).flatten()
    keep_idx = (~eligible).nonzero(as_tuple=False).flatten()
    old_keep = F.softmax(logits[keep_idx], dim=1).detach()

    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        edit_logits = F.linear(features[edit_idx], weight + delta, bias)
        loss = F.cross_entropy(edit_logits, labels[edit_idx])
        if mode != "label_only":
            loss = loss + F.kl_div(
                F.log_softmax(edit_logits / temperature, dim=1),
                targets[edit_idx],
                reduction="batchmean",
            ) * temperature**2
        keep_logits = F.linear(features[keep_idx], weight + delta, bias)
        keep_loss = F.kl_div(
            F.log_softmax(keep_logits, dim=1), old_keep, reduction="batchmean"
        )
        regularizer = (delta * parameter_mask).pow(2).sum() / parameter_mask.sum().clamp_min(1)
        loss = loss + 2.0 * keep_loss + 0.01 * regularizer
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            delta.mul_(parameter_mask)
            delta_norm = delta.norm()
            if delta_norm > max_delta_norm:
                delta.mul_(max_delta_norm / delta_norm.clamp_min(1e-12))
    return delta.detach()


def accuracy(logits, labels):
    top = logits.topk(5, dim=1).indices
    return {
        "top1": 100.0 * float(top[:, 0].eq(labels).float().mean()),
        "top5": 100.0 * float(top.eq(labels[:, None]).any(1).float().mean()),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--calibration-batches", type=int, default=80)
    parser.add_argument("--edit-channel-fraction", type=float, default=0.1)
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--max-relative-delta", type=float, default=0.05)
    args = parser.parse_args()

    for path in (CONFIG, STUDENT_CKPT, TEACHER_CKPT):
        if not path.is_file():
            raise FileNotFoundError(path)
    set_training_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(min(8, torch.get_num_threads()))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cfg = CFG.clone()
    merge_cfg_from_file(cfg, str(CONFIG))
    cfg.defrost()
    cfg.SOLVER.BATCH_SIZE = args.batch_size
    cfg.DATASET.NUM_WORKERS = 0
    cfg.freeze()
    train_loader, _, _, num_classes = get_dataset_strong(cfg)
    teacher = load_model("resnet32x4", TEACHER_CKPT, device)
    student = load_model("resnet8x4", STUDENT_CKPT, device)
    with torch.inference_mode():
        _, probe_feature = split_logits_and_pooled_feature(
            teacher(torch.zeros(1, 3, 32, 32, device=device))
        )
    feature_dim = probe_feature.flatten(1).shape[1]

    prototype_seed = 42
    prototype_cache = OUTPUT_DIR / "cifar100_res32x4_mp_proto_seed42.pt"
    if prototype_cache.is_file():
        cache = torch.load(prototype_cache, map_location="cpu", weights_only=False)
        expected = {
            "K": int(cfg.MPKD.PROTO_K),
            "tau_w": float(cfg.MPKD.PROTO_TAU_W),
            "proto_temp": float(cfg.MPKD.PROTO_TEMP),
            "aggregation": str(cfg.MPKD.PROTO_AGGREGATION),
        }
        if cache["settings"] != expected:
            raise RuntimeError(f"Prototype cache settings do not match: {cache['settings']}")
        prototypes = cache["prototypes"].to(device)
    else:
        print("Mining reliable training features and constructing fixed prototypes...")
        set_training_seed(prototype_seed)
        random.seed(prototype_seed)
        np.random.seed(prototype_seed)
        class_features = mine_reliable_teacher_features(
            teacher, train_loader, num_classes, device=device,
            tau_w=float(cfg.MPKD.PROTO_TAU_W), apply_sample_filter=True,
        )
        prototypes = build_multicenter_prototypes(
            class_features, num_classes, K=int(cfg.MPKD.PROTO_K),
            device=device, feature_dim=feature_dim,
        )
        del class_features
        prototype_cache.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "settings": {
                    "K": int(cfg.MPKD.PROTO_K),
                    "tau_w": float(cfg.MPKD.PROTO_TAU_W),
                    "proto_temp": float(cfg.MPKD.PROTO_TEMP),
                    "aggregation": str(cfg.MPKD.PROTO_AGGREGATION),
                },
                "prototypes": prototypes.cpu(),
            },
            prototype_cache,
        )

    set_training_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)

    features, logits, teacher_weak, labels, targets, gates = gather_training_calibration(
        train_loader, teacher, student, prototypes, cfg,
        args.calibration_batches, device,
    )
    student_wrong = logits.argmax(1).ne(labels)
    weak_correct = teacher_weak.argmax(1).eq(labels)
    eligible = student_wrong & weak_correct & targets.argmax(1).eq(labels) & gates.gt(0)
    if eligible.sum().item() < 20:
        raise RuntimeError(
            f"Only {eligible.sum().item()} trusted residual samples in calibration subset; "
            "increase --calibration-batches before running edits."
        )

    weight = student.fc.weight.detach().clone()
    bias = student.fc.bias.detach().clone()
    temperature = float(cfg.MPKD.TEMPERATURE)
    scores = channel_scores(features, logits, labels, targets, eligible, weight, bias, temperature)
    channel_count = max(1, round(feature_dim * args.edit_channel_fraction))
    selected = torch.topk(scores, channel_count).indices
    selected_mask = torch.zeros(feature_dim, dtype=torch.bool, device=device)
    selected_mask[selected] = True
    generator = torch.Generator(device=device).manual_seed(args.seed + 1000)
    random_mask = torch.zeros_like(selected_mask)
    random_mask[torch.randperm(feature_dim, generator=generator, device=device)[:channel_count]] = True
    dense_mask = torch.ones_like(selected_mask)

    variants = {
        "selected_mpkd_target": (selected_mask, "mpkd"),
        "random_mpkd_target": (random_mask, "mpkd"),
        "selected_label_only": (selected_mask, "label_only"),
        "dense_mpkd_target": (dense_mask, "mpkd"),
    }
    deltas = {}
    for name, (mask, mode) in variants.items():
        print(f"Fitting {name} ({int(mask.sum())} channels)...")
        deltas[name] = fit_masked_edit(
            features, logits, labels, targets, eligible, mask,
            weight, bias, args.steps, 0.01, temperature, mode,
            args.max_relative_delta,
        )

    clean_data = CIFAR100(
        root=str(ROOT / "data"), train=False, download=False,
        transform=get_cifar100_test_transform(),
    )
    clean_loader = DataLoader(clean_data, batch_size=args.batch_size, shuffle=False, num_workers=0)
    strong_data = CIFAR100(
        root=str(ROOT / "data"), train=False, download=False,
        transform=get_cifar100_train_transform_strong(),
    )
    strong_loader = DataLoader(strong_data, batch_size=args.batch_size, shuffle=False, num_workers=0)

    clean_features, clean_logits, clean_labels = [], [], []
    set_training_seed(777)
    random.seed(777)
    np.random.seed(777)
    with torch.inference_mode():
        for images, target in clean_loader:
            logits_s, feat_s = split_logits_and_pooled_feature(student(images.to(device)))
            clean_features.append(feat_s.flatten(1))
            clean_logits.append(logits_s)
            clean_labels.append(target.to(device))
    clean_features = torch.cat(clean_features)
    clean_logits = torch.cat(clean_logits)
    clean_labels = torch.cat(clean_labels)

    strong_features, strong_logits, strong_labels = [], [], []
    strong_eligible, strong_correct_base = [], []
    with torch.inference_mode():
        for views, target in strong_loader:
            image_w, image_s = views[0].to(device), views[1].to(device)
            target = target.to(device)
            logits_w, _ = split_logits_and_pooled_feature(teacher(image_w))
            logits_t_s, feat_t_s = split_logits_and_pooled_feature(teacher(image_s))
            logits_s, feat_s = split_logits_and_pooled_feature(student(image_s))
            q, gate, _ = target_and_gate(logits_w, logits_t_s, feat_t_s, prototypes, cfg)
            candidate = (
                logits_s.argmax(1).ne(target)
                & logits_w.argmax(1).eq(target)
                & q.argmax(1).eq(target)
                & gate.gt(0)
            )
            strong_features.append(feat_s.flatten(1))
            strong_logits.append(logits_s)
            strong_labels.append(target)
            strong_eligible.append(candidate)
            strong_correct_base.append(logits_s.argmax(1).eq(target))
    strong_features = torch.cat(strong_features)
    strong_logits = torch.cat(strong_logits)
    strong_labels = torch.cat(strong_labels)
    strong_eligible = torch.cat(strong_eligible)
    strong_correct_base = torch.cat(strong_correct_base)

    report = {
        "seed": args.seed,
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "checkpoint": str(STUDENT_CKPT.relative_to(ROOT)),
        "prototype_seed": prototype_seed,
        "strong_view_evaluation_seed": 777,
        "calibration": {
            "samples": int(labels.numel()),
            "trusted_residual_samples": int(eligible.sum()),
            "trusted_residual_fraction_percent": 100.0 * float(eligible.float().mean()),
            "edited_channels": channel_count,
            "feature_channels": feature_dim,
            "steps": args.steps,
            "max_relative_delta_of_editable_weights": args.max_relative_delta,
        },
        "caveat": "Exploratory only: the base checkpoint's best epoch was selected using CIFAR-100 test accuracy, and this test set has already been inspected in the preceding diagnostic.",
        "clean_test": {"baseline": accuracy(clean_logits, clean_labels)},
        "strong_view_test": {
            "baseline": accuracy(strong_logits, strong_labels),
            "candidate_count": int(strong_eligible.sum()),
            "candidate_baseline_top1": 100.0 * float(strong_correct_base[strong_eligible].float().mean())
            if strong_eligible.any() else None,
        },
        "edits": {},
    }
    for name, delta in deltas.items():
        clean_edited = F.linear(clean_features, weight + delta, bias)
        strong_edited = F.linear(strong_features, weight + delta, bias)
        was_wrong = strong_logits.argmax(1).ne(strong_labels)
        now_correct = strong_edited.argmax(1).eq(strong_labels)
        was_correct = strong_logits.argmax(1).eq(strong_labels)
        now_wrong = strong_edited.argmax(1).ne(strong_labels)
        report["clean_test"][name] = accuracy(clean_edited, clean_labels)
        report["strong_view_test"][name] = accuracy(strong_edited, strong_labels)
        report["edits"][name] = {
            "test_candidate_rescue_percent": 100.0 * float(now_correct[strong_eligible].float().mean())
            if strong_eligible.any() else None,
            "all_error_rescues": int((was_wrong & now_correct).sum()),
            "regressions_from_correct": int((was_correct & now_wrong).sum()),
            "delta_l2": float(delta.norm()),
            "delta_l2_percent_full_head": 100.0 * float(delta.norm() / weight.norm()),
            "delta_l2_percent_editable_block": 100.0 * float(
                delta.norm() / weight[:, (selected_mask if name.startswith("selected") else random_mask if name == "random_mpkd_target" else dense_mask)].norm()
            ),
            "delta_nonzero_parameters": int(delta.count_nonzero()),
        }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    report_path = OUTPUT_DIR / f"sparse_channel_edit_seed{args.seed}.json"
    delta_path = OUTPUT_DIR / f"sparse_channel_edit_deltas_seed{args.seed}.pt"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    torch.save({name: delta.cpu() for name, delta in deltas.items()}, delta_path)
    print(json.dumps(report, indent=2))
    print(f"Saved report: {report_path}")
    print(f"Saved deltas: {delta_path}")


if __name__ == "__main__":
    main()

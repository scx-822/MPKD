"""Train the MPKD or matched CRLD student for CIFAR-100 post-distillation editing."""

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import CIFAR100

from mdistiller.dataset.cifar100 import (
    get_cifar100_train_transform,
    get_cifar100_train_transform_strong,
    get_data_folder,
)
from mdistiller.engine.cfg import CFG
from mdistiller.engine.utils import adjust_learning_rate
from tools.targeted_weight_edit import BATCH_SIZE, STUDENT, TEACHER, data_split, load_model
from tools.train_proto import MPKD_CRLD, precompute_multicenter_prototypes, set_training_seed


CONFIG = Path(__file__).resolve().parents[1] / "configs/cifar100/mpkd/res56_res20.yaml"


def fit(args, device):
    if args.checkpoint.exists():
        raise FileExistsError(args.checkpoint)

    cfg = CFG.clone()
    cfg.merge_from_file(str(CONFIG))
    cfg.MPKD.PROTO_ENABLED = args.method == "mpkd"
    cfg.MPKD.PROTO_TEMP = args.proto_temperature
    solver = cfg.SOLVER
    solver.LR *= BATCH_SIZE / solver.BATCH_SIZE
    solver.BATCH_SIZE = BATCH_SIZE
    solver.LR_DECAY_STAGES = [
        max(1, round(stage * args.epochs / solver.EPOCHS)) for stage in solver.LR_DECAY_STAGES
    ]
    solver.EPOCHS = args.epochs

    set_training_seed(args.seed)
    dataset = CIFAR100(get_data_folder(), train=True, download=False)
    train_ids, edit_ids, val_ids = data_split(torch.tensor(dataset.targets), args.seed)
    subset = Subset(dataset, train_ids.tolist())
    teacher = load_model(TEACHER, None, device).requires_grad_(False).eval()
    student = load_model(STUDENT, None, device)

    prototypes = None
    if cfg.MPKD.PROTO_ENABLED:
        dataset.transform = get_cifar100_train_transform()
        prototypes = precompute_multicenter_prototypes(
            teacher,
            DataLoader(subset, batch_size=solver.BATCH_SIZE),
            len(dataset.classes),
            K=cfg.MPKD.PROTO_K,
            device=device,
            feature_dim=teacher.fc.in_features,
            tau_w=cfg.MPKD.PROTO_TAU_W,
        )

    # Match the two arms' training order and augmentations after offline mining.
    set_training_seed(args.seed)
    dataset.transform = get_cifar100_train_transform_strong()
    workers = 2 if device.type == "cuda" else 0
    train_loader = DataLoader(
        subset, batch_size=solver.BATCH_SIZE, shuffle=True, pin_memory=device.type == "cuda",
        num_workers=workers, persistent_workers=workers > 0,
    )
    distiller = MPKD_CRLD(student, teacher, cfg, precomputed_prototypes=prototypes).train()
    optimizer = torch.optim.SGD(
        student.parameters(), lr=solver.LR, momentum=solver.MOMENTUM, weight_decay=solver.WEIGHT_DECAY,
    )
    amp = args.bf16 and device.type == "cuda" and torch.cuda.is_bf16_supported()

    for epoch in range(1, solver.EPOCHS + 1):
        adjust_learning_rate(epoch, cfg, optimizer)
        correct = torch.zeros((), device=device)
        for (weak, strong), labels in train_loader:
            weak = weak.to(device=device, memory_format=torch.channels_last, non_blocking=True)
            strong = strong.to(device=device, memory_format=torch.channels_last, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                logits, losses = distiller(image_w=weak, image_s=strong, target=labels)
            loss = sum(losses.values())
            loss.backward()
            optimizer.step()
            correct += logits.detach().argmax(1).eq(labels).sum()
        top1 = 100 * correct.item() / len(subset)
        print(f"{args.method.upper()} epoch {epoch}/{solver.EPOCHS} | train top-1 {top1:.2f}%", flush=True)

    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    with args.checkpoint.open("xb") as output:
        torch.save({
            "model": student.cpu().state_dict(),
            "seed": args.seed,
            "epochs": solver.EPOCHS,
            "method": args.method,
            "teacher": TEACHER,
            "student": STUDENT,
            "split": {
                "dataset": "cifar100",
                "partition": "train",
                "training_images": len(subset),
                "edit_images": len(edit_ids),
                "validation_images": len(val_ids),
            },
            "config": str(CONFIG.relative_to(CONFIG.parents[3])),
            "prototype_temperature": cfg.MPKD.PROTO_TEMP if cfg.MPKD.PROTO_ENABLED else None,
            "solver": {
                "batch_size": solver.BATCH_SIZE,
                "lr": solver.LR,
                "lr_decay_stages": solver.LR_DECAY_STAGES,
                "bf16_autocast": amp,
                "data_workers": workers,
            },
        }, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", required=True, type=str.lower, choices=("mpkd", "crld"))
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=240)
    parser.add_argument("--proto-temperature", type=float, default=0.35)
    parser.add_argument("--bf16", action="store_true", help="use reduced precision for timing comparisons")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    if args.proto_temperature <= 0:
        parser.error("--proto-temperature must be positive")
    if not 0 <= args.seed < 2**32:
        parser.error("--seed must be in [0, 2**32)")
    if not torch.cuda.is_available():
        parser.error("the existing MPKD_CRLD implementation requires CUDA")

    torch.set_float32_matmul_precision("high")
    fit(args, torch.device("cuda"))


if __name__ == "__main__":
    main()

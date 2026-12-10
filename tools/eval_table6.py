"""Evaluate the five ResNet110-to-ResNet32 ablation students sequentially."""

import argparse
import csv
import gc
import re
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from mdistiller.dataset.cifar100 import get_cifar100_test_transform, get_data_folder
from mdistiller.models.cifar import cifar_model_dict
from tools.evaluate_robustness import PairedStrongCIFAR100, evaluate_loader


GROUPS = ("I,ablation_a", "II,ablation_a", "III,ablation_a", "IV,ablation_b", "V,ablation_e")
FIELDS = ("configuration", "standard_top1", "standard_top5", "strong_top1", "checkpoint")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=Path("output/table6_res110_res32"))
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    args = parser.parse_args()

    checkpoints = []
    for group in GROUPS:
        directory = args.run_dir / group
        checkpoint = directory / "student_best"
        worklog = directory / "worklog.txt"
        if not checkpoint.is_file() or not worklog.is_file():
            parser.error(f"Missing checkpoint or worklog for {group}: {directory}")
        log = worklog.read_text(encoding="utf-8", errors="replace")
        if not re.search(r"(?m)^best_acc\s+[\d.]+\s*\Z", log):
            parser.error(f"Training is incomplete for {group}: {worklog}")
        checkpoints.append(checkpoint)

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.15)

    # The clean and strong loaders share a single copy of the test images.
    strong = PairedStrongCIFAR100(get_data_folder(), n=2, repeat=0, seed=2026)
    strong.base.transform = get_cifar100_test_transform()
    clean_loader = DataLoader(strong.base, batch_size=16, num_workers=0)
    strong_loader = DataLoader(strong, batch_size=16, num_workers=0)
    rows = []
    for group, checkpoint in zip(GROUPS, checkpoints):
        model = cifar_model_dict["resnet32"][0](num_classes=100)
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(payload["model"], strict=True)
        del payload
        model.to(device).eval()
        top1, top5 = evaluate_loader(model, clean_loader, device)
        strong_top1, _ = evaluate_loader(model, strong_loader, device)
        name = group.split(",")[0]
        rows.append((name, f"{top1:.2f}", f"{top5:.2f}", f"{strong_top1:.2f}", str(checkpoint)))
        print(f"{name} | standard Top-1 {top1:.2f}% | standard Top-5 {top5:.2f}% | strong Top-1 {strong_top1:.2f}%", flush=True)
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    result = args.run_dir / "table6_metrics.csv"
    with result.open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(FIELDS)
        writer.writerows(rows)
    print(f"Saved {result}")


if __name__ == "__main__":
    main()

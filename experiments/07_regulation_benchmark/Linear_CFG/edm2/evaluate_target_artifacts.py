#!/usr/bin/env python3
"""Evaluate target-class confidence and monochromatic-area proxies.

The target classifier is torchvision ResNet-50 V2. Black/white fractions use
the same strict RGB rule as the existing artifact audit:
black iff max(R,G,B) < 0.3, white iff min(R,G,B) > 0.6.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.models import ResNet50_Weights, resnet50


DEFAULT_ROOT = Path("/path/to/outputs/generated_50k")
DEFAULT_OUTPUT = Path('/path/to/workspace/Linear_CFG/edm2/evaluate_target_artifacts.py').parent / "target_artifact_results"


class ManifestImages(Dataset):
    def __init__(self, run_dir: Path, max_images: int | None = None):
        self.run_dir = run_dir
        with (run_dir / "manifest.csv").open(newline="") as handle:
            self.rows = list(csv.DictReader(handle))
        if max_images is not None:
            self.rows = self.rows[:max_images]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows[idx]
        with Image.open(self.run_dir / row["image"]) as image:
            image = TF.pil_to_tensor(image.convert("RGB"))
        return (
            int(row["index"]),
            int(row["noise_seed"]),
            int(row["class_idx"]),
            row["image"],
            image,
        )


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("method")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--max-images", type=int, default=None)
    parser.add_argument("--dark-threshold", type=float, default=0.3)
    parser.add_argument("--white-threshold", type=float, default=0.6)
    return parser.parse_args()


def summary(values: np.ndarray):
    return {
        "mean": float(values.mean()),
        "std": float(values.std(ddof=1)),
        "median": float(np.median(values)),
        "p05": float(np.quantile(values, 0.05)),
        "p95": float(np.quantile(values, 0.95)),
    }


def main():
    args = parse_args()
    run_dir = (args.root / args.method).resolve()
    if not (run_dir / "manifest.csv").exists():
        raise FileNotFoundError(run_dir / "manifest.csv")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda")
    weights = ResNet50_Weights.IMAGENET1K_V2
    model = resnet50(weights=weights).to(device).eval()
    preprocess = weights.transforms()
    categories = weights.meta["categories"]

    dataset = ManifestImages(run_dir, args.max_images)
    loader = DataLoader(
        dataset,
        batch_size=args.batch,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True,
        persistent_workers=args.workers > 0,
    )
    records = []
    started = time.time()
    written = 0
    dark_u8 = round(args.dark_threshold * 255)
    white_u8 = round(args.white_threshold * 255)
    with torch.inference_mode():
        for batch_idx, batch in enumerate(loader):
            indices, seeds, classes, relpaths, images = batch
            images = images.to(device, non_blocking=True)
            classes_gpu = classes.to(device, non_blocking=True)

            black_fraction = (images.amax(dim=1) < dark_u8).float().mean(dim=(1, 2))
            white_fraction = (images.amin(dim=1) > white_u8).float().mean(dim=(1, 2))
            mono_fraction = torch.maximum(black_fraction, white_fraction)

            logits = model(preprocess(images))
            probs = logits.softmax(dim=1)
            rows = torch.arange(len(classes_gpu), device=device)
            target_prob = probs[rows, classes_gpu]
            target_rank = (probs > target_prob[:, None]).sum(dim=1) + 1
            top1 = logits.argmax(dim=1).eq(classes_gpu)
            top5 = logits.topk(5, dim=1).indices.eq(classes_gpu[:, None]).any(dim=1)
            entropy = -(probs * probs.clamp_min(1e-12).log()).sum(dim=1)

            arrays = [
                x.cpu().numpy() for x in (
                    target_prob, target_rank, top1, top5, entropy,
                    black_fraction, white_fraction, mono_fraction,
                )
            ]
            for pos in range(len(indices)):
                records.append((
                    int(indices[pos]), int(seeds[pos]), int(classes[pos]),
                    categories[int(classes[pos])], relpaths[pos],
                    float(arrays[0][pos]), int(arrays[1][pos]),
                    int(arrays[2][pos]), int(arrays[3][pos]),
                    float(arrays[4][pos]), float(arrays[5][pos]),
                    float(arrays[6][pos]), float(arrays[7][pos]),
                ))
            written += len(indices)
            if batch_idx % 100 == 0 or written == len(dataset):
                elapsed = time.time() - started
                print(
                    f"{args.method}: {written}/{len(dataset)} "
                    f"({written / max(elapsed, 1):.1f} img/s)",
                    flush=True,
                )

    columns = [
        "index", "noise_seed", "class_idx", "class_name", "image",
        "target_prob", "target_rank", "target_top1", "target_top5",
        "prediction_entropy", "black_fraction", "white_fraction", "mono_fraction",
    ]
    output_csv = args.output_dir / f"{args.method}.csv"
    with output_csv.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        writer.writerows(records)

    array = np.asarray(
        [[r[5], r[9], r[10], r[11], r[12]] for r in records], dtype=np.float64
    )
    result = {
        "method": args.method,
        "n": len(records),
        "classifier": "torchvision ResNet50_Weights.IMAGENET1K_V2",
        "dark_threshold": args.dark_threshold,
        "white_threshold": args.white_threshold,
        "target_prob": summary(array[:, 0]),
        "target_top1": float(np.mean([r[7] for r in records])),
        "target_top5": float(np.mean([r[8] for r in records])),
        "prediction_entropy": summary(array[:, 1]),
        "black_fraction": summary(array[:, 2]),
        "white_fraction": summary(array[:, 3]),
        "mono_fraction": summary(array[:, 4]),
        "mono_fraction_ge_0.3": float(np.mean(array[:, 4] >= 0.3)),
        "seconds": round(time.time() - started, 1),
    }
    (args.output_dir / f"{args.method}.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

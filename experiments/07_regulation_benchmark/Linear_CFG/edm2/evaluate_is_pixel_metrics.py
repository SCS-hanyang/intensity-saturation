#!/usr/bin/env python3
"""Compute full-50k Inception Score and per-image saturation/contrast."""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

import metrics_common as mc
from evaluate_first_100_classes import inception_score


ROOT = Path("/path/to/outputs/generated_50k")
OUTPUT = Path('/path/to/workspace/Linear_CFG/edm2/evaluate_is_pixel_metrics.py').parent / "is_pixel_results"


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("method")
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--is-splits", type=int, default=10)
    parser.add_argument("--is-seed", type=int, default=0)
    return parser.parse_args()


def main():
    args = parse_args()
    run_dir = args.root / args.method
    with (run_dir / "manifest.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 50000:
        raise ValueError(f"{args.method}: expected 50,000 images, got {len(rows)}")
    paths = [str(run_dir / row["image"]) for row in rows]
    args.output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda")
    detector = mc.InceptionV3Detector()
    loader = mc.make_loader(paths, args.batch, args.workers)
    probabilities = torch.empty((len(rows), 1008), dtype=torch.float32)
    saturation = np.empty(len(rows), dtype=np.float32)
    contrast = np.empty(len(rows), dtype=np.float32)
    written = 0
    started = time.time()
    with torch.inference_mode():
        for batch_idx, images in enumerate(loader):
            images = images.to(device, non_blocking=True)
            sat, con = mc.saturation_contrast(images)
            probs = detector.probabilities(
                images.permute(0, 3, 1, 2).contiguous()
            ).to(torch.float32)
            count = len(images)
            sl = slice(written, written + count)
            probabilities[sl] = probs.cpu()
            saturation[sl] = sat.cpu().numpy()
            contrast[sl] = con.cpu().numpy()
            written += count
            if batch_idx % 50 == 0 or written == len(rows):
                elapsed = time.time() - started
                print(
                    f"{args.method}: {written}/{len(rows)} "
                    f"({written / max(elapsed, 1):.1f} img/s)",
                    flush=True,
                )
    if written != len(rows):
        raise RuntimeError(f"read {written}, expected {len(rows)}")

    is_result = inception_score(probabilities, args.is_splits, args.is_seed)
    output_csv = args.output_dir / f"{args.method}.csv"
    with output_csv.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["index", "noise_seed", "class_idx", "image", "saturation", "contrast"]
        )
        for row, sat, con in zip(rows, saturation, contrast):
            writer.writerow([
                row["index"], row["noise_seed"], row["class_idx"], row["image"],
                f"{sat:.8f}", f"{con:.8f}",
            ])
    result = {
        "method": args.method,
        "n_images": len(rows),
        **is_result,
        "saturation": float(saturation.mean()),
        "contrast": float(contrast.mean()),
        "seconds": round(time.time() - started, 1),
        "protocol": {
            "is": "StyleGAN Inception 1008-way probabilities, no output bias",
            "shuffle_before_splits": True,
            "saturation": "mean HSV saturation per image",
            "contrast": "BT.601 grayscale population standard deviation per image",
        },
    }
    (args.output_dir / f"{args.method}.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Evaluate the six requested runs: FID, IS, P/R, saturation and contrast."""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import torch

EDM2_DIR = Path('/path/to/workspace/Linear_CFG/common_50k/evaluate_metrics.py').parents[1] / "edm2"
sys.path.insert(0, str(EDM2_DIR))
import metrics_common as mc  # noqa: E402

METHODS = (
    "cfg_only",
    "apg_only",
    "cfg_cubic_z2",
    "cfg_cubic_z3",
    "apg_cubic_z2",
    "apg_cubic_z3",
)


def image_path(root: Path, index: int, per_class: int) -> Path:
    return root / "images" / f"class{index // per_class:04d}" / f"img{index:08d}.png"


def inception_score(probs: torch.Tensor, splits: int, seed: int) -> dict:
    generator = torch.Generator().manual_seed(seed)
    probs = probs[torch.randperm(len(probs), generator=generator)].double()
    if not bool((probs > 0).all()):
        raise RuntimeError("Inception returned non-positive probabilities")

    def score(part: torch.Tensor) -> float:
        marginal = part.mean(0, keepdim=True)
        return float((part * (part.log() - marginal.log())).sum(1).mean().exp())

    values = torch.tensor([score(part) for part in torch.tensor_split(probs, splits)])
    return {
        "inception_score": float(values.mean()),
        "inception_score_std": float(values.std(unbiased=False)),
        "inception_score_global": score(probs),
        "inception_score_splits": splits,
        "inception_score_shuffle_seed": seed,
    }


def validate(run: Path, num: int, classes: int, per_class: int) -> None:
    config_path, manifest_path = run / "config.json", run / "manifest.csv"
    if not config_path.is_file() or not manifest_path.is_file():
        raise FileNotFoundError(f"incomplete run metadata under {run}")
    config = json.loads(config_path.read_text())
    seeds = config.get("seeds", {})
    expected = {"num_classes": classes, "per_class": per_class, "index_range": [0, num]}
    for key, value in expected.items():
        if seeds.get(key) != value:
            raise RuntimeError(f"{config_path}: seeds.{key} != {value!r}")
    with manifest_path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != num:
        raise RuntimeError(f"{manifest_path}: {len(rows)} rows, expected {num}")
    for i, row in enumerate(rows):
        expected_row = {
            "index": str(i), "noise_seed": str(i), "class_idx": str(i // per_class),
            "image": str(Path("images") / f"class{i // per_class:04d}" / f"img{i:08d}.png"),
        }
        if row != expected_row:
            raise RuntimeError(f"manifest mismatch at image {i}: {row!r}")


def evaluate(args: argparse.Namespace) -> None:
    run = Path(args.outroot) / METHODS[args.method]
    validate(run, args.num, args.num_classes, args.per_class)
    paths = [str(image_path(run, i, args.per_class)) for i in range(args.num)]
    missing = [path for path in paths if not os.path.isfile(path)]
    if missing:
        raise FileNotFoundError(f"{len(missing)} PNGs missing; first: {missing[0]}")

    real_payload = torch.load(args.real_features, map_location="cpu")
    for key, value in {"n_images": args.num, "num_classes": args.num_classes,
                       "per_class": args.per_class}.items():
        if real_payload.get(key) != value:
            raise RuntimeError(f"real reference {key}={real_payload.get(key)!r}, expected {value}")

    device = torch.device(args.device)
    real = real_payload["features"].to(device, torch.float32)
    fake = torch.empty(args.num, mc.InceptionV3Detector.feature_dim, device=device)
    probs = torch.empty(args.num, 1008, dtype=torch.float32)
    detector = mc.InceptionV3Detector()
    accumulator = mc.FeatureAccumulator(mc.InceptionV3Detector.feature_dim, device)
    sat_sum = con_sum = 0.0
    written = 0
    started = time.time()
    for batch_idx, images in enumerate(mc.make_loader(paths, args.batch, args.workers)):
        images = images.to(device, non_blocking=True)
        sat, con = mc.saturation_contrast(images)
        nchw = images.permute(0, 3, 1, 2).contiguous()
        features = detector(nchw).float()
        probability = detector.probabilities(nchw).float().cpu()
        n = len(images)
        accumulator.add(features)
        fake[written:written + n] = features
        probs[written:written + n] = probability
        sat_sum += float(sat.sum())
        con_sum += float(con.sum())
        written += n
        if batch_idx % 100 == 0 or written == args.num:
            print(f"{run.name}: {written}/{args.num}", flush=True)

    mu, sigma = accumulator.finalize()
    reference = mc.load_reference_stats(args.ref)
    fid = mc.frechet_distance(mu, sigma, reference["fid"]["mu"], reference["fid"]["sigma"])
    precision, recall = mc.precision_recall(real, fake, args.pr_k, args.pr_chunk)
    result = {
        "method_index": args.method,
        "method": run.name,
        "n_images": args.num,
        "fid": fid,
        **inception_score(probs, args.is_splits, args.is_seed),
        "precision": precision,
        "recall": recall,
        "saturation": sat_sum / args.num,
        "contrast": con_sum / args.num,
        "protocol": {
            "fid_is_detector": "StyleGAN3 InceptionV3",
            "fid_reference": args.ref,
            "precision_recall": f"Kynkaanniemi et al. 2019, k={args.pr_k}",
            "real_features": os.path.abspath(args.real_features),
            "saturation": "mean HSV saturation in [0,1]",
            "contrast": "mean per-image RMS grayscale contrast in [0,1]",
        },
        "seconds": round(time.time() - started, 1),
    }
    (run / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


def summarize(outroot: str) -> None:
    rows = []
    for index, method in enumerate(METHODS):
        path = Path(outroot) / method / "results.json"
        if path.is_file():
            data = json.loads(path.read_text())
            rows.append({"method_index": index, **{key: data.get(key) for key in (
                "method", "n_images", "fid", "inception_score", "inception_score_std",
                "precision", "recall", "saturation", "contrast")}})
    if not rows:
        raise RuntimeError(f"no results found under {outroot}")
    path = Path(outroot) / "results_summary.csv"
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    print(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("method", type=int, nargs="?")
    parser.add_argument("--outroot", required=True)
    parser.add_argument("--real_features", required=True)
    parser.add_argument("--ref", default=mc.IMG512_REF_URL)
    parser.add_argument("--num", type=int, default=50000)
    parser.add_argument("--num_classes", type=int, default=1000)
    parser.add_argument("--per_class", type=int, default=50)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--pr_k", type=int, default=3)
    parser.add_argument("--pr_chunk", type=int, default=1024)
    parser.add_argument("--is_splits", type=int, default=10)
    parser.add_argument("--is_seed", type=int, default=20260812)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    if args.summarize:
        summarize(args.outroot)
    elif args.method is None or not 0 <= args.method < len(METHODS):
        parser.error(f"method must be 0..{len(METHODS)-1}")
    else:
        evaluate(args)


if __name__ == "__main__":
    main()

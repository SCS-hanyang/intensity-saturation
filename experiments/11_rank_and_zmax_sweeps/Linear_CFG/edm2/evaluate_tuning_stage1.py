#!/usr/bin/env python3
"""Evaluate or summarize the 5k cubic hyperparameter stage-1 sweep."""

import argparse
import csv
import json
import math
import os
import socket
import sys
import time
from collections import Counter

import torch

import metrics_common as mc
import tuning_stage1_common as protocol

METRICS = ("fid", "precision", "recall", "saturation", "contrast")


def parse_args():
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--run_dir", default=None)
    parser.add_argument("--summarize", action="store_true")
    parser.add_argument(
        "--root", default="/path/to/outputs/generated_cubic_tuning_stage1"
    )
    parser.add_argument("--guidance", choices=("cfg", "apg"), default="cfg")
    parser.add_argument(
        "--real_features",
        default="/path/to/outputs/generated_50k/_reference/real_inception_50k.pt",
    )
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--pr_k", type=int, default=3)
    parser.add_argument("--pr_chunk", type=int, default=1024)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.summarize == (args.run_dir is not None):
        parser.error("give exactly one of --run_dir or --summarize")
    return args


def validate_run(run_dir):
    config_path = os.path.join(run_dir, "config.json")
    manifest_path = os.path.join(run_dir, "manifest.csv")
    if not os.path.isfile(config_path) or not os.path.isfile(manifest_path):
        raise RuntimeError(f"missing config.json or manifest.csv under {run_dir}")
    with open(config_path) as handle:
        config = json.load(handle)
    sig = config.get("protocol_signature", {})
    expected = {
        "class_indices": list(protocol.CLASS_INDICES),
        "num_classes": protocol.NUM_CLASSES,
        "per_class": protocol.PER_CLASS,
        "n_images": protocol.TOTAL_IMAGES,
        "noise_seed_mapping": "noise_seed = local image index 0..4999",
    }
    for key, value in expected.items():
        if sig.get(key) != value:
            raise RuntimeError(
                f"{config_path}: protocol_signature.{key}={sig.get(key)!r}, "
                f"expected {value!r}"
            )
    if config.get("status") != "complete":
        raise RuntimeError(
            f"{run_dir} is not complete: status={config.get('status')!r}"
        )

    with open(manifest_path, newline="") as handle:
        reader = csv.DictReader(handle)
        fields = ["index", "noise_seed", "class_idx", "image"]
        if reader.fieldnames != fields:
            raise RuntimeError(f"manifest fields {reader.fieldnames!r} != {fields!r}")
        count = 0
        for count, row in enumerate(reader, start=1):
            index = count - 1
            expected_row = {
                "index": str(index),
                "noise_seed": str(index),
                "class_idx": str(protocol.class_for_index(index)),
                "image": protocol.relative_image_path(index),
            }
            if row != expected_row:
                raise RuntimeError(
                    f"manifest mismatch at data row {count}: {row!r} != "
                    f"{expected_row!r}"
                )
        if count != protocol.TOTAL_IMAGES:
            raise RuntimeError(
                f"manifest has {count} rows, expected {protocol.TOTAL_IMAGES}"
            )

    paths = [
        protocol.image_path(run_dir, i) for i in range(protocol.TOTAL_IMAGES)
    ]
    missing = [path for path in paths if not os.path.isfile(path)]
    if missing:
        raise RuntimeError(
            f"missing {len(missing)}/{protocol.TOTAL_IMAGES} PNGs; first={missing[0]}"
        )
    return config, paths


def select_real_features(payload):
    features = payload["features"]
    labels = torch.as_tensor(payload.get("class_indices"), dtype=torch.long)
    if labels.numel() != features.shape[0]:
        raise RuntimeError("real feature labels and features have different lengths")
    selected_classes = torch.as_tensor(protocol.CLASS_INDICES, dtype=torch.long)
    mask = torch.isin(labels, selected_classes)
    selected = features[mask].to(torch.float32)
    counts = Counter(labels[mask].tolist())
    expected = {class_idx: protocol.PER_CLASS for class_idx in protocol.CLASS_INDICES}
    if counts != Counter(expected):
        raise RuntimeError(
            f"real feature subset is not the requested 100 x 50 protocol: {counts}"
        )
    if selected.shape[0] != protocol.TOTAL_IMAGES:
        raise RuntimeError(
            f"real subset has {selected.shape[0]} features, "
            f"expected {protocol.TOTAL_IMAGES}"
        )
    return selected


def summarize(root, guidance):
    rows = []
    missing = []
    for task_id in range(protocol.NUM_COMBINATIONS):
        pcs, z_max = protocol.combo_from_task(task_id)
        name = protocol.run_name(guidance, pcs, z_max)
        path = os.path.join(root, name, "results.json")
        if not os.path.isfile(path):
            missing.append(path)
            continue
        with open(path) as handle:
            result = json.load(handle)
        if result.get("n_images") != protocol.TOTAL_IMAGES:
            raise RuntimeError(f"{path}: wrong n_images={result.get('n_images')}")
        row = {
            "task_id": task_id,
            "run_name": name,
            "guidance": guidance,
            "pcs": pcs,
            "n_pcs": int(pcs.split("-")[1]) + 1,
            "z_max": z_max,
            **{metric: result[metric] for metric in METRICS},
        }
        if not all(math.isfinite(float(row[m])) for m in METRICS):
            raise RuntimeError(f"{path}: non-finite metric")
        rows.append(row)

    if missing:
        print(f"warning: {len(missing)} grid cells missing", file=sys.stderr)
        for path in missing[:10]:
            print(f"  {path}", file=sys.stderr)
    if not rows:
        raise RuntimeError(f"no results found under {root}")

    os.makedirs(root, exist_ok=True)
    columns = (
        "task_id",
        "run_name",
        "guidance",
        "pcs",
        "n_pcs",
        "z_max",
        *METRICS,
    )
    csv_path = os.path.join(root, f"{guidance}_results_summary.csv")
    with open(csv_path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)

    json_path = os.path.join(root, f"{guidance}_results_summary.json")
    with open(json_path, "w") as handle:
        json.dump(
            {
                "protocol": {
                    "class_indices": list(protocol.CLASS_INDICES),
                    "num_classes": protocol.NUM_CLASSES,
                    "per_class": protocol.PER_CLASS,
                    "n_images_per_cell": protocol.TOTAL_IMAGES,
                    "expected_cells": protocol.NUM_COMBINATIONS,
                    "complete_cells": len(rows),
                },
                "results": rows,
            },
            handle,
            indent=2,
        )

    by_cell = {(row["pcs"], float(row["z_max"])): row for row in rows}
    for metric in METRICS:
        matrix_path = os.path.join(root, f"{guidance}_{metric}_matrix.csv")
        with open(matrix_path, "w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["pcs", *[f"z={z:g}" for z in protocol.Z_MAX_VALUES]])
            for pcs in protocol.PCS_SPECS:
                writer.writerow(
                    [
                        pcs,
                        *[
                            by_cell.get((pcs, z), {}).get(metric, "")
                            for z in protocol.Z_MAX_VALUES
                        ],
                    ]
                )

    print(
        f"summarized {len(rows)}/{protocol.NUM_COMBINATIONS} cells -> {csv_path}"
    )
    print("metric matrices:")
    for metric in METRICS:
        print(f"  {os.path.join(root, f'{guidance}_{metric}_matrix.csv')}")


@torch.no_grad()
def evaluate(args):
    run_dir = os.path.abspath(args.run_dir)
    config, paths = validate_run(run_dir)
    sig = config["protocol_signature"]
    payload = torch.load(args.real_features, map_location="cpu")
    real_cpu = select_real_features(payload)
    device = torch.device(args.device)
    real = real_cpu.to(device)

    real_acc = mc.FeatureAccumulator(mc.InceptionV3Detector.feature_dim, device)
    real_acc.add(real)
    real_stats = real_acc.finalize()

    detector = mc.InceptionV3Detector()
    fake = torch.empty(
        (protocol.TOTAL_IMAGES, mc.InceptionV3Detector.feature_dim),
        dtype=torch.float32,
        device=device,
    )
    fake_acc = mc.FeatureAccumulator(mc.InceptionV3Detector.feature_dim, device)
    saturation_sum = 0.0
    contrast_sum = 0.0
    written = 0
    started = time.time()
    loader = mc.make_loader(paths, args.batch, args.workers)
    for batch_idx, images in enumerate(loader):
        images = images.to(device, non_blocking=True)
        saturation, contrast = mc.saturation_contrast(images)
        saturation_sum += float(saturation.sum())
        contrast_sum += float(contrast.sum())
        features = detector(
            images.permute(0, 3, 1, 2).contiguous()
        ).to(torch.float32)
        fake_acc.add(features)
        fake[written : written + features.shape[0]] = features
        written += features.shape[0]
        if batch_idx % 20 == 0 or written == protocol.TOTAL_IMAGES:
            print(
                f"  features {written}/{protocol.TOTAL_IMAGES}",
                flush=True,
            )
    if written != protocol.TOTAL_IMAGES:
        raise RuntimeError(f"read {written} images, expected {protocol.TOTAL_IMAGES}")

    fake_stats = fake_acc.finalize()
    fid = mc.frechet_distance(*fake_stats, *real_stats)
    precision, recall = mc.precision_recall(
        real, fake, k=args.pr_k, chunk=args.pr_chunk
    )
    result = {
        "run_name": config["run_name"],
        "guidance": sig["guidance"],
        "pcs": sig["pcs"],
        "n_pcs": len(config["treatment"]["selected"]),
        "z_max": sig["z_max"],
        "n_images": protocol.TOTAL_IMAGES,
        "class_indices": list(protocol.CLASS_INDICES),
        "fid": fid,
        "precision": precision,
        "recall": recall,
        "saturation": saturation_sum / protocol.TOTAL_IMAGES,
        "contrast": contrast_sum / protocol.TOTAL_IMAGES,
        "seconds": round(time.time() - started, 1),
        "protocol": {
            "comparison": "matched generated and real 100 classes x 50 images",
            "fid_note": "subset FID for within-grid trend comparison, not FID-50k",
            "precision_recall": "Kynkaanniemi et al. 2019, k=3",
            "features": "StyleGAN3 InceptionV3 2048-d",
            "real_features": os.path.abspath(args.real_features),
            "same_noise_seeds_across_cells": True,
        },
        "env": {
            "torch": torch.__version__,
            "host": socket.gethostname(),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
    }
    out_path = os.path.join(run_dir, "results.json")
    with open(out_path, "w") as handle:
        json.dump(result, handle, indent=2)
    print(json.dumps(result, indent=2))
    print(f"wrote {out_path}")


def main():
    args = parse_args()
    if args.summarize:
        summarize(args.root, args.guidance)
    else:
        evaluate(args)


if __name__ == "__main__":
    main()

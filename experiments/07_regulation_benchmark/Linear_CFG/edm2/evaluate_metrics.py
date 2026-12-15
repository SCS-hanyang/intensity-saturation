#!/usr/bin/env python3
"""Compute FID, Precision, Recall, Saturation and Contrast for one generated set.

One process per method, so it pairs with ``generate_50k_variants.py`` on the same
GPU:

    CUDA_VISIBLE_DEVICES=0 python evaluate_metrics.py 0
    ...
    python evaluate_metrics.py --summarize        # collect all fourteen into one CSV

Everything comes from a single pass over the saved PNGs: InceptionV3 features feed
both FID and Precision/Recall, and Saturation and Contrast are read off the same
uint8 batches.  Reading the PNGs rather than recomputing latents means the metric
definitions can change without regenerating anything.

Requires ``prepare_real_reference.py`` to have been run once, for the real feature
bank that Precision and Recall need.

``METHOD_NAMES`` covers the runs in the method table.  A run produced by overriding a
method on the command line, such as ``--cubic_sigma_min``, lands in a directory that
is not in that list and is evaluated by path instead:

    python evaluate_metrics.py --images /path/to/outputs/generated_50k/cfg_cubic_z3_sig8.28

``--summarize`` only collects the method table, so those runs stay out of the
comparison CSV until they get an index of their own.
"""

import argparse
import csv
import json
import os
import socket
import sys
import time

import torch

import metrics_common as mc

EXPECTED_NUM_CLASSES = 1000
EXPECTED_PER_CLASS = 50

METHOD_NAMES = [
    "cfg_only",
    "apg_only",
    "cfg_dt",
    "cfg_ours_k0.95",
    "cfg_ours_k0.90",
    "apg_dt",
    "apg_ours_k0.95",
    "apg_ours_k0.90",
    "cfg_cubic_z15",
    "cfg_cubic_z3",
    "cfg_cubic_z5",
    "apg_cubic_z15",
    "apg_cubic_z3",
    "apg_cubic_z5",
]

SUMMARY_COLUMNS = [
    "method_index",
    "method",
    "n_images",
    "fid",
    "precision",
    "recall",
    "saturation",
    "contrast",
]


def image_path(outdir: str, index: int, per_class: int) -> str:
    """Must match ``generate_50k_variants.image_path``."""
    return os.path.join(
        outdir, "images", f"class{index // per_class:04d}",
        f"img{index:08d}.png",
    )


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate one generated set, or summarize all of them.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "method",
        type=int,
        nargs="?",
        default=None,
        help="method index; omit when using --summarize or --images",
    )
    parser.add_argument("--outroot", default="/path/to/outputs/generated_50k")
    parser.add_argument(
        "--images",
        default=None,
        help="evaluate this directory instead of a method index",
    )
    parser.add_argument(
        "--real_features",
        default="/path/to/outputs/generated_50k/_reference/real_inception_50k.pt",
    )
    parser.add_argument("--ref", default=mc.IMG512_REF_URL)
    parser.add_argument("--num", type=int, default=50000)
    parser.add_argument("--num_classes", type=int, default=1000)
    parser.add_argument("--per_class", type=int, default=50)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--pr_k", type=int, default=3)
    parser.add_argument("--pr_chunk", type=int, default=1024)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--summarize",
        action="store_true",
        help="read every results.json under --outroot and write results_summary.csv; "
        "methods with no results.json yet are reported as missing and skipped",
    )
    args = parser.parse_args()
    if not args.summarize and args.method is None and args.images is None:
        parser.error("give a method index, or --images, or --summarize")
    if args.method is not None and not 0 <= args.method < len(METHOD_NAMES):
        parser.error(f"method must be in [0, {len(METHOD_NAMES) - 1}]")
    if args.num <= 0 or args.num_classes <= 0 or args.per_class <= 0:
        parser.error("--num, --num_classes and --per_class must be positive")
    if args.num_classes * args.per_class != args.num:
        parser.error(
            "--num must equal --num_classes * --per_class "
            f"({args.num_classes} * {args.per_class} != {args.num})"
        )
    if (args.num_classes, args.per_class) != (
        EXPECTED_NUM_CLASSES, EXPECTED_PER_CLASS
    ):
        parser.error(
            "this experiment requires exactly 1000 classes x 50 images per class"
        )
    return args


def validate_generated_protocol(
    imgdir: str, num: int, num_classes: int, per_class: int
) -> None:
    """Verify the class-balanced protocol before reading generated images."""
    config_path = os.path.join(imgdir, "config.json")
    manifest_path = os.path.join(imgdir, "manifest.csv")
    if not os.path.isfile(config_path):
        raise RuntimeError(f"missing generation metadata: {config_path}")
    if not os.path.isfile(manifest_path):
        raise RuntimeError(f"missing generation manifest: {manifest_path}")

    with open(config_path) as handle:
        config = json.load(handle)
    output = config.get("output", {})
    layout = output.get("layout")
    if layout != "one_directory_per_class":
        raise RuntimeError(
            f"unsupported or unmigrated output layout in {config_path}: "
            f"{layout!r}"
        )
    seeds = config.get("seeds", {})
    expected_meta = {
        "num_classes": num_classes,
        "per_class": per_class,
        "index_range": [0, num],
    }
    for key, expected in expected_meta.items():
        if seeds.get(key) != expected:
            raise RuntimeError(
                f"generation protocol mismatch in {config_path}: seeds.{key}="
                f"{seeds.get(key)!r}, expected {expected!r}"
            )

    with open(manifest_path, newline="") as handle:
        reader = csv.DictReader(handle)
        expected_fields = ["index", "noise_seed", "class_idx", "image"]
        if reader.fieldnames != expected_fields:
            raise RuntimeError(
                f"unexpected manifest columns {reader.fieldnames!r}; "
                f"expected {expected_fields!r}"
            )
        count = 0
        for count, row in enumerate(reader, start=1):
            index = count - 1
            expected_row = {
                "index": str(index),
                "noise_seed": str(index),
                "class_idx": str(index // per_class),
                "image": os.path.join(
                    "images", f"class{index // per_class:04d}",
                    f"img{index:08d}.png",
                ),
            }
            if row != expected_row:
                raise RuntimeError(
                    f"class/seed mapping mismatch at manifest row {count + 1}: "
                    f"got {row!r}, expected {expected_row!r}"
                )
        if count != num:
            raise RuntimeError(
                f"manifest has {count} image rows, expected exactly {num}"
            )


def summarize(outroot: str) -> None:
    rows = []
    for index, name in enumerate(METHOD_NAMES):
        path = os.path.join(outroot, name, "results.json")
        if not os.path.isfile(path):
            print(f"  missing: {path}")
            continue
        with open(path) as handle:
            data = json.load(handle)
        rows.append(
            {
                "method_index": index,
                "method": name,
                "n_images": data.get("n_images"),
                "fid": data.get("fid"),
                "precision": data.get("precision"),
                "recall": data.get("recall"),
                "saturation": data.get("saturation"),
                "contrast": data.get("contrast"),
            }
        )
    if not rows:
        print("no results found", file=sys.stderr)
        sys.exit(1)

    out_csv = os.path.join(outroot, "results_summary.csv")
    with open(out_csv, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SUMMARY_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    width = max(len(row["method"]) for row in rows)
    header = f'{"method".ljust(width)}  {"FID":>8} {"Prec":>6} {"Rec":>6} {"Sat":>6} {"Con":>6}'
    print(header)
    print("-" * len(header))
    for row in rows:
        def fmt(key, digits):
            value = row[key]
            return "n/a" if value is None else f"{value:.{digits}f}"

        print(
            f'{row["method"].ljust(width)}  {fmt("fid", 3):>8} {fmt("precision", 4):>6} '
            f'{fmt("recall", 4):>6} {fmt("saturation", 4):>6} {fmt("contrast", 4):>6}'
        )
    print(f"\nwrote {out_csv}")


def main() -> None:
    args = parse_args()
    if args.summarize:
        summarize(args.outroot)
        return

    device = torch.device(args.device)
    if args.images is not None:
        imgdir = args.images
        method_index, method_name = None, os.path.basename(os.path.normpath(imgdir))
    else:
        method_index = args.method
        method_name = METHOD_NAMES[method_index]
        imgdir = os.path.join(args.outroot, method_name)
    print(f"evaluating {method_name}  ({imgdir})")

    validate_generated_protocol(
        imgdir, args.num, args.num_classes, args.per_class
    )

    paths = [
        image_path(imgdir, i, args.per_class) for i in range(args.num)
    ]
    missing = [p for p in paths[:: max(args.num // 1000, 1)] if not os.path.isfile(p)]
    if missing:
        print(
            f"error: sampled check found {len(missing)} missing files, first "
            f"{missing[0]}; generation is incomplete",
            file=sys.stderr,
        )
        sys.exit(2)

    real_payload = torch.load(args.real_features, map_location="cpu")
    for key, expected in {
        "num_classes": args.num_classes,
        "per_class": args.per_class,
        "n_images": args.num,
    }.items():
        if real_payload.get(key) != expected:
            raise RuntimeError(
                f"real-reference protocol mismatch: {key}="
                f"{real_payload.get(key)!r}, expected {expected!r}"
            )
    real = real_payload["features"].to(device, torch.float32)
    if real.shape[0] != args.num:
        raise RuntimeError(
            f"real-reference feature count {real.shape[0]} != expected {args.num}"
        )
    print(f"  real features: {tuple(real.shape)} from {args.real_features}")

    detector = mc.InceptionV3Detector()
    accumulator = mc.FeatureAccumulator(mc.InceptionV3Detector.feature_dim, device)
    fake = torch.empty(
        (args.num, mc.InceptionV3Detector.feature_dim),
        dtype=torch.float32,
        device=device,
    )
    saturation_sum = 0.0
    contrast_sum = 0.0

    loader = mc.make_loader(paths, args.batch, args.workers)
    written = 0
    start = time.time()
    with torch.no_grad():
        for batch_idx, images in enumerate(loader):
            images = images.to(device, non_blocking=True)  # N,H,W,3 uint8
            sat, con = mc.saturation_contrast(images)
            saturation_sum += float(sat.sum().item())
            contrast_sum += float(con.sum().item())

            nchw = images.permute(0, 3, 1, 2).contiguous()
            feats = detector(nchw).to(torch.float32)
            accumulator.add(feats)
            fake[written : written + feats.shape[0]] = feats
            written += feats.shape[0]

            if batch_idx % 100 == 0 or written == args.num:
                rate = written / max(time.time() - start, 1e-9)
                print(f"  features {written}/{args.num}  {rate:.1f} img/s", flush=True)

    if written != args.num:
        raise RuntimeError(f"read {written} images, expected {args.num}")

    mu, sigma = accumulator.finalize()
    reference = mc.load_reference_stats(args.ref)
    if "fid" not in reference:
        raise KeyError(f"reference has no fid statistics; keys = {list(reference)}")
    fid = mc.frechet_distance(
        mu, sigma, reference["fid"]["mu"], reference["fid"]["sigma"]
    )
    print(f"  fid = {fid:.4f}")

    precision, recall = mc.precision_recall(
        real, fake, k=args.pr_k, chunk=args.pr_chunk
    )
    print(f"  precision = {precision:.4f}  recall = {recall:.4f}")

    saturation = saturation_sum / args.num
    contrast = contrast_sum / args.num
    print(f"  saturation = {saturation:.4f}  contrast = {contrast:.4f}")

    results = {
        "method_index": method_index,
        "method": method_name,
        "images": os.path.abspath(imgdir),
        "n_images": args.num,
        "fid": fid,
        "precision": precision,
        "recall": recall,
        "saturation": saturation,
        "contrast": contrast,
        "fid_detail": {
            "detector": "InceptionV3, StyleGAN3 pickle, 2048-d",
            "reference": args.ref,
            "reference_note": "mu and sigma over the full ImageNet-512 training set",
            "protocol": "50,000 generated images, EDM2 calculate_metrics.py formula",
        },
        "precision_recall_detail": {
            "definition": "Kynkaanniemi et al. 2019, k-NN manifold estimation",
            "k": args.pr_k,
            "features": "same InceptionV3 2048-d features as FID",
            "real_features": os.path.abspath(args.real_features),
            "n_real": int(real.shape[0]),
            "real_selection": real_payload.get("selection"),
            "note": (
                "the APG paper reports precision and recall through the ADM suite "
                "at 10,000 images, so these are comparable within this experiment "
                "and not against that table"
            ),
        },
        "saturation_contrast_detail": {
            "source": "APG paper section 6.2",
            "saturation": "mean of the HSV saturation channel, averaged over images",
            "contrast": "RMS contrast, std of grayscale pixels, averaged over images",
            "grayscale_weights": list(mc.GRAYSCALE_WEIGHTS),
            "scale": "[0, 1]",
        },
        "env": {
            "torch": torch.__version__,
            "host": socket.gethostname(),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "seconds": round(time.time() - start, 1),
        },
    }
    out_path = os.path.join(imgdir, "results.json")
    with open(out_path, "w") as handle:
        json.dump(results, handle, indent=2)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Compute exact full-pixel ImageNet-64 Gaussian statistics.

By default this computes:
  * uncondition: every ImageNet train image;
  * class_0 .. class_9: each corresponding ImageNet train class.

Images use the EDM ImageNet-64 preprocessing: center square crop, Lanczos
resize to 64x64, RGB conversion, then uint8 -> [-1, 1].  Covariance is the
sample covariance (division by N-1), accumulated with a numerically stable
two-pass algorithm.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from imagenet_linear_data import ImageNetTrainDataset, uint8_to_scale


DEFAULT_CLASSES = tuple(range(10))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description="Compute ImageNet-64 unconditional and classwise mean/covariance.",
    )
    parser.add_argument("--data-root", type=Path, default=Path("/path/to/datasets/imagenet"))
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("/path/to/outputs/imagenet_gaussian_structure"),
    )
    parser.add_argument("--class-map-json", type=Path, default=None)
    parser.add_argument("--classes", type=int, nargs="+", default=list(DEFAULT_CLASSES))
    parser.add_argument("--resolution", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument(
        "--accumulation-dtype",
        choices=("float32", "float64"),
        default="float64",
        help="float64 is recommended for accurate eigendirections.",
    )
    parser.add_argument(
        "--save-dtype",
        choices=("float32", "float64"),
        default="float64",
    )
    parser.add_argument("--skip-uncondition", action="store_true")
    parser.add_argument("--skip-classes", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if args.resolution <= 0 or args.batch_size <= 0 or args.num_workers < 0:
        parser.error("resolution/batch-size must be positive and num-workers nonnegative")
    if not args.classes or any(not 0 <= idx <= 999 for idx in args.classes):
        parser.error("--classes must contain one or more indices in [0, 9]")
    if args.skip_uncondition and args.skip_classes:
        parser.error("Nothing to compute: both groups were skipped")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is unavailable")
    return args


def select_device(name: str) -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(name)


def make_loader(dataset: ImageNetTrainDataset, args: argparse.Namespace) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=args.num_workers > 0,
        drop_last=False,
    )


def progress(label: str, pass_idx: int, done: int, total: int, started: float) -> None:
    elapsed = max(time.time() - started, 1e-9)
    rate = done / elapsed
    eta = (total - done) / max(rate, 1e-9)
    print(
        f"[{label}] pass {pass_idx}/2: {done:,}/{total:,} "
        f"({rate:,.1f} img/s, ETA {eta / 60:.1f} min)",
        flush=True,
    )


@torch.no_grad()
def compute_statistics(
    dataset: ImageNetTrainDataset,
    label: str,
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    count = len(dataset)
    if count < 2:
        raise ValueError(f"{label} needs at least two images, got {count}")
    dim = 3 * args.resolution * args.resolution
    accumulation_dtype = getattr(torch, args.accumulation_dtype)
    print(
        f"\n[{label}] count={count:,}, shape=(3,{args.resolution},{args.resolution}), "
        f"D={dim:,}, accumulator={args.accumulation_dtype}, device={device}"
    )

    # Pass 1: mean.  Accumulate batch sums after conversion to the requested
    # precision, keeping the full vector on the compute device.
    vector_sum = torch.zeros(dim, dtype=accumulation_dtype, device=device)
    done = 0
    started = time.time()
    for images, _, _ in make_loader(dataset, args):
        flat = uint8_to_scale(images, "minus-one-one", device).to(accumulation_dtype)
        vector_sum.add_(flat.sum(dim=0))
        done += flat.shape[0]
        if done == count or done % max(args.batch_size * 100, 1) == 0:
            progress(label, 1, done, count, started)
    mean = vector_sum / count
    del vector_sum

    # Pass 2: centered scatter.  This is more stable than E[xx^T]-mu mu^T.
    gib = dim * dim * torch.tensor([], dtype=accumulation_dtype).element_size() / 2**30
    print(f"[{label}] allocating centered scatter matrix: {gib:.2f} GiB")
    scatter = torch.zeros((dim, dim), dtype=accumulation_dtype, device=device)
    done = 0
    started = time.time()
    for images, _, _ in make_loader(dataset, args):
        flat = uint8_to_scale(images, "minus-one-one", device).to(accumulation_dtype)
        flat.sub_(mean)
        scatter.addmm_(flat.T, flat)
        done += flat.shape[0]
        if done == count or done % max(args.batch_size * 10, 1) == 0:
            progress(label, 2, done, count, started)

    covariance = scatter.div_(count - 1)
    # X^T X is symmetric by construction; the eigendecomposition loader also
    # applies a final numerical symmetrization before torch.linalg.eigh.
    return mean, covariance


def atomic_torch_save(value, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


def save_group(
    dataset: ImageNetTrainDataset,
    group_name: str,
    class_idx: int | None,
    args: argparse.Namespace,
    device: torch.device,
) -> None:
    group_dir = args.output_dir / group_name
    mean_path = group_dir / "mean.pt"
    covariance_path = group_dir / "covariance.pt"
    metadata_path = group_dir / "metadata.json"
    if mean_path.is_file() and covariance_path.is_file() and not args.overwrite:
        print(f"[{group_name}] already exists; skipping (use --overwrite to replace)")
        return

    mean, covariance = compute_statistics(dataset, group_name, args, device)
    save_dtype = getattr(torch, args.save_dtype)
    mean_cpu = mean.to(device="cpu", dtype=save_dtype).contiguous()
    covariance_cpu = covariance.to(device="cpu", dtype=save_dtype).contiguous()
    atomic_torch_save(mean_cpu, mean_path)
    atomic_torch_save(covariance_cpu, covariance_path)

    class_record = None
    if class_idx is not None:
        wnid, label = dataset.class_mapping[class_idx]
        class_record = {"class_idx": class_idx, "wnid": wnid, "label": label}
    metadata = {
        "dataset": "ImageNet train",
        "data_root": str(args.data_root.expanduser().resolve()),
        "group": group_name,
        "class": class_record,
        "count": len(dataset),
        "image_shape": [3, args.resolution, args.resolution],
        "flat_dim": mean_cpu.numel(),
        "preprocessing": "center square crop, Lanczos resize, RGB",
        "pixel_scale": "minus-one-one",
        "covariance_estimator": "sample",
        "covariance_denominator": len(dataset) - 1,
        "accumulation_dtype": args.accumulation_dtype,
        "save_dtype": args.save_dtype,
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    group_dir.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"[{group_name}] saved mean: {mean_path}")
    print(f"[{group_name}] saved sample covariance: {covariance_path}")


def main() -> None:
    args = parse_args()
    device = select_device(args.device)
    args.output_dir = args.output_dir.expanduser()

    all_dataset = ImageNetTrainDataset(
        args.data_root,
        resolution=args.resolution,
        class_indices=None,
        class_map_json=args.class_map_json,
    )
    print(f"ImageNet train total: {len(all_dataset):,}")
    class_datasets: dict[int, ImageNetTrainDataset] = {}
    for class_idx in sorted(set(args.classes)):
        dataset = ImageNetTrainDataset(
            args.data_root,
            resolution=args.resolution,
            class_indices=[class_idx],
            class_map_json=args.class_map_json,
        )
        class_datasets[class_idx] = dataset
        wnid, label = dataset.class_mapping[class_idx]
        print(f"class {class_idx}: {len(dataset):,} ({wnid}, {label})")

    if not args.skip_uncondition:
        save_group(all_dataset, "uncondition", None, args, device)
    if not args.skip_classes:
        for class_idx, dataset in class_datasets.items():
            save_group(dataset, f"class_{class_idx}", class_idx, args, device)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Shared ImageNet-64 loading utilities for the linear-Gaussian experiments."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from torch.utils.data import Dataset


IMAGE_EXTENSIONS = {".jpeg", ".jpg", ".png"}


def resolve_train_dir(data_root: Path) -> Path:
    data_root = data_root.expanduser().resolve()
    train_dir = data_root / "train"
    if train_dir.is_dir():
        return train_dir
    if data_root.is_dir() and any(path.is_dir() for path in data_root.iterdir()):
        return data_root
    raise FileNotFoundError(f"Could not find ImageNet train directory under {data_root}")


def load_class_index(data_root: Path, class_map_json: Path | None = None) -> dict[int, tuple[str, str]]:
    data_root = data_root.expanduser().resolve()
    if class_map_json is None:
        candidates = (
            data_root / "imagenet_class_index.json",
            data_root.parent / "imagenet_class_index.json",
        )
        class_map_json = next((path for path in candidates if path.is_file()), None)
    if class_map_json is None or not class_map_json.is_file():
        raise FileNotFoundError(
            "Could not find imagenet_class_index.json. Pass --class-map-json explicitly."
        )

    payload = json.loads(class_map_json.read_text(encoding="utf-8"))
    mapping: dict[int, tuple[str, str]] = {}
    for raw_idx, value in payload.items():
        idx = int(raw_idx)
        if not isinstance(value, (list, tuple)) or len(value) < 2:
            raise ValueError(f"Invalid class mapping entry for index {idx}: {value!r}")
        mapping[idx] = (str(value[0]), str(value[1]))
    if set(mapping) != set(range(1000)):
        raise ValueError("ImageNet class mapping must contain exactly indices 0..999")
    return mapping


def list_imagenet_records(
    data_root: Path,
    class_indices: Iterable[int] | None,
    class_map_json: Path | None = None,
) -> tuple[list[tuple[Path, int]], dict[int, tuple[str, str]]]:
    """Return records in class-index then filename order."""
    train_dir = resolve_train_dir(data_root)
    mapping = load_class_index(data_root, class_map_json)
    selected = range(1000) if class_indices is None else sorted(set(class_indices))
    records: list[tuple[Path, int]] = []
    for class_idx in selected:
        if class_idx not in mapping:
            raise ValueError(f"Unknown ImageNet class index: {class_idx}")
        wnid = mapping[class_idx][0]
        class_dir = train_dir / wnid
        if not class_dir.is_dir():
            raise FileNotFoundError(
                f"ImageNet class {class_idx} ({wnid}) is missing: {class_dir}"
            )
        paths = sorted(
            path
            for path in class_dir.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
        if not paths:
            raise FileNotFoundError(f"No images found under {class_dir}")
        records.extend((path, class_idx) for path in paths)
    return records, mapping


def center_crop_resize_rgb(path: Path, resolution: int) -> torch.Tensor:
    """Match EDM dataset_tool.py center-crop + Lanczos preprocessing."""
    from PIL import Image

    with Image.open(path) as image:
        image = image.convert("RGB")
        width, height = image.size
        crop = min(width, height)
        left = (width - crop) // 2
        top = (height - crop) // 2
        image = image.crop((left, top, left + crop, top + crop))
        resampling = getattr(Image, "Resampling", Image).LANCZOS
        image = image.resize((resolution, resolution), resampling)
        array = np.array(image, dtype=np.uint8, copy=True)
    return torch.from_numpy(array).permute(2, 0, 1).contiguous()


class ImageNetTrainDataset(Dataset):
    def __init__(
        self,
        data_root: Path,
        resolution: int = 64,
        class_indices: Iterable[int] | None = None,
        class_map_json: Path | None = None,
    ) -> None:
        self.records, self.class_mapping = list_imagenet_records(
            data_root, class_indices, class_map_json
        )
        self.resolution = int(resolution)
        if self.resolution <= 0:
            raise ValueError("resolution must be positive")

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, int]:
        path, class_idx = self.records[index]
        image = center_crop_resize_rgb(path, self.resolution)
        return image, index, class_idx

    @property
    def image_shape(self) -> tuple[int, int, int]:
        return (3, self.resolution, self.resolution)

    def record_path(self, index: int) -> Path:
        return self.records[index][0]


def uint8_to_scale(images: torch.Tensor, pixel_scale: str, device: torch.device) -> torch.Tensor:
    flat = images.to(device=device, dtype=torch.float64, non_blocking=True).flatten(1)
    if pixel_scale == "minus-one-one":
        return flat.div_(127.5).sub_(1.0)
    if pixel_scale == "zero-one":
        return flat.div_(255.0)
    if pixel_scale == "uint8":
        return flat
    raise ValueError(f"Unknown pixel scale: {pixel_scale}")

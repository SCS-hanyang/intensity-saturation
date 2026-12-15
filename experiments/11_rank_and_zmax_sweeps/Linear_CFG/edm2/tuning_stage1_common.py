"""Shared protocol constants for the cubic hyperparameter stage-1 sweep.

The class list is an endpoint-excluded stratification of ImageNet indices using
floor(999 * i / 100). It is exactly 0, 9, 19, 29, ..., 989 and contains
100 unique classes. Every combination uses the same image indices and seeds.
"""

import os
from typing import Tuple

PCS_SPECS: Tuple[str, ...] = ("0-0", "0-1", "0-2", "0-3", "0-4", "0-9")
Z_MAX_VALUES: Tuple[float, ...] = (1.5, 2.0, 2.5, 3.0, 5.0)
CLASS_INDICES: Tuple[int, ...] = tuple((999 * i) // 100 for i in range(100))
PER_CLASS = 50
NUM_CLASSES = len(CLASS_INDICES)
TOTAL_IMAGES = NUM_CLASSES * PER_CLASS
NUM_COMBINATIONS = len(PCS_SPECS) * len(Z_MAX_VALUES)


def validate_protocol() -> None:
    assert NUM_CLASSES == 100
    assert TOTAL_IMAGES == 5000
    assert NUM_COMBINATIONS == 30
    assert CLASS_INDICES[:4] == (0, 9, 19, 29)
    assert CLASS_INDICES[-1] == 989
    assert len(set(CLASS_INDICES)) == NUM_CLASSES
    assert min(CLASS_INDICES) == 0 and max(CLASS_INDICES) < 1000


def z_tag(z_max: float) -> str:
    return f"{float(z_max):g}".replace(".", "p")


def run_name(guidance: str, pcs: str, z_max: float) -> str:
    if guidance not in ("cfg", "apg"):
        raise ValueError(f"invalid guidance: {guidance}")
    if pcs not in PCS_SPECS:
        raise ValueError(f"invalid pcs: {pcs}")
    if float(z_max) not in Z_MAX_VALUES:
        raise ValueError(f"invalid z_max: {z_max}")
    return f"{guidance}_cubic_pcs{pcs}_z{z_tag(z_max)}"


def combo_from_task(task_id: int):
    if not 0 <= task_id < NUM_COMBINATIONS:
        raise ValueError(f"task_id must be in [0, {NUM_COMBINATIONS - 1}]")
    pcs = PCS_SPECS[task_id // len(Z_MAX_VALUES)]
    z_max = Z_MAX_VALUES[task_id % len(Z_MAX_VALUES)]
    return pcs, z_max


def class_for_index(index: int) -> int:
    if not 0 <= index < TOTAL_IMAGES:
        raise ValueError(f"image index must be in [0, {TOTAL_IMAGES - 1}]")
    return CLASS_INDICES[index // PER_CLASS]


def relative_image_path(index: int) -> str:
    class_idx = class_for_index(index)
    return os.path.join(
        "images", f"class{class_idx:04d}", f"img{index:08d}.png"
    )


def image_path(run_dir: str, index: int) -> str:
    return os.path.join(run_dir, relative_image_path(index))


validate_protocol()

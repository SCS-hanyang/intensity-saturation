#!/usr/bin/env python3
"""Export selected ranks from ../manifest.csv as separate original / overlay images.

Ranks refer to the ``rank`` column of ``../manifest.csv`` (1 = highest recall,
100 = lowest among the selected). The requested ranks are numbered ``01``, ``02``,
... in the order given (``DEFAULT_RANKS`` or the command line). Each yields ``{index:02d}.png`` in
``../candidate/original/`` (trained-model sample) and in ``../candidate/overlay/``
(same sample with the full-linear predicted RIS mask in red). Every PNG gets a
``BORDER_PX`` black frame added outside the image area.
``../candidate/manifest.csv`` maps each index to its rank, class and seed.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image, ImageOps  # noqa: E402

import generate_top100_recall_pairs as top  # noqa: E402

common = top.common
CANDIDATE_DIR = top.OUTPUT_DIR / "candidate"
DEFAULT_RANKS = (
    1, 6, 12, 14, 16, 17, 30, 34, 41, 43, 52, 98,      # indices 01-12
    51, 55, 56, 60, 62, 70, 71, 72, 82, 84, 92, 93,    # indices 13-24
)
BORDER_PX = 4  # black frame added around each exported PNG (image is 468 px wide)


def save_single(path_stem: Path, original: np.ndarray, mask: np.ndarray | None) -> None:
    figure, axis = plt.subplots(figsize=(1.56, 1.56))
    if mask is None:
        axis.imshow(common.display_image(original), interpolation="nearest")
    else:
        common.overlay_mask(axis, original, mask)
    common.clean_axis(axis)
    figure.subplots_adjust(left=0, right=1, bottom=0, top=1)
    path = path_stem.with_suffix(".png")
    figure.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0)
    plt.close(figure)
    with Image.open(path) as image:
        ImageOps.expand(image.convert("RGB"), border=BORDER_PX, fill="black").save(path)


def main(ranks: tuple[int, ...]) -> None:
    manifest = pd.read_csv(top.OUTPUT_DIR / "manifest.csv")
    order = {rank: index for index, rank in enumerate(ranks, start=1)}
    rows = manifest[manifest["rank"].isin(ranks)].copy()
    rows.insert(0, "index", rows["rank"].map(order))
    rows = rows.sort_values("index").reset_index(drop=True)
    missing = set(ranks) - set(rows["rank"])
    if missing:
        raise ValueError(f"ranks not in manifest: {sorted(missing)}")
    (CANDIDATE_DIR / "original").mkdir(parents=True, exist_ok=True)
    (CANDIDATE_DIR / "overlay").mkdir(parents=True, exist_ok=True)
    for class_idx, group in rows.groupby("class_idx"):
        class_idx = int(class_idx)
        seeds = [int(seed) for seed in group["seed"]]
        print(f"class {class_idx:03d}: seeds {seeds}", flush=True)
        masks, _ = top.full_linear_masks(class_idx, seeds)
        finals = np.load(
            top.DATA_ROOT / f"class_{class_idx}" / "cfg_samples" / "cfg" / "w1" / "final.npy",
            mmap_mode="r",
        )
        for (_, row), mask in zip(group.iterrows(), masks):
            original = np.asarray(finals[int(row["seed"])], dtype=np.float32)
            stem = f"{int(row['index']):02d}"
            save_single(CANDIDATE_DIR / "original" / stem, original, None)
            save_single(CANDIDATE_DIR / "overlay" / stem, original, mask)
    rows.to_csv(CANDIDATE_DIR / "manifest.csv", index=False)
    print(f"[done] {CANDIDATE_DIR}", flush=True)


if __name__ == "__main__":
    selected = tuple(int(value) for value in sys.argv[1:]) or DEFAULT_RANKS
    main(selected)

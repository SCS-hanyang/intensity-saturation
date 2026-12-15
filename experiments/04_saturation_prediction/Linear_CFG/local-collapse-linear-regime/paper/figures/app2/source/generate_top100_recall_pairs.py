#!/usr/bin/env python3
"""Select the 100 highest-recall full-linear RIS predictions and render pairs.

Recall is |A ∩ B| / |A| where A is the RGB095 RIS mask of the trained-model
sample (``cfg_samples/cfg/w1/final.npy``) and B is the RGB095 mask of the
same-seed full-dimensional linear (analytic ODE, 32-step Heun) prediction.
Per-sample pixel counts come from the existing sweep in
``edm/ris_definition/eigenvector_extreme_attribution`` (57 classes) plus the
three classes computed later into ``overlap_counts/``. Only samples whose
actual mask covers at least 20% of the pixels are eligible, matching the
``actual_coverage_ge20`` cohort of that sweep.

Class diversity: samples are ranked within each class by recall, then picked
round by round (the best of every class first, then the second best, ...).
Within a round the higher recall wins. The four (class, seed) pairs shown in
Figure 4.1 are excluded beforehand. This yields the most classes possible
among the 100 selections.
"""

from __future__ import annotations

import csv
import gc
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

HERE = Path('/path/to/workspace/Linear_CFG/local-collapse-linear-regime/paper/figures/app2/source/generate_top100_recall_pairs.py').parent
sys.path.insert(0, str(HERE.parents[1] / "4.1" / "source"))
import generate_full_linear_ris_examples as common  # noqa: E402

DATA_ROOT = Path("/path/to/outputs/Covariance_ImageNetGenerated")
SWEEP_DIRS = (
    Path(
        "/path/to/workspace/Linear_CFG/edm/ris_definition/"
        "eigenvector_extreme_attribution/results/full_linear_mask_overlap/classes"
    ),
    HERE / "overlap_counts" / "classes",
)
OUTPUT_DIR = HERE.parent
PAIR_DIR = OUTPUT_DIR / "pairs"
TOP_K = 100
N_PIXELS = 64 * 64
COVERAGE_THRESHOLD = math.ceil(0.20 * N_PIXELS)  # 820 pixels
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# (class, seed) pairs already shown in Figure 4.1; excluded from this appendix.
EXCLUDE = {(429, 4073), (817, 7601), (258, 4073), (0, 1164)}


def load_counts() -> dict[int, dict[str, np.ndarray]]:
    per_class: dict[int, dict[str, np.ndarray]] = {}
    for sweep_dir in SWEEP_DIRS:
        for path in sorted(sweep_dir.glob("class_*.npz")):
            with np.load(path) as data:
                class_idx = int(data["class_idx"])
                if class_idx in per_class:
                    continue
                per_class[class_idx] = {
                    key: np.asarray(data[key], dtype=np.int64)
                    for key in ("actual_pixels", "predicted_pixels", "intersection_pixels", "sample_indices")
                }
    return per_class


def select_diverse(per_class: dict[int, dict[str, np.ndarray]]) -> list[dict]:
    ranked: dict[int, list[dict]] = {}
    for class_idx, counts in per_class.items():
        actual = counts["actual_pixels"]
        eligible = actual >= COVERAGE_THRESHOLD
        if not eligible.any():
            continue
        recall = counts["intersection_pixels"][eligible] / actual[eligible]
        rows = [
            {
                "class_idx": class_idx,
                "seed": int(seed),
                "recall": float(r),
                "actual_pixels": int(a),
                "predicted_pixels": int(p),
                "intersection_pixels": int(i),
            }
            for seed, r, a, p, i in zip(
                counts["sample_indices"][eligible],
                recall,
                actual[eligible],
                counts["predicted_pixels"][eligible],
                counts["intersection_pixels"][eligible],
            )
        ]
        rows = [row for row in rows if (row["class_idx"], row["seed"]) not in EXCLUDE]
        rows.sort(key=lambda row: (-row["recall"], -row["intersection_pixels"], row["seed"]))
        ranked[class_idx] = rows

    selected: list[dict] = []
    round_idx = 0
    while len(selected) < TOP_K:
        candidates = [
            {**rows[round_idx], "class_rank": round_idx + 1}
            for rows in ranked.values()
            if round_idx < len(rows)
        ]
        if not candidates:
            break
        candidates.sort(key=lambda row: (-row["recall"], -row["intersection_pixels"], row["class_idx"]))
        selected.extend(candidates[: TOP_K - len(selected)])
        round_idx += 1
    for rank, row in enumerate(selected, start=1):
        row["rank"] = rank
    return selected


@torch.inference_mode()
def full_linear_masks(class_idx: int, seeds: list[int]) -> tuple[np.ndarray, np.ndarray]:
    """Return (predicted RGB095 masks, full-linear images) for the given seeds."""
    class_dir = DATA_ROOT / f"class_{class_idx}"
    mean = torch.load(class_dir / "mean.pt", map_location="cpu", weights_only=True).reshape(-1)
    svd = torch.load(class_dir / "covariance.pt", map_location="cpu", mmap=True, weights_only=False)
    basis = svd[0].to(DEVICE, torch.float32)
    eigenvalues = svd[1].reshape(-1)
    mean = mean.to(DEVICE, torch.float32)
    gain = common.linear_heun_gain(eigenvalues).to(DEVICE, torch.float32)

    noise = torch.stack([common.initial_noise(seed) for seed in seeds]).to(DEVICE)
    centered = noise * common.SIGMA_MAX - mean.unsqueeze(0)
    coefficients = (centered @ basis) * gain.unsqueeze(0)
    images = (coefficients @ basis.T + mean.unsqueeze(0)).reshape(-1, *common.IMAGE_SHAPE).cpu().numpy()
    masks = np.stack([common.ris_mask(image) for image in images])
    del svd, basis, eigenvalues, mean, gain, noise, centered, coefficients
    gc.collect()
    torch.cuda.empty_cache()
    return masks, images


def save_pair(path_stem: Path, original: np.ndarray, predicted_mask: np.ndarray) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(3.18, 1.56))
    axes[0].imshow(common.display_image(original), interpolation="nearest")
    common.overlay_mask(axes[1], original, predicted_mask)
    for axis in axes:
        common.clean_axis(axis)
    figure.subplots_adjust(left=0, right=1, bottom=0, top=1, wspace=0.035)
    figure.savefig(path_stem.with_suffix(".png"), dpi=300, bbox_inches="tight", pad_inches=0)
    figure.savefig(path_stem.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0)
    plt.close(figure)


def save_contact_sheet(rendered: list[tuple[int, np.ndarray, np.ndarray]]) -> None:
    columns = 5  # pairs per row
    rows = math.ceil(len(rendered) / columns)
    figure, axes = plt.subplots(rows, 2 * columns, figsize=(2 * columns * 1.25, rows * 1.25))
    for axis in axes.flat:
        common.clean_axis(axis)
        axis.set_visible(False)
    for sample_idx, (_, original, predicted_mask) in enumerate(rendered):
        row = sample_idx // columns
        column = 2 * (sample_idx % columns)
        axes[row, column].set_visible(True)
        axes[row, column + 1].set_visible(True)
        axes[row, column].imshow(common.display_image(original), interpolation="nearest")
        common.overlay_mask(axes[row, column + 1], original, predicted_mask)
    figure.subplots_adjust(left=0, right=1, bottom=0, top=1, wspace=0.03, hspace=0.04)
    stem = OUTPUT_DIR / "top100_recall_contact_sheet"
    figure.savefig(stem.with_suffix(".png"), dpi=200, bbox_inches="tight", pad_inches=0)
    figure.savefig(stem.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0)
    plt.close(figure)


def main() -> None:
    per_class = load_counts()
    print(f"loaded counts for {len(per_class)} classes", flush=True)
    selected = select_diverse(per_class)
    print(
        f"selected {len(selected)} samples from {len({row['class_idx'] for row in selected})} classes; "
        f"recall range {selected[-1]['recall']:.4f}..{selected[0]['recall']:.4f}",
        flush=True,
    )

    PAIR_DIR.mkdir(parents=True, exist_ok=True)
    by_class: dict[int, list[dict]] = {}
    for row in selected:
        by_class.setdefault(row["class_idx"], []).append(row)

    rendered: dict[int, tuple[int, np.ndarray, np.ndarray]] = {}
    for class_idx, rows in sorted(by_class.items()):
        seeds = [row["seed"] for row in rows]
        print(f"class {class_idx:03d}: seeds {seeds}", flush=True)
        masks, _ = full_linear_masks(class_idx, seeds)
        finals = np.load(DATA_ROOT / f"class_{class_idx}" / "cfg_samples" / "cfg" / "w1" / "final.npy", mmap_mode="r")
        for row, predicted_mask in zip(rows, masks):
            original = np.asarray(finals[row["seed"]], dtype=np.float32)
            actual_mask = common.ris_mask(original)
            recomputed = {
                "actual": int(actual_mask.sum()),
                "predicted": int(predicted_mask.sum()),
                "intersection": int((actual_mask & predicted_mask).sum()),
            }
            row["recomputed_actual_pixels"] = recomputed["actual"]
            row["recomputed_predicted_pixels"] = recomputed["predicted"]
            row["recomputed_intersection_pixels"] = recomputed["intersection"]
            row["recomputed_recall"] = recomputed["intersection"] / max(recomputed["actual"], 1)
            row["ris_sign"] = "white" if np.all(original >= common.RIS_THRESHOLD, axis=0).sum() >= np.all(original <= -common.RIS_THRESHOLD, axis=0).sum() else "black"
            if recomputed["actual"] != row["actual_pixels"] or abs(recomputed["intersection"] - row["intersection_pixels"]) > 2:
                print(f"  WARNING mismatch vs sweep for seed {row['seed']}: {recomputed} vs {row}", flush=True)
            stem = PAIR_DIR / f"{row['rank']:03d}_class_{class_idx:03d}_seed_{row['seed']:04d}"
            save_pair(stem, original, predicted_mask)
            rendered[row["rank"]] = (row["rank"], original, predicted_mask)

    save_contact_sheet([rendered[rank] for rank in sorted(rendered)])

    fieldnames = [
        "rank", "class_idx", "seed", "class_rank", "recall", "actual_pixels", "predicted_pixels",
        "intersection_pixels", "ris_sign", "recomputed_recall", "recomputed_actual_pixels",
        "recomputed_predicted_pixels", "recomputed_intersection_pixels",
    ]
    with (OUTPUT_DIR / "manifest.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(selected)
    print(f"[done] {OUTPUT_DIR}", flush=True)


if __name__ == "__main__":
    main()

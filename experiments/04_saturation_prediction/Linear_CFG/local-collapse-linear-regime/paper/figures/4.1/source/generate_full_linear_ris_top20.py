#!/usr/bin/env python3
"""Save title-free full-linear RIS overlays for the top-20 recall samples."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt

import generate_full_linear_ris_examples as common


OUTPUT_DIR = common.FIGURE_DIR.parent / "source_images"

# Ranked by recall in the prior top-10 overlap sweep over 22,083 samples.
SAMPLES = (
    (1, 64, 5871, 0.9942726231386025, "black"),
    (2, 408, 7601, 0.9746251441753172, "white"),
    (3, 429, 4073, 0.9650205761316872, "black"),
    (4, 418, 5871, 0.9595216191352346, "black"),
    (5, 817, 7601, 0.9528415961305925, "white"),
    (6, 107, 1599, 0.9506680369989723, "black"),
    (7, 456, 4073, 0.9471982758620690, "black"),
    (8, 491, 4073, 0.9387308533916849, "black"),
    (9, 475, 5871, 0.9347389558232931, "black"),
    (10, 449, 4031, 0.9202380952380952, "black"),
    (11, 429, 5871, 0.9198355601233299, "black"),
    (12, 258, 4073, 0.9196832579185520, "black"),
    (13, 250, 4073, 0.9170258620689655, "black"),
    (14, 408, 1164, 0.9166666666666666, "white"),
    (15, 0, 1164, 0.9164785553047404, "white"),
    (16, 483, 5871, 0.9135654261704682, "black"),
    (17, 483, 8439, 0.9070090215128384, "white"),
    (18, 408, 110, 0.9065989847715736, "white"),
    (19, 408, 60, 0.9017773620205800, "white"),
    (20, 456, 2980, 0.9013429752066116, "black"),
)


def save_pair(path_stem: Path, original, predicted_mask) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(3.18, 1.56))
    axes[0].imshow(common.display_image(original), interpolation="nearest")
    common.overlay_mask(axes[1], original, predicted_mask)
    for axis in axes:
        common.clean_axis(axis)
    figure.subplots_adjust(left=0, right=1, bottom=0, top=1, wspace=0.035)
    figure.savefig(path_stem.with_suffix(".png"), dpi=300, bbox_inches="tight", pad_inches=0)
    figure.savefig((common.FIGURE_DIR.parent / "tmp" / path_stem.name).with_suffix(".pdf"), bbox_inches="tight", pad_inches=0)
    plt.close(figure)


def save_contact_sheet(rendered) -> None:
    figure, axes = plt.subplots(5, 8, figsize=(10.8, 6.78))
    for sample_idx, (_, original, predicted_mask) in enumerate(rendered):
        row = sample_idx // 4
        column = 2 * (sample_idx % 4)
        axes[row, column].imshow(common.display_image(original), interpolation="nearest")
        common.overlay_mask(axes[row, column + 1], original, predicted_mask)
    for axis in axes.flat:
        common.clean_axis(axis)
    figure.subplots_adjust(left=0, right=1, bottom=0, top=1, wspace=0.025, hspace=0.035)
    stem = OUTPUT_DIR / "all_20_samples"
    figure.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight", pad_inches=0)
    figure.savefig(stem.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0)
    plt.close(figure)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest_rows = []
    rendered = []
    for rank, class_idx, seed, selection_recall, ris_sign in SAMPLES:
        if rank not in (3, 5, 12, 15):
            continue
        print(f"[{rank:02d}/20] class={class_idx}, seed={seed}", flush=True)
        original = common.trained_model_sample(class_idx, seed)
        linear_output, coefficient_max_error = common.full_linear_sample(class_idx, seed)
        predicted_mask = common.ris_mask(linear_output)
        stem = OUTPUT_DIR / f"{rank:02d}_class_{class_idx:03d}_seed_{seed:04d}"
        save_pair(stem, original, predicted_mask)
        rendered.append((rank, original, predicted_mask))
        manifest_rows.append(
            {
                "rank": rank,
                "class_idx": class_idx,
                "seed": seed,
                "selection_recall_top10": selection_recall,
                "ris_sign": ris_sign,
                "full_linear_predicted_coverage": float(predicted_mask.mean()),
                "top50_coefficient_max_error": coefficient_max_error,
            }
        )

    with (OUTPUT_DIR / "manifest.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=manifest_rows[0].keys())
        writer.writeheader()
        writer.writerows(manifest_rows)


if __name__ == "__main__":
    main()

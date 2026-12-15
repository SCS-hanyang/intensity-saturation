#!/usr/bin/env python3
"""Select and visualize 20 paired failure examples with per-image quality scores."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image


HERE = Path('/path/to/workspace/Linear_CFG/edm2/method_performance/visualize_failure_samples.py').parent
ROOT = HERE.parent
IMAGE_ROOT = Path("/path/to/outputs/generated_50k")
ARTIFACT_ROOT = ROOT / "target_artifact_results"
QUALITY_ROOT = ROOT / "hps_clipiqa_results"
FORWARD_PAIRS = (
    ("cfg_only", "cfg_cubic_z2"),
    ("cfg_only", "cfg_cubic_z3"),
    ("apg_only", "apg_cubic_z2"),
    ("apg_only", "apg_cubic_z3"),
)
REVERSE_PAIRS = (
    ("cfg_cubic_z2", "cfg_only"),
    ("cfg_cubic_z3", "cfg_only"),
    ("apg_cubic_z2", "apg_only"),
    ("apg_cubic_z3", "apg_only"),
)
KEYS = ["index", "noise_seed", "class_idx"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--direction", choices=("forward", "reverse"), default="forward")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=20260813)
    parser.add_argument("--dpi", type=int, default=180)
    parser.add_argument("--per-pair", type=int, default=5)
    parser.add_argument("--candidate-criterion", choices=("quality_both", "quality_and_mono"), default="quality_and_mono")
    return parser.parse_args()


def load(method: str) -> pd.DataFrame:
    artifact = pd.read_csv(ARTIFACT_ROOT / f"{method}.csv")
    quality = pd.read_csv(
        QUALITY_ROOT / f"{method}.csv",
        usecols=KEYS + ["hpsv2_1", "clipiqa"],
    )
    frame = artifact.merge(quality, on=KEYS, validate="one_to_one")
    if len(frame) != 50_000:
        raise ValueError(f"{method}: expected 50,000 rows")
    return frame.sort_values(KEYS).reset_index(drop=True)


def paired(source_name: str, comparison_name: str, frames: dict[str, pd.DataFrame], candidate_criterion: str) -> pd.DataFrame:
    source = frames[source_name].copy()
    comparison = frames[comparison_name].copy()
    within_class_rank = source.groupby("class_idx")["target_prob"].rank(method="first", ascending=True)
    source["primary_failure"] = (within_class_rank <= 5) & (source["mono_fraction"] >= 0.3)
    joined = source.merge(comparison, on=KEYS, suffixes=("_source", "_comparison"), validate="one_to_one")
    for metric in ("hpsv2_1", "clipiqa", "mono_fraction", "target_prob", "target_top1"):
        joined[f"{metric}_delta"] = joined[f"{metric}_comparison"] - joined[f"{metric}_source"]
    quality_mask = (joined["hpsv2_1_delta"] > 0) & (joined["clipiqa_delta"] > 0)
    candidate_mask = joined["primary_failure"] & quality_mask
    if candidate_criterion == "quality_and_mono":
        candidate_mask &= joined["mono_fraction_delta"] < 0
    candidates = joined[candidate_mask].copy()
    # Ordering is used only for stratified sampling, not top-k selection.
    components = (
        candidates["hpsv2_1_delta"].rank(pct=True)
        + candidates["clipiqa_delta"].rank(pct=True)
    )
    divisor = 2
    if candidate_criterion == "quality_and_mono":
        components += (-candidates["mono_fraction_delta"]).rank(pct=True)
        divisor = 3
    candidates["joint_improvement_percentile"] = components / divisor
    candidates.attrs["failure_count"] = int(joined["primary_failure"].sum())
    return candidates


def select_examples(
    candidates: pd.DataFrame,
    rng: np.random.Generator,
    used_keys: set[tuple[int, int, int]],
    used_classes: set[int],
    n: int,
) -> pd.DataFrame:
    """Seeded-random stratified selection across five effect-size quintiles."""
    if n % 5:
        raise ValueError("--per-pair must be divisible by 5")
    available = candidates[
        ~candidates.apply(lambda row: tuple(int(row[key]) for key in KEYS) in used_keys, axis=1)
        & ~candidates["class_idx"].isin(used_classes)
    ].copy()
    available["effect_quintile"] = pd.qcut(
        available["joint_improvement_percentile"], 5, labels=False, duplicates="drop"
    )
    selected = []
    local_classes: set[int] = set()
    per_quintile = n // 5
    for quintile in range(5):
        pool = available[available["effect_quintile"] == quintile].copy()
        order = rng.permutation(len(pool))
        taken = 0
        for position in order:
            row = pool.iloc[int(position)]
            class_idx = int(row["class_idx"])
            if class_idx in local_classes:
                continue
            selected.append(row)
            local_classes.add(class_idx)
            taken += 1
            if taken == per_quintile:
                break
        if taken != per_quintile:
            raise RuntimeError(f"Only {taken} eligible unique classes in effect quintile {quintile}")
    result = pd.DataFrame(selected).sort_values(["effect_quintile", "joint_improvement_percentile"]).reset_index(drop=True)
    for _, row in result.iterrows():
        used_keys.add(tuple(int(row[key]) for key in KEYS))
        used_classes.add(int(row["class_idx"]))
    return result


def open_image(method: str, relative_path: str) -> Image.Image:
    with Image.open(IMAGE_ROOT / method / relative_path) as image:
        return image.convert("RGB").copy()


def panel_title(row: pd.Series, method: str, suffix: str, comparison: bool) -> str:
    clip = row[f"clipiqa_{suffix}"]
    hps = row[f"hpsv2_1_{suffix}"]
    mono = row[f"mono_fraction_{suffix}"]
    target = row[f"target_prob_{suffix}"]
    top1 = int(row[f"target_top1_{suffix}"])
    if comparison:
        return (
            f"{method}\n"
            f"CLIP-IQA {clip:.3f} ({row['clipiqa_delta']:+.3f}) | "
            f"HPS {hps:.3f} ({row['hpsv2_1_delta']:+.3f})\n"
            f"mono {mono:.3f} ({row['mono_fraction_delta']:+.3f}) | "
            f"p(target) {target:.3f} ({row['target_prob_delta']:+.3f}) | top-1 {top1}"
        )
    return (
        f"{method}\n"
        f"CLIP-IQA {clip:.3f} | HPS {hps:.3f}\n"
        f"mono {mono:.3f} | p(target) {target:.3f} | top-1 {top1}"
    )


def draw_pair(
    row: pd.Series,
    source_name: str,
    comparison_name: str,
    output: Path,
    dpi: int,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 5.3), constrained_layout=True)
    axes[0].imshow(open_image(source_name, row["image_source"]))
    axes[1].imshow(open_image(comparison_name, row["image_comparison"]))
    axes[0].set_title(panel_title(row, source_name, "source", False), fontsize=9)
    axes[1].set_title(panel_title(row, comparison_name, "comparison", True), fontsize=9)
    for ax in axes:
        ax.axis("off")
    class_name = row["class_name_source"]
    fig.suptitle(
        f"{class_name} (class {int(row['class_idx'])}, seed {int(row['noise_seed'])}) | "
        f"effect quintile {int(row['effect_quintile']) + 1}/5",
        fontsize=12,
        fontweight="bold",
    )
    fig.text(.5, .01, "HPS v2.1 prompt: a photo of a {class_name}", ha="center", fontsize=8, color="#475569")
    fig.savefig(output, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def draw_contact_sheet(
    selected: pd.DataFrame,
    source_name: str,
    comparison_name: str,
    output: Path,
    dpi: int,
) -> None:
    fig, axes = plt.subplots(5, 2, figsize=(11, 25), constrained_layout=True)
    for row_idx, (_, row) in enumerate(selected.iterrows()):
        axes[row_idx, 0].imshow(open_image(source_name, row["image_source"]))
        axes[row_idx, 1].imshow(open_image(comparison_name, row["image_comparison"]))
        axes[row_idx, 0].set_title(
            f"#{row_idx + 1} {row['class_name_source']} | class {int(row['class_idx'])} | "
            f"seed {int(row['noise_seed'])}\n" + panel_title(row, source_name, "source", False),
            fontsize=9,
        )
        axes[row_idx, 1].set_title(panel_title(row, comparison_name, "comparison", True), fontsize=9)
        axes[row_idx, 0].axis("off")
        axes[row_idx, 1].axis("off")
    fig.suptitle(
        f"Source-defined low-confidence + monochrome failures: {source_name} → {comparison_name}\n"
        "Seeded-random paired samples stratified across quality-improvement quintiles",
        fontsize=15,
        fontweight="bold",
    )
    fig.savefig(output, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    config = parse_args()
    default_name = "failure_sample_examples" if config.direction == "forward" else "reverse_failure_sample_examples"
    output = (config.output_dir or HERE / default_name).resolve()
    individuals = output / "individual_pairs"
    output.mkdir(parents=True, exist_ok=True)
    individuals.mkdir(exist_ok=True)
    pairs = FORWARD_PAIRS if config.direction == "forward" else REVERSE_PAIRS
    frames = {method: load(method) for pair in pairs for method in pair}
    rng = np.random.default_rng(config.seed)
    used_keys: set[tuple[int, int, int]] = set()
    used_classes: set[int] = set()
    selection_rows = []
    candidate_rows = []

    for group_idx, (source_name, comparison_name) in enumerate(pairs, start=1):
        candidates = paired(source_name, comparison_name, frames, config.candidate_criterion)
        failure_count = int(candidates.attrs["failure_count"])
        candidate_rows.append({
            "direction": config.direction,
            "source_method": source_name,
            "comparison_method": comparison_name,
            "total_images": 50000,
            "primary_failure_count": failure_count,
            "candidate_count": len(candidates),
            "candidate_rate_within_failure": len(candidates) / failure_count,
            "candidate_rate_within_50000": len(candidates) / 50000,
            "criteria": ("CLIP-IQA up AND HPS v2.1 up" if config.candidate_criterion == "quality_both" else "CLIP-IQA up AND HPS v2.1 up AND mono fraction down"),
        })
        selected = select_examples(candidates, rng, used_keys, used_classes, config.per_pair)
        selected.insert(0, "comparison_method", comparison_name)
        selected.insert(0, "source_method", source_name)
        selected.insert(0, "group", group_idx)
        selected.insert(1, "example_in_group", np.arange(1, config.per_pair + 1))
        selection_rows.append(selected)
        for page_idx, start in enumerate(range(0, len(selected), 5), start=1):
            draw_contact_sheet(
                selected.iloc[start:start + 5],
                source_name,
                comparison_name,
                output / f"group_{group_idx}_{source_name}_to_{comparison_name}_page_{page_idx}.png",
                config.dpi,
            )
        for row_idx, (_, row) in enumerate(selected.iterrows(), start=1):
            draw_pair(
                row,
                source_name,
                comparison_name,
                individuals / f"{group_idx:02d}_{row_idx:03d}_{source_name}_to_{comparison_name}_seed{int(row['noise_seed'])}.png",
                config.dpi,
            )

    all_selected = pd.concat(selection_rows, ignore_index=True)
    export_columns = [
        "group", "example_in_group", "source_method", "comparison_method", *KEYS,
        "class_name_source", "image_source", "image_comparison", "effect_quintile",
        "joint_improvement_percentile",
        "clipiqa_source", "clipiqa_comparison", "clipiqa_delta",
        "hpsv2_1_source", "hpsv2_1_comparison", "hpsv2_1_delta",
        "mono_fraction_source", "mono_fraction_comparison", "mono_fraction_delta",
        "target_prob_source", "target_prob_comparison", "target_prob_delta",
        "target_top1_source", "target_top1_comparison", "target_top1_delta",
    ]
    total_selected = len(all_selected)
    all_selected[export_columns].to_csv(
        output / f"selected_{total_selected}_samples.csv", index=False, float_format="%.8f"
    )
    pd.DataFrame(candidate_rows).to_csv(
        output / "candidate_counts.csv", index=False, float_format="%.8f"
    )
    print(f"Saved {total_selected} paired examples to {output}")


if __name__ == "__main__":
    main()

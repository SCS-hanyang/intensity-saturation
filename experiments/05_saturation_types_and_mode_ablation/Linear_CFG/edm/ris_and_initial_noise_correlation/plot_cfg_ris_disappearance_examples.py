#!/usr/bin/env python3
"""Plot per-class examples whose severe RIS disappears from w=1 to w=2."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


SCRIPT_DIR = Path('/path/to/workspace/Linear_CFG/edm/ris_and_initial_noise_correlation/plot_cfg_ris_disappearance_examples.py').parent
DEFAULT_RESULTS_ROOT = SCRIPT_DIR / "results"
DEFAULT_CFG_ROOT = DEFAULT_RESULTS_ROOT / "cfg_ris" / "cfg_ris_mask_prediction"
DEFAULT_DATA_ROOT = Path("/path/to/outputs/Covariance_ImageNetGenerated")
DEFAULT_OUTPUT_STEM = (
    DEFAULT_RESULTS_ROOT
    / "figures"
    / "cfg_w2_ris_disappearance_u1_tail_47classes_2examples"
)
DEFAULT_TABLE = (
    DEFAULT_RESULTS_ROOT
    / "tables"
    / "cfg_w2_ris_disappearance_u1_tail_examples.csv"
)
N_PIXELS = 64 * 64
IMAGE_SHAPE = (3, 64, 64)
DENSE_PANEL_WEIGHTS = (1.0, 2.0, 2.5, 3.0, 5.0, 8.0)


@dataclass(frozen=True)
class SelectedExample:
    class_idx: int
    candidate_count: int
    selection_rank: int
    sample_index: int
    seed: int
    z1: float
    coverage_w1: float
    coverage_w2: float

    @property
    def coverage_drop(self) -> float:
        return self.coverage_w1 - self.coverage_w2


def locate(values: np.ndarray, target: float, label: str, path: Path) -> int:
    matches = np.flatnonzero(np.isclose(values, target, rtol=0.0, atol=1e-12))
    if len(matches) != 1:
        raise ValueError(f"{path} has {len(matches)} matches for {label}={target:g}")
    return int(matches[0])


def select_examples(
    cfg_root: Path,
    projection_root: Path,
    alpha: float,
    severe_coverage: float,
    z_threshold: float,
    examples_per_class: int,
    expected_classes: int,
) -> list[SelectedExample]:
    """Select the largest paired coverage drops satisfying all constraints."""
    output: list[SelectedExample] = []
    class_count = 0
    for cfg_path in sorted((cfg_root / "raw").glob("class_*.npz")):
        with np.load(cfg_path) as cfg:
            weights = cfg["weights"].astype(np.float64)
            if not all(
                np.any(np.isclose(weights, weight, rtol=0.0, atol=1e-12))
                for weight in DENSE_PANEL_WEIGHTS
            ):
                continue
            class_idx = int(cfg["class_idx"])
            w1_index = locate(weights, 1.0, "CFG weight", cfg_path)
            w2_index = locate(weights, 2.0, "CFG weight", cfg_path)
            alpha_index = locate(
                cfg["ris_thresholds"].astype(np.float64),
                alpha,
                "RIS threshold",
                cfg_path,
            )
            seeds = cfg["seeds"].astype(np.int64)
            coverage_w1 = (
                cfg["actual_count"][w1_index, alpha_index].astype(np.float64)
                / N_PIXELS
            )
            coverage_w2 = (
                cfg["actual_count"][w2_index, alpha_index].astype(np.float64)
                / N_PIXELS
            )

        projection_path = projection_root / "raw" / f"class_{class_idx:03d}.npz"
        if not projection_path.is_file():
            raise FileNotFoundError(projection_path)
        with np.load(projection_path) as projection:
            if int(projection["class_idx"]) != class_idx:
                raise ValueError(f"class mismatch in {projection_path}")
            if not np.array_equal(seeds, projection["seed_values"].astype(np.int64)):
                raise ValueError(
                    f"seed order mismatch between {cfg_path} and {projection_path}"
                )
            ranks = projection["top_ranks"].astype(np.float64)
            rank_index = locate(ranks, 1.0, "projection rank", projection_path)
            z1 = projection["z_top"][:, rank_index].astype(np.float64)

        candidates = np.flatnonzero(
            (coverage_w1 >= severe_coverage)
            & (coverage_w2 < severe_coverage)
            & (np.abs(z1) > z_threshold)
        )
        if len(candidates) < examples_per_class:
            raise ValueError(
                f"class {class_idx:03d} has only {len(candidates)} candidates; "
                f"need {examples_per_class}"
            )
        drops = coverage_w1[candidates] - coverage_w2[candidates]
        order = np.lexsort(
            (
                seeds[candidates],
                -np.abs(z1[candidates]),
                -drops,
            )
        )
        selected = candidates[order[:examples_per_class]]
        for selection_rank, sample_index in enumerate(selected, start=1):
            output.append(
                SelectedExample(
                    class_idx=class_idx,
                    candidate_count=len(candidates),
                    selection_rank=selection_rank,
                    sample_index=int(sample_index),
                    seed=int(seeds[sample_index]),
                    z1=float(z1[sample_index]),
                    coverage_w1=float(coverage_w1[sample_index]),
                    coverage_w2=float(coverage_w2[sample_index]),
                )
            )
        class_count += 1

    if class_count != expected_classes:
        raise ValueError(
            f"expected {expected_classes} dense-panel classes and found {class_count}"
        )
    if len(output) != expected_classes * examples_per_class:
        raise AssertionError("unexpected number of selected examples")
    candidate_counts = [
        row.candidate_count for row in output if row.selection_rank == 1
    ]
    print(
        f"[select] classes={class_count} examples={len(output)} "
        f"candidate_range={min(candidate_counts)}--{max(candidate_counts)}",
        flush=True,
    )
    return output


def save_table(path: Path, examples: Sequence[SelectedExample]) -> None:
    rows = [
        {
            "class_idx": row.class_idx,
            "candidate_count": row.candidate_count,
            "selection_rank": row.selection_rank,
            "sample_index": row.sample_index,
            "seed": row.seed,
            "z1": row.z1,
            "abs_z1": abs(row.z1),
            "coverage_w1": row.coverage_w1,
            "coverage_w2": row.coverage_w2,
            "coverage_drop": row.coverage_drop,
        }
        for row in examples
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)
    print(f"[table] {path}", flush=True)


def ris_mask(image: np.ndarray, alpha: float) -> np.ndarray:
    if image.shape != IMAGE_SHAPE:
        raise ValueError(f"unexpected image shape {image.shape}")
    return np.all(np.abs(image) > alpha, axis=0)


def display_image(image: np.ndarray) -> np.ndarray:
    """Convert a CHW sample in [-1, 1] to display-ready HWC RGB."""
    return np.clip((image.transpose(1, 2, 0) + 1.0) / 2.0, 0.0, 1.0)


def overlay_ris(
    image: np.ndarray,
    mask: np.ndarray,
    overlay_alpha: float,
) -> np.ndarray:
    display = display_image(image)
    output = display.copy()
    red = np.asarray([1.0, 0.0, 0.0], dtype=np.float32)
    output[mask] = (1.0 - overlay_alpha) * output[mask] + overlay_alpha * red
    return output


def load_pair(
    data_root: Path,
    example: SelectedExample,
    alpha: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    class_root = data_root / f"class_{example.class_idx}" / "cfg_samples" / "cfg"
    arrays = []
    masks = []
    for weight, expected_coverage in (
        (1.0, example.coverage_w1),
        (2.0, example.coverage_w2),
    ):
        path = class_root / f"w{weight:g}" / "final.npy"
        if not path.is_file():
            raise FileNotFoundError(path)
        stored = np.load(path, mmap_mode="r")
        if stored.ndim != 4 or tuple(stored.shape[1:]) != IMAGE_SHAPE:
            raise ValueError(f"unexpected sample array shape in {path}: {stored.shape}")
        image = np.asarray(stored[example.sample_index], dtype=np.float32)
        mask = ris_mask(image, alpha)
        measured_coverage = float(mask.mean())
        if not np.isclose(measured_coverage, expected_coverage, atol=0.5 / N_PIXELS):
            raise ValueError(
                f"stored coverage mismatch for class {example.class_idx}, "
                f"seed {example.seed}, w={weight:g}"
            )
        arrays.append(image)
        masks.append(mask)
    return arrays[0], masks[0], arrays[1], masks[1]


def plot_examples(
    output_stem: Path,
    data_root: Path,
    examples: Sequence[SelectedExample],
    alpha: float,
    severe_coverage: float,
    z_threshold: float,
    examples_per_class: int,
    overlay_alpha: float,
) -> None:
    by_class: dict[int, list[SelectedExample]] = {}
    for example in examples:
        by_class.setdefault(example.class_idx, []).append(example)
    class_ids = sorted(by_class)
    views_per_weight = 2  # untouched original followed by the RIS overlay
    weights_per_example = 2
    n_columns = views_per_weight * weights_per_example * examples_per_class
    figure, axes = plt.subplots(
        len(class_ids),
        n_columns,
        figsize=(1.5 * n_columns + 1.0, 1.53 * len(class_ids) + 2.0),
        squeeze=False,
    )

    for row_index, class_idx in enumerate(class_ids):
        class_examples = sorted(
            by_class[class_idx], key=lambda item: item.selection_rank
        )
        if len(class_examples) != examples_per_class:
            raise AssertionError(f"class {class_idx} has the wrong example count")
        for example_index, example in enumerate(class_examples):
            image_w1, mask_w1, image_w2, mask_w2 = load_pair(
                data_root, example, alpha
            )
            for weight_index, (weight, image, mask, coverage) in enumerate(
                (
                    (1.0, image_w1, mask_w1, example.coverage_w1),
                    (2.0, image_w2, mask_w2, example.coverage_w2),
                )
            ):
                border_color = "#d62728" if weight == 1.0 else "#1f77b4"
                base_column = 4 * example_index + 2 * weight_index
                for view_index, (view_name, shown_image) in enumerate(
                    (
                        ("Original", display_image(image)),
                        ("RIS overlay", overlay_ris(image, mask, overlay_alpha)),
                    )
                ):
                    column = base_column + view_index
                    axis = axes[row_index, column]
                    axis.imshow(shown_image, interpolation="nearest")
                    axis.set_xticks([])
                    axis.set_yticks([])
                    for spine in axis.spines.values():
                        spine.set_color(border_color)
                        spine.set_linewidth(0.8)
                    if row_index == 0:
                        axis.set_title(
                            f"Example {example_index + 1}\n"
                            f"$w={weight:g}$ {view_name}",
                            fontsize=7.2,
                            color=border_color,
                            pad=4.0,
                        )

                    if view_index == 0 and weight == 1.0:
                        caption = f"seed {example.seed}, $z_1={example.z1:+.2f}$"
                    elif view_index == 0:
                        caption = "same seed"
                    elif weight == 1.0:
                        caption = f"c₁={coverage:.1%}"
                    else:
                        caption = (
                            f"c₂={coverage:.1%}, "
                            f"Δc={-100.0 * example.coverage_drop:.1f} pp"
                        )
                    axis.set_xlabel(caption, fontsize=5.2, labelpad=1.0)
        axes[row_index, 0].set_ylabel(
            f"class {class_idx:03d}", fontsize=6.4, rotation=90, labelpad=4.0
        )

    figure.suptitle(
        "Per-class disappearance of severe RIS under CFG ($w=1\\rightarrow2$)\n"
        rf"47 classes, 2 largest coverage drops/class; "
        rf"$c_1\geq{100.0 * severe_coverage:.0f}\%$, "
        rf"$c_2<{100.0 * severe_coverage:.0f}\%$, $|z_1|>{z_threshold:g}$; "
        rf"each output shown as original + red RIS overlay ($\alpha={alpha:g}$)",
        y=0.998,
        fontsize=12,
    )
    figure.subplots_adjust(
        left=0.065,
        right=0.995,
        bottom=0.005,
        top=0.965,
        hspace=0.42,
        wspace=0.08,
    )
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_stem.with_suffix(".png"), dpi=170, bbox_inches="tight")
    figure.savefig(output_stem.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(figure)
    print(f"[figure] {output_stem.with_suffix('.png')}", flush=True)
    print(f"[figure] {output_stem.with_suffix('.pdf')}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description=__doc__,
    )
    parser.add_argument("--cfg-root", type=Path, default=DEFAULT_CFG_ROOT)
    parser.add_argument("--projection-root", type=Path, default=DEFAULT_RESULTS_ROOT)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output-stem", type=Path, default=DEFAULT_OUTPUT_STEM)
    parser.add_argument("--table", type=Path, default=DEFAULT_TABLE)
    parser.add_argument("--alpha", type=float, default=0.95)
    parser.add_argument("--severe-coverage", type=float, default=0.20)
    parser.add_argument("--z-threshold", type=float, default=2.0)
    parser.add_argument("--examples-per-class", type=int, default=2)
    parser.add_argument("--expected-classes", type=int, default=47)
    parser.add_argument("--overlay-alpha", type=float, default=0.38)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not 0.0 <= args.alpha <= 1.0:
        raise ValueError("alpha must lie in [0, 1]")
    if not 0.0 < args.severe_coverage < 1.0:
        raise ValueError("severe coverage must lie in (0, 1)")
    if args.z_threshold < 0.0:
        raise ValueError("z threshold must be nonnegative")
    if args.examples_per_class < 1 or args.expected_classes < 1:
        raise ValueError("example and class counts must be positive")
    if not 0.0 <= args.overlay_alpha <= 1.0:
        raise ValueError("overlay alpha must lie in [0, 1]")

    examples = select_examples(
        args.cfg_root.resolve(),
        args.projection_root.resolve(),
        args.alpha,
        args.severe_coverage,
        args.z_threshold,
        args.examples_per_class,
        args.expected_classes,
    )
    save_table(args.table.resolve(), examples)
    plot_examples(
        args.output_stem.resolve(),
        args.data_root.resolve(),
        examples,
        args.alpha,
        args.severe_coverage,
        args.z_threshold,
        args.examples_per_class,
        args.overlay_alpha,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

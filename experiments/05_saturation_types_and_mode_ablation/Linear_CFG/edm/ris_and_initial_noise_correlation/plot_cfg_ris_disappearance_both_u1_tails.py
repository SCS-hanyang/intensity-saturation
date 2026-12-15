#!/usr/bin/env python3
"""Plot w=1 to w=2 RIS disappearances for classes decreasing in both u1 tails."""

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

from plot_cfg_ris_disappearance_examples import (  # noqa: E402
    DENSE_PANEL_WEIGHTS,
    IMAGE_SHAPE,
    N_PIXELS,
    display_image,
    locate,
    overlay_ris,
    ris_mask,
)


SCRIPT_DIR = Path('/path/to/workspace/Linear_CFG/edm/ris_and_initial_noise_correlation/plot_cfg_ris_disappearance_both_u1_tails.py').parent
DEFAULT_RESULTS_ROOT = SCRIPT_DIR / "results"
DEFAULT_CFG_ROOT = DEFAULT_RESULTS_ROOT / "cfg_ris" / "cfg_ris_mask_prediction"
DEFAULT_DATA_ROOT = Path("/path/to/outputs/Covariance_ImageNetGenerated")
DEFAULT_OUTPUT_STEM = (
    DEFAULT_RESULTS_ROOT
    / "figures"
    / "cfg_w2_ris_disappearance_both_u1_tails_12classes_2per_tail"
)
DEFAULT_TABLE = (
    DEFAULT_RESULTS_ROOT
    / "tables"
    / "cfg_w2_ris_disappearance_both_u1_tails_examples.csv"
)
TAIL_ORDER = ("negative", "positive")


@dataclass(frozen=True)
class TailExample:
    class_idx: int
    tail: str
    tail_candidate_count: int
    tail_mean_w1: float
    tail_mean_w2: float
    selection_rank: int
    sample_index: int
    seed: int
    z1: float
    coverage_w1: float
    coverage_w2: float

    @property
    def coverage_drop(self) -> float:
        return self.coverage_w1 - self.coverage_w2


def select_examples(
    cfg_root: Path,
    projection_root: Path,
    alpha: float,
    severe_coverage: float,
    z_threshold: float,
    examples_per_tail: int,
    expected_classes: int,
    expected_qualifying_classes: int,
) -> list[TailExample]:
    """Select examples only when class-level mean coverage drops in both tails."""
    output: list[TailExample] = []
    dense_class_count = 0
    qualifying_class_count = 0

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
            rank_index = locate(
                projection["top_ranks"].astype(np.float64),
                1.0,
                "projection rank",
                projection_path,
            )
            z1 = projection["z_top"][:, rank_index].astype(np.float64)

        dense_class_count += 1
        tail_masks = {
            "negative": z1 < -z_threshold,
            "positive": z1 > z_threshold,
        }
        tail_means = {
            tail: (
                float(coverage_w1[mask].mean()),
                float(coverage_w2[mask].mean()),
            )
            for tail, mask in tail_masks.items()
        }
        if not all(mean_w2 < mean_w1 for mean_w1, mean_w2 in tail_means.values()):
            continue

        qualifying_class_count += 1
        for tail in TAIL_ORDER:
            tail_mask = tail_masks[tail]
            mean_w1, mean_w2 = tail_means[tail]
            candidates = np.flatnonzero(
                tail_mask
                & (coverage_w1 >= severe_coverage)
                & (coverage_w2 < severe_coverage)
            )
            if len(candidates) < examples_per_tail:
                raise ValueError(
                    f"class {class_idx:03d}, {tail} tail has only "
                    f"{len(candidates)} transition candidates; need "
                    f"{examples_per_tail}"
                )
            drops = coverage_w1[candidates] - coverage_w2[candidates]
            order = np.lexsort(
                (
                    seeds[candidates],
                    -np.abs(z1[candidates]),
                    -drops,
                )
            )
            selected = candidates[order[:examples_per_tail]]
            for selection_rank, sample_index in enumerate(selected, start=1):
                output.append(
                    TailExample(
                        class_idx=class_idx,
                        tail=tail,
                        tail_candidate_count=len(candidates),
                        tail_mean_w1=mean_w1,
                        tail_mean_w2=mean_w2,
                        selection_rank=selection_rank,
                        sample_index=int(sample_index),
                        seed=int(seeds[sample_index]),
                        z1=float(z1[sample_index]),
                        coverage_w1=float(coverage_w1[sample_index]),
                        coverage_w2=float(coverage_w2[sample_index]),
                    )
                )

    if dense_class_count != expected_classes:
        raise ValueError(
            f"expected {expected_classes} dense-panel classes and found "
            f"{dense_class_count}"
        )
    if qualifying_class_count != expected_qualifying_classes:
        raise ValueError(
            f"expected {expected_qualifying_classes} classes decreasing in both "
            f"tails and found {qualifying_class_count}"
        )
    expected_rows = qualifying_class_count * len(TAIL_ORDER) * examples_per_tail
    if len(output) != expected_rows:
        raise AssertionError("unexpected number of selected examples")

    candidate_counts = [
        row.tail_candidate_count for row in output if row.selection_rank == 1
    ]
    print(
        f"[select] dense_classes={dense_class_count} "
        f"both-tail-decrease_classes={qualifying_class_count} "
        f"examples={len(output)} "
        f"per-tail-candidate-range={min(candidate_counts)}--{max(candidate_counts)}",
        flush=True,
    )
    return output


def save_table(path: Path, examples: Sequence[TailExample]) -> None:
    rows = [
        {
            "class_idx": row.class_idx,
            "tail": row.tail,
            "tail_condition": "z1 < -2" if row.tail == "negative" else "z1 > 2",
            "tail_candidate_count": row.tail_candidate_count,
            "tail_mean_coverage_w1": row.tail_mean_w1,
            "tail_mean_coverage_w2": row.tail_mean_w2,
            "tail_mean_coverage_change": row.tail_mean_w2 - row.tail_mean_w1,
            "selection_rank": row.selection_rank,
            "sample_index": row.sample_index,
            "seed": row.seed,
            "z1": row.z1,
            "coverage_w1": row.coverage_w1,
            "coverage_w2": row.coverage_w2,
            "coverage_drop": row.coverage_drop,
        }
        for row in examples
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)
    print(f"[table] {path}", flush=True)


def load_pair(
    data_root: Path,
    example: TailExample,
    alpha: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    class_root = data_root / f"class_{example.class_idx}" / "cfg_samples" / "cfg"
    arrays: list[np.ndarray] = []
    masks: list[np.ndarray] = []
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
        if not np.isclose(mask.mean(), expected_coverage, atol=0.5 / N_PIXELS):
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
    examples: Sequence[TailExample],
    alpha: float,
    severe_coverage: float,
    z_threshold: float,
    examples_per_tail: int,
    overlay_alpha: float,
) -> None:
    grouped: dict[tuple[int, str], list[TailExample]] = {}
    for example in examples:
        grouped.setdefault((example.class_idx, example.tail), []).append(example)
    class_ids = sorted({example.class_idx for example in examples})
    n_columns = 4 * examples_per_tail
    n_rows = len(class_ids) * len(TAIL_ORDER)
    figure, axes = plt.subplots(
        n_rows,
        n_columns,
        figsize=(1.5 * n_columns + 1.35, 1.54 * n_rows + 2.0),
        squeeze=False,
    )

    for class_offset, class_idx in enumerate(class_ids):
        for tail_offset, tail in enumerate(TAIL_ORDER):
            row_index = len(TAIL_ORDER) * class_offset + tail_offset
            tail_examples = sorted(
                grouped[(class_idx, tail)], key=lambda item: item.selection_rank
            )
            if len(tail_examples) != examples_per_tail:
                raise AssertionError(
                    f"class {class_idx}, {tail} has wrong example count"
                )
            for example_index, example in enumerate(tail_examples):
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
                    views = (
                        ("Original", display_image(image)),
                        ("RIS overlay", overlay_ris(image, mask, overlay_alpha)),
                    )
                    for view_index, (view_name, shown_image) in enumerate(views):
                        axis = axes[row_index, base_column + view_index]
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

            first = tail_examples[0]
            tail_label = (
                rf"$z_1<-{z_threshold:g}$"
                if tail == "negative"
                else rf"$z_1>{z_threshold:g}$"
            )
            axes[row_index, 0].set_ylabel(
                f"class {class_idx:03d}\n{tail_label}\n"
                f"mean {first.tail_mean_w1:.1%}→{first.tail_mean_w2:.1%}",
                fontsize=6.2,
                rotation=90,
                labelpad=4.0,
            )

    figure.suptitle(
        "RIS disappearances in classes whose mean coverage decreases in both "
        "$u_1$ tails ($w=1\\rightarrow2$)\n"
        rf"{len(class_ids)} classes; 2 largest sample-level drops per tail; "
        rf"$c_1\geq{100.0 * severe_coverage:.0f}\%$, "
        rf"$c_2<{100.0 * severe_coverage:.0f}\%$; "
        rf"original + red RIS overlay ($\alpha={alpha:g}$)",
        y=0.998,
        fontsize=11.5,
    )
    figure.subplots_adjust(
        left=0.078,
        right=0.995,
        bottom=0.008,
        top=0.945,
        hspace=0.44,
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
    parser.add_argument("--examples-per-tail", type=int, default=2)
    parser.add_argument("--expected-classes", type=int, default=47)
    parser.add_argument("--expected-qualifying-classes", type=int, default=12)
    parser.add_argument("--overlay-alpha", type=float, default=0.38)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not 0.0 <= args.alpha <= 1.0:
        raise ValueError("alpha must lie in [0, 1]")
    if not 0.0 < args.severe_coverage < 1.0:
        raise ValueError("severe coverage must lie in (0, 1)")
    if args.z_threshold <= 0.0:
        raise ValueError("z threshold must be positive")
    if args.examples_per_tail < 1 or args.expected_classes < 1:
        raise ValueError("example and class counts must be positive")
    if args.expected_qualifying_classes < 1:
        raise ValueError("expected qualifying class count must be positive")
    if not 0.0 <= args.overlay_alpha <= 1.0:
        raise ValueError("overlay alpha must lie in [0, 1]")

    examples = select_examples(
        args.cfg_root.resolve(),
        args.projection_root.resolve(),
        args.alpha,
        args.severe_coverage,
        args.z_threshold,
        args.examples_per_tail,
        args.expected_classes,
        args.expected_qualifying_classes,
    )
    save_table(args.table.resolve(), examples)
    plot_examples(
        args.output_stem.resolve(),
        args.data_root.resolve(),
        examples,
        args.alpha,
        args.severe_coverage,
        args.z_threshold,
        args.examples_per_tail,
        args.overlay_alpha,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

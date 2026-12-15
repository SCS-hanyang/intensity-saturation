#!/usr/bin/env python3
"""Measure and visualize paired RIS changes after centered mode ablation."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


IMAGE_SHAPE = (3, 64, 64)
RANKS = (1, 2, 3, 4, 5)
DEFAULT_DATA_ROOT = Path("/path/to/outputs/Covariance_ImageNetGenerated")
DEFAULT_RESULTS_ROOT = Path(
    "/path/to/workspace/Linear_CFG/edm/centered_eigenmode_ablation/results"
)
DEFAULT_OUTPUT_SUBDIR = "centered_eigenmode_ablation/w1"
COLOR_BASELINE = "#4c4c4c"
COLOR_ABLATED = "#d62728"
COLOR_DECREASE = "#1f77b4"
COLOR_INCREASE = "#d62728"


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.partial")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def discover_complete(
    data_root: Path, generated_root: Path, output_subdir: str
) -> list[int]:
    classes: list[int] = []
    for generated_class_dir in generated_root.glob("class_*"):
        try:
            class_idx = int(generated_class_dir.name.removeprefix("class_"))
        except ValueError:
            continue
        source_class_dir = data_root / f"class_{class_idx}"
        root = generated_class_dir / output_subdir
        paths = [
            source_class_dir / "cfg_samples/cfg/w1/final.npy",
            root / "config.json",
        ]
        paths.extend(root / f"u{rank}_removed/final.npy" for rank in RANKS)
        if all(path.is_file() for path in paths):
            classes.append(class_idx)
    return sorted(classes)


def ris_coverage(images: np.ndarray, alpha: float) -> np.ndarray:
    return np.all(np.abs(images.astype(np.float32)) > alpha, axis=1).mean(axis=(1, 2))


def class_metrics(
    data_root: Path,
    generated_root: Path,
    output_subdir: str,
    class_idx: int,
    alpha: float,
    severe_threshold: float,
    batch_size: int,
) -> tuple[list[dict[str, Any]], np.ndarray, np.ndarray]:
    class_dir = data_root / f"class_{class_idx}"
    experiment_root = generated_root / f"class_{class_idx}" / output_subdir
    baseline = np.load(class_dir / "cfg_samples/cfg/w1/final.npy", mmap_mode="r")
    ablated_arrays = [
        np.load(experiment_root / f"u{rank}_removed/final.npy", mmap_mode="r")
        for rank in RANKS
    ]
    n_samples = int(ablated_arrays[0].shape[0])
    expected = (n_samples, *IMAGE_SHAPE)
    if baseline.shape[0] < n_samples or tuple(baseline.shape[1:]) != IMAGE_SHAPE:
        raise ValueError(f"class {class_idx} baseline shape={baseline.shape}")
    for rank, array in zip(RANKS, ablated_arrays, strict=True):
        if array.shape != expected:
            raise ValueError(f"class {class_idx} rank {rank} shape={array.shape}")

    baseline_coverage = np.empty(n_samples, dtype=np.float32)
    ablated_coverage = np.empty((n_samples, len(RANKS)), dtype=np.float32)
    for start in range(0, n_samples, batch_size):
        stop = min(start + batch_size, n_samples)
        baseline_coverage[start:stop] = ris_coverage(baseline[start:stop], alpha)
        for rank_index, array in enumerate(ablated_arrays):
            ablated_coverage[start:stop, rank_index] = ris_coverage(array[start:stop], alpha)

    baseline_severe = baseline_coverage >= severe_threshold
    rows: list[dict[str, Any]] = []
    for rank_index, rank in enumerate(RANKS):
        current = ablated_coverage[:, rank_index]
        current_severe = current >= severe_threshold
        delta = current - baseline_coverage
        baseline_positive = int(baseline_severe.sum())
        baseline_negative = int((~baseline_severe).sum())
        rows.append(
            {
                "class_idx": class_idx,
                "rank": rank,
                "n_samples": n_samples,
                "baseline_mean_coverage": float(baseline_coverage.mean()),
                "ablated_mean_coverage": float(current.mean()),
                "mean_coverage_delta": float(delta.mean()),
                "median_coverage_delta": float(np.median(delta)),
                "fraction_coverage_decreased": float(np.mean(delta < 0.0)),
                "fraction_coverage_increased": float(np.mean(delta > 0.0)),
                "baseline_severe_rate": float(baseline_severe.mean()),
                "ablated_severe_rate": float(current_severe.mean()),
                "severe_rate_delta": float(current_severe.mean() - baseline_severe.mean()),
                "resolved_count": int(np.sum(baseline_severe & ~current_severe)),
                "introduced_count": int(np.sum(~baseline_severe & current_severe)),
                "resolved_fraction_given_baseline_severe": (
                    float(np.sum(baseline_severe & ~current_severe) / baseline_positive)
                    if baseline_positive
                    else math.nan
                ),
                "introduced_fraction_given_baseline_nonsevere": (
                    float(np.sum(~baseline_severe & current_severe) / baseline_negative)
                    if baseline_negative
                    else math.nan
                ),
            }
        )

    np.savez_compressed(
        experiment_root / "ris_metrics.npz",
        class_idx=np.int64(class_idx),
        alpha=np.float64(alpha),
        severe_threshold=np.float64(severe_threshold),
        ranks=np.asarray(RANKS, dtype=np.int64),
        baseline_coverage=baseline_coverage,
        ablated_coverage=ablated_coverage,
    )
    atomic_json(
        experiment_root / "ris_summary.json",
        {
            "class_idx": class_idx,
            "alpha": alpha,
            "severe_threshold": severe_threshold,
            "rows": rows,
        },
    )
    return rows, baseline_coverage, ablated_coverage


def bootstrap_rank_summary(
    per_class: pd.DataFrame,
    repetitions: int,
    seed: int,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    metrics = (
        "baseline_mean_coverage",
        "ablated_mean_coverage",
        "mean_coverage_delta",
        "baseline_severe_rate",
        "ablated_severe_rate",
        "severe_rate_delta",
        "resolved_fraction_given_baseline_severe",
        "introduced_fraction_given_baseline_nonsevere",
    )
    rows: list[dict[str, Any]] = []
    for rank in RANKS:
        subset = per_class[per_class["rank"] == rank].sort_values("class_idx")
        row: dict[str, Any] = {"rank": rank, "n_classes": len(subset)}
        indices = rng.integers(0, len(subset), size=(repetitions, len(subset)))
        for metric in metrics:
            values = subset[metric].to_numpy(dtype=np.float64)
            point = float(np.nanmean(values))
            sampled = np.nanmean(values[indices], axis=1)
            row[metric] = point
            row[f"{metric}_ci_low"] = float(np.nanpercentile(sampled, 2.5))
            row[f"{metric}_ci_high"] = float(np.nanpercentile(sampled, 97.5))
        rows.append(row)
    return pd.DataFrame(rows)


def errorbar(axis, x, table: pd.DataFrame, metric: str, color: str, label: str) -> None:
    center = table[metric].to_numpy()
    low = table[f"{metric}_ci_low"].to_numpy()
    high = table[f"{metric}_ci_high"].to_numpy()
    axis.errorbar(
        x,
        center,
        yerr=np.vstack([center - low, high - center]),
        color=color,
        marker="o",
        linewidth=1.8,
        capsize=3,
        label=label,
    )


def finish(figure: plt.Figure, path: Path) -> None:
    figure.tight_layout()
    figure.savefig(path.with_suffix(".png"), dpi=200, bbox_inches="tight")
    figure.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(figure)


def plot_summary(summary: pd.DataFrame, figures: Path) -> None:
    ranks = summary["rank"].to_numpy()
    figure, axes = plt.subplots(2, 2, figsize=(11.5, 8.0))
    errorbar(
        axes[0, 0], ranks, summary, "baseline_mean_coverage", COLOR_BASELINE, "original w1"
    )
    errorbar(
        axes[0, 0], ranks, summary, "ablated_mean_coverage", COLOR_ABLATED, "mode removed"
    )
    axes[0, 0].set_ylabel("mean RIS coverage")
    axes[0, 0].set_title("Class-macro RIS coverage")
    axes[0, 0].legend()

    errorbar(
        axes[0, 1], ranks, summary, "mean_coverage_delta", COLOR_DECREASE, "ablated - original"
    )
    axes[0, 1].axhline(0.0, color="0.55", linestyle="--", linewidth=1.0)
    axes[0, 1].set_ylabel("paired coverage change")
    axes[0, 1].set_title("Mean paired RIS change")

    errorbar(
        axes[1, 0], ranks, summary, "baseline_severe_rate", COLOR_BASELINE, "original w1"
    )
    errorbar(
        axes[1, 0], ranks, summary, "ablated_severe_rate", COLOR_ABLATED, "mode removed"
    )
    axes[1, 0].set_ylabel("severe-RIS probability")
    axes[1, 0].set_title("Coverage >= 20%")
    axes[1, 0].legend()

    errorbar(
        axes[1, 1],
        ranks,
        summary,
        "resolved_fraction_given_baseline_severe",
        COLOR_DECREASE,
        "resolved",
    )
    errorbar(
        axes[1, 1],
        ranks,
        summary,
        "introduced_fraction_given_baseline_nonsevere",
        COLOR_INCREASE,
        "introduced",
    )
    axes[1, 1].set_ylabel("conditional transition fraction")
    axes[1, 1].set_title("Severe-RIS transitions")
    axes[1, 1].legend()
    for axis in axes.reshape(-1):
        axis.set_xlabel("removed eigenmode rank")
        axis.set_xticks(RANKS)
        axis.grid(alpha=0.2)
    figure.suptitle("Centered initial-noise eigenmode ablation", y=1.01)
    finish(figure, figures / "ris_change_summary")


def plot_heatmaps(per_class: pd.DataFrame, figures: Path) -> None:
    classes = sorted(per_class["class_idx"].unique())
    coverage = per_class.pivot(index="class_idx", columns="rank", values="mean_coverage_delta")
    severe = per_class.pivot(index="class_idx", columns="rank", values="severe_rate_delta")
    coverage = coverage.loc[classes, list(RANKS)].to_numpy()
    severe = severe.loc[classes, list(RANKS)].to_numpy()
    figure, axes = plt.subplots(1, 2, figsize=(10.0, 13.0))
    for axis, values, title, label in (
        (axes[0], coverage, "Mean coverage change", "ablated - original"),
        (axes[1], severe, "Severe-rate change", "ablated - original"),
    ):
        limit = float(np.nanmax(np.abs(values)))
        image = axis.imshow(values, cmap="RdBu_r", vmin=-limit, vmax=limit, aspect="auto")
        axis.set_title(title)
        axis.set_xlabel("removed eigenmode rank")
        axis.set_xticks(range(5), RANKS)
        axis.set_yticks(range(len(classes)), classes, fontsize=6)
        axis.set_ylabel("ImageNet class")
        figure.colorbar(image, ax=axis, shrink=0.72, label=label)
    finish(figure, figures / "per_class_ris_change_heatmaps")


def plot_delta_distributions(
    pooled_deltas: list[np.ndarray], figures: Path, seed: int
) -> None:
    rng = np.random.default_rng(seed)
    sampled: list[np.ndarray] = []
    for values in pooled_deltas:
        count = min(100_000, len(values))
        indices = rng.choice(len(values), size=count, replace=False)
        sampled.append(values[indices])
    figure, axis = plt.subplots(figsize=(8.5, 5.0))
    axis.violinplot(sampled, positions=RANKS, showmeans=True, showextrema=False)
    axis.axhline(0.0, color="0.45", linestyle="--", linewidth=1.0)
    axis.set_xticks(RANKS)
    axis.set_xlabel("removed eigenmode rank")
    axis.set_ylabel("per-sample RIS coverage change")
    axis.set_title("Paired RIS changes across 57 classes")
    axis.grid(axis="y", alpha=0.2)
    finish(figure, figures / "paired_coverage_delta_distributions")


def select_representatives(
    class_ids: list[int],
    coverages: dict[int, tuple[np.ndarray, np.ndarray]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for rank_index, rank in enumerate(RANKS):
        best: tuple[float, int, int, float, float] | None = None
        for class_idx in class_ids:
            baseline, ablated = coverages[class_idx]
            delta = ablated[:, rank_index] - baseline
            sample_idx = int(np.argmin(delta))
            candidate = (
                float(delta[sample_idx]),
                class_idx,
                sample_idx,
                float(baseline[sample_idx]),
                float(ablated[sample_idx, rank_index]),
            )
            if best is None or candidate[0] < best[0]:
                best = candidate
        assert best is not None
        rows.append(
            {
                "rank": rank,
                "class_idx": best[1],
                "sample_idx": best[2],
                "baseline_coverage": best[3],
                "ablated_coverage": best[4],
                "coverage_delta": best[0],
            }
        )
    return rows


def display_image(image: np.ndarray) -> np.ndarray:
    return np.clip((image.astype(np.float32).transpose(1, 2, 0) + 1.0) / 2.0, 0.0, 1.0)


def plot_representatives(
    data_root: Path,
    generated_root: Path,
    output_subdir: str,
    rows: list[dict[str, Any]],
    alpha: float,
    figures: Path,
) -> None:
    figure, axes = plt.subplots(len(rows), 4, figsize=(10.0, 12.5))
    for row_index, row in enumerate(rows):
        class_idx = int(row["class_idx"])
        rank = int(row["rank"])
        sample_idx = int(row["sample_idx"])
        class_dir = data_root / f"class_{class_idx}"
        original = np.load(
            class_dir / "cfg_samples/cfg/w1/final.npy", mmap_mode="r"
        )[sample_idx]
        ablated = np.load(
            generated_root
            / f"class_{class_idx}"
            / output_subdir
            / f"u{rank}_removed/final.npy",
            mmap_mode="r",
        )[sample_idx]
        original_mask = np.all(np.abs(original.astype(np.float32)) > alpha, axis=0)
        ablated_mask = np.all(np.abs(ablated.astype(np.float32)) > alpha, axis=0)
        axes[row_index, 0].imshow(display_image(original))
        axes[row_index, 1].imshow(original_mask, cmap="Reds", vmin=0, vmax=1)
        axes[row_index, 2].imshow(display_image(ablated))
        axes[row_index, 3].imshow(ablated_mask, cmap="Reds", vmin=0, vmax=1)
        axes[row_index, 0].set_ylabel(
            f"remove u{rank}\nclass {class_idx}, seed {sample_idx}", fontsize=9
        )
        axes[row_index, 0].set_title(f"original\narea={row['baseline_coverage']:.1%}")
        axes[row_index, 1].set_title("original RIS mask")
        axes[row_index, 2].set_title(f"ablated\narea={row['ablated_coverage']:.1%}")
        axes[row_index, 3].set_title("ablated RIS mask")
        for axis in axes[row_index]:
            axis.set_xticks([])
            axis.set_yticks([])
    figure.suptitle("Largest paired RIS-coverage decrease for each removed mode", y=1.005)
    finish(figure, figures / "representative_ris_decreases")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--generated-root", type=Path, default=None)
    parser.add_argument("--output-subdir", default=DEFAULT_OUTPUT_SUBDIR)
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT)
    parser.add_argument("--alpha", type=float, default=0.95)
    parser.add_argument("--severe-threshold", type=float, default=0.20)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--bootstrap", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20260904)
    parser.add_argument("--expected-classes", type=int, default=57)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    data_root = args.data_root.resolve()
    generated_root = (
        data_root if args.generated_root is None else args.generated_root.resolve()
    )
    results_root = args.results_root.resolve()
    tables = results_root / "tables"
    figures = results_root / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    class_ids = discover_complete(data_root, generated_root, args.output_subdir)
    if len(class_ids) != args.expected_classes:
        raise RuntimeError(
            f"expected {args.expected_classes} completed classes; discovered {len(class_ids)}"
        )

    all_rows: list[dict[str, Any]] = []
    coverages: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    pooled: list[list[np.ndarray]] = [[] for _ in RANKS]
    for position, class_idx in enumerate(class_ids, start=1):
        rows, baseline, ablated = class_metrics(
            data_root,
            generated_root,
            args.output_subdir,
            class_idx,
            args.alpha,
            args.severe_threshold,
            args.batch_size,
        )
        all_rows.extend(rows)
        coverages[class_idx] = (baseline, ablated)
        for rank_index in range(len(RANKS)):
            pooled[rank_index].append(ablated[:, rank_index] - baseline)
        print(f"[analysis] class {class_idx}; {position}/{len(class_ids)}", flush=True)

    per_class = pd.DataFrame(all_rows)
    summary = bootstrap_rank_summary(per_class, args.bootstrap, args.seed)
    per_class.to_csv(tables / "per_class_ris_change.csv", index=False)
    summary.to_csv(tables / "rank_summary.csv", index=False)
    pooled_arrays = [np.concatenate(values) for values in pooled]
    representatives = select_representatives(class_ids, coverages)
    pd.DataFrame(representatives).to_csv(tables / "representative_samples.csv", index=False)
    plot_summary(summary, figures)
    plot_heatmaps(per_class, figures)
    plot_delta_distributions(pooled_arrays, figures, args.seed + 1)
    plot_representatives(
        data_root,
        generated_root,
        args.output_subdir,
        representatives,
        args.alpha,
        figures,
    )
    atomic_json(
        results_root / "analysis.json",
        {
            "schema_version": 1,
            "experiment": "centered_eigenmode_ablation",
            "n_classes": len(class_ids),
            "class_ids": class_ids,
            "n_samples_per_class": int(next(iter(coverages.values()))[0].size),
            "ranks": list(RANKS),
            "data_root": str(data_root),
            "generated_root": str(generated_root),
            "ris_definition": {
                "pixel_mask": "all three channels satisfy abs(value) > alpha",
                "alpha": args.alpha,
                "coverage": "RIS pixels / 4096",
                "severe_threshold": args.severe_threshold,
            },
            "class_bootstrap_repetitions": args.bootstrap,
            "seed": args.seed,
        },
    )
    print(f"[done] results={results_root}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

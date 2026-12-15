#!/usr/bin/env python3
"""Measure simultaneous extreme final-image coordinates in the class top-10 PCA basis."""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


SCRIPT_DIR = Path('/path/to/workspace/Linear_CFG/edm/ris_and_initial_noise_correlation/analyze_final_top10_joint_extremes.py').parent
EDM_ROOT = SCRIPT_DIR.parent
DEFAULT_DATA_ROOT = Path("/path/to/outputs/Covariance_ImageNetGenerated")
DEFAULT_W1_RESULTS = EDM_ROOT / "eigenvectors_linearity" / "results"
DEFAULT_SHARED_BASIS = (
    EDM_ROOT / "linearity_analysis" / "results" / "_shared" / "per_class"
)
DEFAULT_OUTPUT_ROOT = SCRIPT_DIR / "results"
DEFAULT_SUMMARY_TABLE = (
    DEFAULT_OUTPUT_ROOT / "tables" / "final_top10_joint_extremes_summary.csv"
)
DEFAULT_PER_CLASS_TABLE = (
    DEFAULT_OUTPUT_ROOT / "tables" / "final_top10_joint_extremes_per_class.csv"
)
DEFAULT_MARKDOWN = (
    DEFAULT_OUTPUT_ROOT / "tables" / "final_top10_joint_extremes_summary.md"
)
DEFAULT_OUTPUT_STEM = (
    DEFAULT_OUTPUT_ROOT / "figures" / "final_top10_joint_extremes_w1_w2"
)
IMAGE_SHAPE = (3, 64, 64)
DIMENSION = int(np.prod(IMAGE_SHAPE))
TOP_K = 10
THRESHOLDS = (1.5, 2.0)
MIN_SIMULTANEOUS = 2


@dataclass(frozen=True)
class ClassHistogram:
    class_idx: int
    weight: float
    n_samples: int
    histograms: dict[float, np.ndarray]


def parse_class_idx(path: Path, suffix: str) -> int:
    name = path.name
    if not name.startswith("class_") or not name.endswith(suffix):
        raise ValueError(f"cannot parse class index from {path}")
    return int(name[len("class_") : -len(suffix)])


def histogram_from_z(z: np.ndarray, threshold: float) -> np.ndarray:
    if z.ndim != 2 or z.shape[1] != TOP_K:
        raise ValueError(f"unexpected standardized coefficient shape: {z.shape}")
    extreme_count = np.sum(np.abs(z) > threshold, axis=1)
    return np.bincount(extreme_count, minlength=TOP_K + 1).astype(np.int64)


def load_w1_histograms(
    w1_results: Path,
    thresholds: Sequence[float],
    expected_classes: int,
    expected_samples: int,
) -> list[ClassHistogram]:
    output: list[ClassHistogram] = []
    coeff_paths = sorted((w1_results / "per_class").glob("class_*_coeffs.npz"))
    for coeff_path in coeff_paths:
        class_idx = parse_class_idx(coeff_path, "_coeffs.npz")
        basis_path = w1_results / "basis_cache" / f"class_{class_idx:03d}.npz"
        if not basis_path.is_file():
            raise FileNotFoundError(basis_path)
        with np.load(coeff_path) as coefficients, np.load(basis_path) as basis:
            coeff = coefficients["coeff_gen"][:, :TOP_K].astype(np.float64)
            eigenvalues = basis["lam_top"][:TOP_K].astype(np.float64)
        if coeff.shape != (expected_samples, TOP_K):
            raise ValueError(f"{coeff_path}: unexpected coeff shape {coeff.shape}")
        if np.any(eigenvalues <= 0.0):
            raise ValueError(f"{basis_path}: nonpositive top eigenvalue")
        z = coeff / np.sqrt(eigenvalues)[None, :]
        output.append(
            ClassHistogram(
                class_idx=class_idx,
                weight=1.0,
                n_samples=len(z),
                histograms={
                    threshold: histogram_from_z(z, threshold)
                    for threshold in thresholds
                },
            )
        )
    if len(output) != expected_classes:
        raise ValueError(
            f"expected {expected_classes} w=1 classes and found {len(output)}"
        )
    print(
        f"[w1] classes={len(output)} samples={sum(row.n_samples for row in output):,}",
        flush=True,
    )
    return output


def discover_w2_classes(data_root: Path) -> list[int]:
    output: list[int] = []
    for path in sorted(data_root.glob("class_*")):
        if not path.is_dir():
            continue
        try:
            class_idx = int(path.name.split("_", 1)[1])
        except (IndexError, ValueError):
            continue
        if (path / "cfg_samples" / "cfg" / "w2" / "final.npy").is_file():
            output.append(class_idx)
    return sorted(output)


def load_w2_histograms(
    data_root: Path,
    shared_basis_root: Path,
    w1_basis_root: Path,
    thresholds: Sequence[float],
    expected_classes: int,
    expected_samples: int,
    batch_size: int,
) -> list[ClassHistogram]:
    output: list[ClassHistogram] = []
    class_ids = discover_w2_classes(data_root)
    if len(class_ids) != expected_classes:
        raise ValueError(
            f"expected {expected_classes} w=2 classes and found {len(class_ids)}"
        )

    for class_position, class_idx in enumerate(class_ids, start=1):
        basis_path = shared_basis_root / f"class_{class_idx:03d}" / "basis.npz"
        image_path = (
            data_root
            / f"class_{class_idx}"
            / "cfg_samples"
            / "cfg"
            / "w2"
            / "final.npy"
        )
        if not basis_path.is_file():
            raise FileNotFoundError(basis_path)
        with np.load(basis_path) as basis:
            u_top = np.ascontiguousarray(
                basis["u_top"][:, :TOP_K].astype(np.float32)
            )
            eigenvalues = basis["eigenvalues"][:TOP_K].astype(np.float64)
            mean = basis["mean"].astype(np.float32)
        reference_basis_path = w1_basis_root / f"class_{class_idx:03d}.npz"
        if not reference_basis_path.is_file():
            raise FileNotFoundError(reference_basis_path)
        with np.load(reference_basis_path) as reference:
            reference_u = reference["u_top"][:, :TOP_K].astype(np.float32)
            reference_eigenvalues = reference["lam_top"][:TOP_K].astype(np.float64)
        if not np.allclose(u_top, reference_u, rtol=0.0, atol=1e-6):
            raise ValueError(f"top-10 basis mismatch for class {class_idx}")
        if not np.allclose(
            eigenvalues, reference_eigenvalues, rtol=0.0, atol=1e-8
        ):
            raise ValueError(f"top-10 eigenvalue mismatch for class {class_idx}")
        if u_top.shape != (DIMENSION, TOP_K):
            raise ValueError(f"{basis_path}: unexpected basis shape {u_top.shape}")
        if mean.shape != (DIMENSION,):
            raise ValueError(f"{basis_path}: unexpected mean shape {mean.shape}")
        if np.any(eigenvalues <= 0.0):
            raise ValueError(f"{basis_path}: nonpositive top eigenvalue")

        images = np.load(image_path, mmap_mode="r")
        if images.shape != (expected_samples, *IMAGE_SHAPE):
            raise ValueError(f"{image_path}: unexpected image shape {images.shape}")
        scales = np.sqrt(eigenvalues).astype(np.float32)
        histograms = {
            threshold: np.zeros(TOP_K + 1, dtype=np.int64)
            for threshold in thresholds
        }
        for start in range(0, expected_samples, batch_size):
            stop = min(start + batch_size, expected_samples)
            block = np.asarray(images[start:stop], dtype=np.float32).reshape(
                stop - start, DIMENSION
            )
            z = ((block - mean) @ u_top) / scales[None, :]
            for threshold in thresholds:
                histograms[threshold] += histogram_from_z(z, threshold)
        if any(int(histogram.sum()) != expected_samples for histogram in histograms.values()):
            raise AssertionError(f"class {class_idx}: histogram total mismatch")
        output.append(
            ClassHistogram(
                class_idx=class_idx,
                weight=2.0,
                n_samples=expected_samples,
                histograms=histograms,
            )
        )
        print(
            f"[w2] class={class_idx:03d} "
            f"({class_position}/{len(class_ids)})",
            flush=True,
        )
    print(
        f"[w2] classes={len(output)} samples={sum(row.n_samples for row in output):,}",
        flush=True,
    )
    return output


def normal_two_sided_tail(threshold: float) -> float:
    return math.erfc(threshold / math.sqrt(2.0))


def binomial_exact(n: int, probability: float, count: int) -> float:
    return (
        math.comb(n, count)
        * probability**count
        * (1.0 - probability) ** (n - count)
    )


def theoretical_probabilities(threshold: float) -> tuple[np.ndarray, np.ndarray]:
    marginal = normal_two_sided_tail(threshold)
    exact = np.asarray(
        [binomial_exact(TOP_K, marginal, count) for count in range(TOP_K + 1)],
        dtype=np.float64,
    )
    survival = np.asarray(
        [exact[count:].sum() for count in range(TOP_K + 1)], dtype=np.float64
    )
    return exact, survival


def bootstrap_macro_ci(
    class_rates: np.ndarray,
    repetitions: int,
    rng: np.random.Generator,
) -> tuple[float, float]:
    n_classes = len(class_rates)
    draws = rng.integers(0, n_classes, size=(repetitions, n_classes))
    bootstrap = class_rates[draws].mean(axis=1)
    return float(np.quantile(bootstrap, 0.025)), float(np.quantile(bootstrap, 0.975))


def cohort_summary_rows(
    cohort: str,
    weight: float,
    class_histograms: Sequence[ClassHistogram],
    thresholds: Sequence[float],
    bootstrap: int,
    rng: np.random.Generator,
) -> list[dict[str, float | int | str]]:
    output: list[dict[str, float | int | str]] = []
    n_classes = len(class_histograms)
    total_samples = sum(row.n_samples for row in class_histograms)
    for threshold in thresholds:
        theory_exact, theory_survival = theoretical_probabilities(threshold)
        class_hist = np.stack(
            [row.histograms[threshold] for row in class_histograms], axis=0
        )
        pooled_hist = class_hist.sum(axis=0)
        class_n = class_hist.sum(axis=1)
        for simultaneous in range(MIN_SIMULTANEOUS, TOP_K + 1):
            exact_count = int(pooled_hist[simultaneous])
            at_least_count = int(pooled_hist[simultaneous:].sum())
            class_at_least_rates = (
                class_hist[:, simultaneous:].sum(axis=1) / class_n
            )
            ci_low, ci_high = bootstrap_macro_ci(
                class_at_least_rates, bootstrap, rng
            )
            empirical_at_least = at_least_count / total_samples
            theoretical_at_least = float(theory_survival[simultaneous])
            output.append(
                {
                    "cohort": cohort,
                    "weight": weight,
                    "n_classes": n_classes,
                    "n_samples": total_samples,
                    "threshold": threshold,
                    "simultaneous_k": simultaneous,
                    "definition": "at_least_k_of_top10",
                    "empirical_at_least_count": at_least_count,
                    "empirical_at_least_probability": empirical_at_least,
                    "class_macro_at_least_probability": float(
                        class_at_least_rates.mean()
                    ),
                    "class_bootstrap_ci_low": ci_low,
                    "class_bootstrap_ci_high": ci_high,
                    "theoretical_at_least_probability": theoretical_at_least,
                    "empirical_over_theory_at_least": (
                        empirical_at_least / theoretical_at_least
                    ),
                    "empirical_exact_count": exact_count,
                    "empirical_exact_probability": exact_count / total_samples,
                    "theoretical_exact_probability": float(
                        theory_exact[simultaneous]
                    ),
                    "marginal_theoretical_probability": normal_two_sided_tail(
                        threshold
                    ),
                }
            )
    return output


def per_class_rows(
    cohort: str,
    class_histograms: Sequence[ClassHistogram],
    thresholds: Sequence[float],
) -> list[dict[str, float | int | str]]:
    output: list[dict[str, float | int | str]] = []
    for row in class_histograms:
        for threshold in thresholds:
            histogram = row.histograms[threshold]
            for simultaneous in range(MIN_SIMULTANEOUS, TOP_K + 1):
                output.append(
                    {
                        "cohort": cohort,
                        "weight": row.weight,
                        "class_idx": row.class_idx,
                        "n_samples": row.n_samples,
                        "threshold": threshold,
                        "simultaneous_k": simultaneous,
                        "at_least_count": int(histogram[simultaneous:].sum()),
                        "at_least_probability": float(
                            histogram[simultaneous:].sum() / row.n_samples
                        ),
                        "exact_count": int(histogram[simultaneous]),
                        "exact_probability": float(
                            histogram[simultaneous] / row.n_samples
                        ),
                    }
                )
    return output


def format_probability(probability: float, count: int | None = None) -> str:
    if probability == 0.0:
        return "0%" if count is None else f"0% ({count})"
    percentage = 100.0 * probability
    if percentage >= 1e-3:
        text = f"{percentage:.4f}%"
    else:
        text = f"{percentage:.3e}%"
    return text if count is None else f"{text} ({count:,})"


def save_markdown(path: Path, summary: pd.DataFrame) -> None:
    lines = [
        "# Simultaneous final-image top-10 PCA extremes",
        "",
        r"Definition: $z_i=u_{c,i}^T(x-\mu_c)/\sqrt{\lambda_{c,i}}$ and "
        r"$K_t=\#\{i\leq10:|z_i|>t\}$.",
        "",
        r"Primary entries are $P(K_t\geq k)$; empirical cells include the pooled count.",
        r"The Gaussian reference is Binomial$(10, 2\Phi(-t))$.",
        "",
    ]
    cohort_order = ("w1_all57", "w1_matched47", "w2_matched47")
    for threshold in THRESHOLDS:
        lines.extend(
            [
                f"## |z| > {threshold:g}",
                "",
                "| at least k | w=1 all 57 | w=1 matched 47 | "
                "w=2 matched 47 | independent Gaussian |",
                "|---:|---:|---:|---:|---:|",
            ]
        )
        threshold_rows = summary.loc[summary["threshold"] == threshold]
        for simultaneous in range(MIN_SIMULTANEOUS, TOP_K + 1):
            k_rows = threshold_rows.loc[
                threshold_rows["simultaneous_k"] == simultaneous
            ]
            empirical_cells = []
            for cohort in cohort_order:
                item = k_rows.loc[k_rows["cohort"] == cohort].iloc[0]
                empirical_cells.append(
                    format_probability(
                        float(item["empirical_at_least_probability"]),
                        int(item["empirical_at_least_count"]),
                    )
                )
            theory = float(k_rows.iloc[0]["theoretical_at_least_probability"])
            lines.append(
                f"| {simultaneous} | {empirical_cells[0]} | "
                f"{empirical_cells[1]} | {empirical_cells[2]} | "
                f"{format_probability(theory)} |"
            )
        lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"[table] {path}", flush=True)


def plot_summary(summary: pd.DataFrame, output_stem: Path) -> None:
    figure, axes = plt.subplots(1, len(THRESHOLDS), figsize=(14.5, 5.8), sharey=True)
    styles = {
        "w1_all57": {
            "label": "$w=1$, all 57 classes",
            "color": "#1f77b4",
            "marker": "o",
            "linestyle": "-",
        },
        "w1_matched47": {
            "label": "$w=1$, matched 47 classes",
            "color": "#17becf",
            "marker": "x",
            "linestyle": ":",
        },
        "w2_matched47": {
            "label": "$w=2$, matched 47 classes",
            "color": "#ff7f0e",
            "marker": "s",
            "linestyle": "-",
        },
    }
    for axis, threshold in zip(axes, THRESHOLDS, strict=True):
        threshold_rows = summary.loc[summary["threshold"] == threshold]
        for cohort, style in styles.items():
            rows = threshold_rows.loc[threshold_rows["cohort"] == cohort].sort_values(
                "simultaneous_k"
            )
            x = rows["simultaneous_k"].to_numpy()
            probabilities = rows["empirical_at_least_probability"].to_numpy()
            n_samples = int(rows["n_samples"].iloc[0])
            plotted = np.maximum(probabilities, 0.5 / n_samples)
            axis.plot(x, plotted, linewidth=2.0, markersize=5.0, **style)
            zero = probabilities == 0.0
            if np.any(zero):
                axis.scatter(
                    x[zero],
                    plotted[zero],
                    marker="v",
                    s=42,
                    facecolors="none",
                    edgecolors=style["color"],
                    linewidths=1.2,
                    zorder=4,
                )

        theory_rows = threshold_rows.loc[
            threshold_rows["cohort"] == "w1_all57"
        ].sort_values("simultaneous_k")
        axis.plot(
            theory_rows["simultaneous_k"],
            theory_rows["theoretical_at_least_probability"],
            color="black",
            linestyle="--",
            marker=".",
            linewidth=1.8,
            label="independent Gaussian theory",
        )
        axis.set_yscale("log")
        axis.set_xticks(range(MIN_SIMULTANEOUS, TOP_K + 1))
        axis.set_xlabel(r"minimum simultaneous components $k$")
        axis.set_title(rf"$|z_i|>{threshold:g}$")
        axis.grid(alpha=0.22, which="both")
    axes[0].set_ylabel(r"sample fraction $P(K_t\geq k)$")
    axes[0].legend(fontsize=8.5, loc="lower left")
    figure.suptitle(
        "Simultaneous extremes among final-image class-PCA top-10 coordinates\n"
        r"$z_i=u_{c,i}^{\mathsf{T}}(x-\mu_c)/\sqrt{\lambda_{c,i}}$; "
        "theory: independent standard Gaussian coordinates",
        fontsize=13,
        y=0.99,
    )
    figure.text(
        0.5,
        0.008,
        "Open downward markers denote zero observed events and are displayed at "
        "0.5/N for the log scale.",
        ha="center",
        fontsize=8.5,
    )
    figure.tight_layout(rect=(0.0, 0.045, 1.0, 0.91))
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_stem.with_suffix(".png"), dpi=180, bbox_inches="tight")
    figure.savefig(output_stem.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(figure)
    print(f"[figure] {output_stem.with_suffix('.png')}", flush=True)
    print(f"[figure] {output_stem.with_suffix('.pdf')}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description=__doc__,
    )
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--w1-results", type=Path, default=DEFAULT_W1_RESULTS)
    parser.add_argument(
        "--shared-basis-root", type=Path, default=DEFAULT_SHARED_BASIS
    )
    parser.add_argument("--summary-table", type=Path, default=DEFAULT_SUMMARY_TABLE)
    parser.add_argument(
        "--per-class-table", type=Path, default=DEFAULT_PER_CLASS_TABLE
    )
    parser.add_argument("--markdown", type=Path, default=DEFAULT_MARKDOWN)
    parser.add_argument("--output-stem", type=Path, default=DEFAULT_OUTPUT_STEM)
    parser.add_argument("--expected-w1-classes", type=int, default=57)
    parser.add_argument("--expected-w2-classes", type=int, default=47)
    parser.add_argument("--expected-samples", type=int, default=10_000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--bootstrap", type=int, default=5_000)
    parser.add_argument("--seed", type=int, default=20260904)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.expected_w1_classes < 1 or args.expected_w2_classes < 1:
        raise ValueError("expected class counts must be positive")
    if args.expected_samples < 1 or args.batch_size < 1 or args.bootstrap < 1:
        raise ValueError("sample, batch, and bootstrap counts must be positive")

    w1 = load_w1_histograms(
        args.w1_results.resolve(),
        THRESHOLDS,
        args.expected_w1_classes,
        args.expected_samples,
    )
    w2 = load_w2_histograms(
        args.data_root.resolve(),
        args.shared_basis_root.resolve(),
        (args.w1_results.resolve() / "basis_cache"),
        THRESHOLDS,
        args.expected_w2_classes,
        args.expected_samples,
        args.batch_size,
    )
    w2_class_ids = {row.class_idx for row in w2}
    w1_matched = [row for row in w1 if row.class_idx in w2_class_ids]
    if len(w1_matched) != len(w2):
        raise ValueError("w=1/w=2 matched class sets differ")

    rng = np.random.default_rng(args.seed)
    summary_rows: list[dict[str, float | int | str]] = []
    for cohort, weight, rows in (
        ("w1_all57", 1.0, w1),
        ("w1_matched47", 1.0, w1_matched),
        ("w2_matched47", 2.0, w2),
    ):
        summary_rows.extend(
            cohort_summary_rows(
                cohort, weight, rows, THRESHOLDS, args.bootstrap, rng
            )
        )
    summary = pd.DataFrame(summary_rows)
    args.summary_table.resolve().parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.summary_table.resolve(), index=False)
    print(f"[table] {args.summary_table.resolve()}", flush=True)

    per_class = pd.DataFrame(
        per_class_rows("w1_all57", w1, THRESHOLDS)
        + per_class_rows("w2_matched47", w2, THRESHOLDS)
    )
    args.per_class_table.resolve().parent.mkdir(parents=True, exist_ok=True)
    per_class.to_csv(args.per_class_table.resolve(), index=False)
    print(f"[table] {args.per_class_table.resolve()}", flush=True)

    save_markdown(args.markdown.resolve(), summary)
    plot_summary(summary, args.output_stem.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

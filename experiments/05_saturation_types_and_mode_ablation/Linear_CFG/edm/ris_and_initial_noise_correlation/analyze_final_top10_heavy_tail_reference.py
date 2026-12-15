#!/usr/bin/env python3
"""Fit Student-t marginals and predict simultaneous top-10 final-image extremes."""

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
from scipy import optimize, special, stats  # noqa: E402

from analyze_final_top10_joint_extremes import (  # noqa: E402
    DEFAULT_DATA_ROOT,
    DEFAULT_SHARED_BASIS,
    DEFAULT_W1_RESULTS,
    DIMENSION,
    IMAGE_SHAPE,
    MIN_SIMULTANEOUS,
    THRESHOLDS,
    TOP_K,
    discover_w2_classes,
    parse_class_idx,
    theoretical_probabilities,
)


SCRIPT_DIR = Path('/path/to/workspace/Linear_CFG/edm/ris_and_initial_noise_correlation/analyze_final_top10_heavy_tail_reference.py').parent
DEFAULT_OUTPUT_ROOT = SCRIPT_DIR / "results"
DEFAULT_OUTPUT_TABLE = (
    DEFAULT_OUTPUT_ROOT / "tables" / "final_top10_heavy_tail_reference.csv"
)
DEFAULT_FIT_TABLE = (
    DEFAULT_OUTPUT_ROOT / "tables" / "final_top10_student_t_fits.csv"
)
DEFAULT_MARKDOWN = (
    DEFAULT_OUTPUT_ROOT / "tables" / "final_top10_heavy_tail_reference.md"
)
DEFAULT_OUTPUT_STEM = (
    DEFAULT_OUTPUT_ROOT / "figures" / "final_top10_heavy_tail_reference"
)


@dataclass(frozen=True)
class ClassCoordinates:
    class_idx: int
    weight: float
    z: np.ndarray


@dataclass(frozen=True)
class StudentTFit:
    cohort: str
    df_mle: float
    pooled_excess_kurtosis: float
    df_from_kurtosis: float
    n_coordinates: int


def load_w1_coordinates(
    w1_results: Path,
    expected_classes: int,
    expected_samples: int,
) -> list[ClassCoordinates]:
    output: list[ClassCoordinates] = []
    paths = sorted((w1_results / "per_class").glob("class_*_coeffs.npz"))
    for path in paths:
        class_idx = parse_class_idx(path, "_coeffs.npz")
        basis_path = w1_results / "basis_cache" / f"class_{class_idx:03d}.npz"
        with np.load(path) as coefficients, np.load(basis_path) as basis:
            coefficient = coefficients["coeff_gen"][:, :TOP_K].astype(np.float64)
            eigenvalues = basis["lam_top"][:TOP_K].astype(np.float64)
        if coefficient.shape != (expected_samples, TOP_K):
            raise ValueError(f"{path}: unexpected coefficient shape {coefficient.shape}")
        z = (coefficient / np.sqrt(eigenvalues)[None, :]).astype(np.float32)
        output.append(ClassCoordinates(class_idx=class_idx, weight=1.0, z=z))
    if len(output) != expected_classes:
        raise ValueError(
            f"expected {expected_classes} w=1 classes and found {len(output)}"
        )
    print(f"[load] w=1 classes={len(output)}", flush=True)
    return output


def load_w2_coordinates(
    data_root: Path,
    shared_basis_root: Path,
    w1_basis_root: Path,
    expected_classes: int,
    expected_samples: int,
    batch_size: int,
) -> list[ClassCoordinates]:
    class_ids = discover_w2_classes(data_root)
    if len(class_ids) != expected_classes:
        raise ValueError(
            f"expected {expected_classes} w=2 classes and found {len(class_ids)}"
        )
    output: list[ClassCoordinates] = []
    for position, class_idx in enumerate(class_ids, start=1):
        basis_path = shared_basis_root / f"class_{class_idx:03d}" / "basis.npz"
        reference_path = w1_basis_root / f"class_{class_idx:03d}.npz"
        image_path = (
            data_root
            / f"class_{class_idx}"
            / "cfg_samples"
            / "cfg"
            / "w2"
            / "final.npy"
        )
        with np.load(basis_path) as basis, np.load(reference_path) as reference:
            u_top = np.ascontiguousarray(
                basis["u_top"][:, :TOP_K].astype(np.float32)
            )
            eigenvalues = basis["eigenvalues"][:TOP_K].astype(np.float64)
            mean = basis["mean"].astype(np.float32)
            reference_u = reference["u_top"][:, :TOP_K].astype(np.float32)
            reference_eigenvalues = reference["lam_top"][:TOP_K].astype(np.float64)
        if u_top.shape != (DIMENSION, TOP_K) or mean.shape != (DIMENSION,):
            raise ValueError(f"invalid basis cache for class {class_idx}")
        if not np.allclose(u_top, reference_u, rtol=0.0, atol=1e-6):
            raise ValueError(f"basis mismatch for class {class_idx}")
        if not np.allclose(
            eigenvalues, reference_eigenvalues, rtol=0.0, atol=1e-8
        ):
            raise ValueError(f"eigenvalue mismatch for class {class_idx}")

        images = np.load(image_path, mmap_mode="r")
        if images.shape != (expected_samples, *IMAGE_SHAPE):
            raise ValueError(f"{image_path}: unexpected shape {images.shape}")
        z = np.empty((expected_samples, TOP_K), dtype=np.float32)
        scales = np.sqrt(eigenvalues).astype(np.float32)
        for start in range(0, expected_samples, batch_size):
            stop = min(start + batch_size, expected_samples)
            block = np.asarray(images[start:stop], dtype=np.float32).reshape(
                stop - start, DIMENSION
            )
            z[start:stop] = ((block - mean) @ u_top) / scales[None, :]
        output.append(ClassCoordinates(class_idx=class_idx, weight=2.0, z=z))
        print(
            f"[load] w=2 class={class_idx:03d} ({position}/{len(class_ids)})",
            flush=True,
        )
    return output


def standardized_marginals(
    coordinates: Sequence[ClassCoordinates],
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    standardized: list[np.ndarray] = []
    means: list[np.ndarray] = []
    standard_deviations: list[np.ndarray] = []
    for row in coordinates:
        mean = row.z.mean(axis=0, dtype=np.float64)
        standard_deviation = row.z.std(axis=0, dtype=np.float64)
        if np.any(standard_deviation <= 0.0):
            raise ValueError(f"class {row.class_idx}: nonpositive coordinate scale")
        standardized.append(
            ((row.z.astype(np.float64) - mean) / standard_deviation).astype(
                np.float32
            )
        )
        means.append(mean)
        standard_deviations.append(standard_deviation)
    return standardized, means, standard_deviations


def fit_unit_variance_student_t(
    cohort: str,
    standardized: Sequence[np.ndarray],
) -> StudentTFit:
    values = np.concatenate([array.reshape(-1) for array in standardized]).astype(
        np.float64
    )
    squared = values**2

    def negative_mean_log_likelihood(df: float) -> float:
        constant = (
            special.gammaln((df + 1.0) / 2.0)
            - special.gammaln(df / 2.0)
            - 0.5 * math.log((df - 2.0) * math.pi)
        )
        mean_log_kernel = np.log1p(squared / (df - 2.0)).mean()
        return -float(constant - 0.5 * (df + 1.0) * mean_log_kernel)

    result = optimize.minimize_scalar(
        negative_mean_log_likelihood,
        bounds=(2.01, 500.0),
        method="bounded",
        options={"xatol": 1e-8},
    )
    if not result.success:
        raise RuntimeError(f"Student-t fit failed for {cohort}: {result.message}")
    excess_kurtosis = float(np.mean(values**4) - 3.0)
    df_from_kurtosis = (
        4.0 + 6.0 / excess_kurtosis if excess_kurtosis > 0.0 else math.inf
    )
    fit = StudentTFit(
        cohort=cohort,
        df_mle=float(result.x),
        pooled_excess_kurtosis=excess_kurtosis,
        df_from_kurtosis=df_from_kurtosis,
        n_coordinates=len(values),
    )
    print(
        f"[fit] {cohort}: df_mle={fit.df_mle:.6f} "
        f"excess_kurtosis={fit.pooled_excess_kurtosis:.6f} "
        f"df_moment={fit.df_from_kurtosis:.6f}",
        flush=True,
    )
    return fit


def poisson_binomial_pmf(probabilities: np.ndarray) -> np.ndarray:
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if probabilities.ndim != 1 or len(probabilities) != TOP_K:
        raise ValueError(f"unexpected probability shape {probabilities.shape}")
    pmf = np.zeros(TOP_K + 1, dtype=np.float64)
    pmf[0] = 1.0
    for index, probability in enumerate(probabilities):
        previous = pmf.copy()
        pmf.fill(0.0)
        pmf[: index + 1] += previous[: index + 1] * (1.0 - probability)
        pmf[1 : index + 2] += previous[: index + 1] * probability
    return pmf


def batched_poisson_binomial_pmf(probabilities: np.ndarray) -> np.ndarray:
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if probabilities.ndim != 2 or probabilities.shape[1] != TOP_K:
        raise ValueError(f"unexpected batched probability shape {probabilities.shape}")
    pmf = np.zeros((len(probabilities), TOP_K + 1), dtype=np.float64)
    pmf[:, 0] = 1.0
    for index in range(TOP_K):
        previous = pmf.copy()
        pmf.fill(0.0)
        probability = probabilities[:, index]
        pmf[:, : index + 1] += previous[:, : index + 1] * (
            1.0 - probability[:, None]
        )
        pmf[:, 1 : index + 2] += previous[:, : index + 1] * probability[:, None]
    return pmf


def student_t_marginal_tail(
    threshold: float,
    means: np.ndarray,
    standard_deviations: np.ndarray,
    df: float,
) -> np.ndarray:
    t_scale = standard_deviations * math.sqrt((df - 2.0) / df)
    left = stats.t.cdf((-threshold - means) / t_scale, df=df)
    right = stats.t.sf((threshold - means) / t_scale, df=df)
    return left + right


def elliptical_student_t_pmf(
    threshold: float,
    means: np.ndarray,
    standard_deviations: np.ndarray,
    df: float,
    quadrature_order: int,
) -> np.ndarray:
    shape = df / 2.0
    nodes, weights = special.roots_genlaguerre(quadrature_order, shape - 1.0)
    normalized_weights = weights / special.gamma(shape)
    chi_square = 2.0 * nodes
    conditional_scale = standard_deviations[None, :] * np.sqrt(
        (df - 2.0) / chi_square[:, None]
    )
    left = stats.norm.cdf(
        (-threshold - means[None, :]) / conditional_scale
    )
    right = stats.norm.sf(
        (threshold - means[None, :]) / conditional_scale
    )
    conditional_pmf = batched_poisson_binomial_pmf(left + right)
    return normalized_weights @ conditional_pmf


def cohort_predictions(
    cohort: str,
    coordinates: Sequence[ClassCoordinates],
    fit: StudentTFit,
    thresholds: Sequence[float],
    quadrature_order: int,
) -> list[dict[str, float | int | str]]:
    _, means, standard_deviations = standardized_marginals(coordinates)
    output: list[dict[str, float | int | str]] = []
    total_samples = sum(len(row.z) for row in coordinates)

    for threshold in thresholds:
        empirical_histograms: list[np.ndarray] = []
        t_independent_pmfs: list[np.ndarray] = []
        t_elliptical_pmfs: list[np.ndarray] = []
        empirical_marginal_independent_pmfs: list[np.ndarray] = []
        for row, mean, standard_deviation in zip(
            coordinates, means, standard_deviations, strict=True
        ):
            extreme = np.abs(row.z) > threshold
            empirical_histograms.append(
                np.bincount(extreme.sum(axis=1), minlength=TOP_K + 1)
            )
            empirical_marginal_independent_pmfs.append(
                poisson_binomial_pmf(extreme.mean(axis=0))
            )
            t_probabilities = student_t_marginal_tail(
                threshold, mean, standard_deviation, fit.df_mle
            )
            t_independent_pmfs.append(poisson_binomial_pmf(t_probabilities))
            t_elliptical_pmfs.append(
                elliptical_student_t_pmf(
                    threshold,
                    mean,
                    standard_deviation,
                    fit.df_mle,
                    quadrature_order,
                )
            )

        empirical_histogram = np.sum(empirical_histograms, axis=0)
        t_independent = np.mean(t_independent_pmfs, axis=0)
        t_elliptical = np.mean(t_elliptical_pmfs, axis=0)
        empirical_marginal_independent = np.mean(
            empirical_marginal_independent_pmfs, axis=0
        )
        gaussian_exact, gaussian_survival = theoretical_probabilities(threshold)

        for simultaneous in range(MIN_SIMULTANEOUS, TOP_K + 1):
            output.append(
                {
                    "cohort": cohort,
                    "weight": coordinates[0].weight,
                    "n_classes": len(coordinates),
                    "n_samples": total_samples,
                    "threshold": threshold,
                    "simultaneous_k": simultaneous,
                    "empirical_at_least_count": int(
                        empirical_histogram[simultaneous:].sum()
                    ),
                    "empirical_at_least_probability": float(
                        empirical_histogram[simultaneous:].sum() / total_samples
                    ),
                    "gaussian_iid_at_least_probability": float(
                        gaussian_survival[simultaneous]
                    ),
                    "student_t_independent_at_least_probability": float(
                        t_independent[simultaneous:].sum()
                    ),
                    "student_t_elliptical_at_least_probability": float(
                        t_elliptical[simultaneous:].sum()
                    ),
                    "empirical_marginal_independent_at_least_probability": float(
                        empirical_marginal_independent[simultaneous:].sum()
                    ),
                    "empirical_exact_probability": float(
                        empirical_histogram[simultaneous] / total_samples
                    ),
                    "gaussian_iid_exact_probability": float(
                        gaussian_exact[simultaneous]
                    ),
                    "student_t_independent_exact_probability": float(
                        t_independent[simultaneous]
                    ),
                    "student_t_elliptical_exact_probability": float(
                        t_elliptical[simultaneous]
                    ),
                    "empirical_marginal_independent_exact_probability": float(
                        empirical_marginal_independent[simultaneous]
                    ),
                    "student_t_df_mle": fit.df_mle,
                }
            )
    return output


def fit_rows(
    cohort: str,
    coordinates: Sequence[ClassCoordinates],
    fit: StudentTFit,
) -> list[dict[str, float | int | str]]:
    _, means, standard_deviations = standardized_marginals(coordinates)
    output: list[dict[str, float | int | str]] = []
    for threshold in THRESHOLDS:
        empirical_tail = np.mean(
            [np.mean(np.abs(row.z) > threshold) for row in coordinates]
        )
        fitted_tail = np.mean(
            [
                student_t_marginal_tail(
                    threshold, mean, standard_deviation, fit.df_mle
                ).mean()
                for mean, standard_deviation in zip(
                    means, standard_deviations, strict=True
                )
            ]
        )
        output.append(
            {
                "cohort": cohort,
                "weight": coordinates[0].weight,
                "n_classes": len(coordinates),
                "n_samples": sum(len(row.z) for row in coordinates),
                "n_coordinates": fit.n_coordinates,
                "student_t_df_mle": fit.df_mle,
                "standardized_excess_kurtosis": fit.pooled_excess_kurtosis,
                "student_t_df_from_kurtosis": fit.df_from_kurtosis,
                "mean_coordinate_location": float(np.mean(means)),
                "mean_coordinate_std": float(np.mean(standard_deviations)),
                "threshold": threshold,
                "empirical_marginal_tail_probability": float(empirical_tail),
                "fitted_student_t_marginal_tail_probability": float(fitted_tail),
            }
        )
    return output


def format_percent(probability: float) -> str:
    if probability == 0.0:
        return "0%"
    percentage = 100.0 * probability
    if percentage >= 1e-3:
        return f"{percentage:.4f}%"
    return f"{percentage:.3e}%"


def save_markdown(path: Path, table: pd.DataFrame, fits: pd.DataFrame) -> None:
    lines = [
        "# Heavy-tailed references for simultaneous top-10 extremes",
        "",
        "Student-t degrees of freedom are fitted using only componentwise "
        "standardized one-dimensional marginals.",
        "",
        "| cohort | df (MLE) | excess kurtosis | moment df |",
        "|---|---:|---:|---:|",
    ]
    for cohort, group in fits.groupby("cohort", sort=False):
        row = group.iloc[0]
        lines.append(
            f"| {cohort} | {row['student_t_df_mle']:.3f} | "
            f"{row['standardized_excess_kurtosis']:.3f} | "
            f"{row['student_t_df_from_kurtosis']:.3f} |"
        )

    for cohort in ("w1_all57", "w1_matched47", "w2_matched47"):
        cohort_table = table.loc[table["cohort"] == cohort]
        lines.extend(["", f"## {cohort}", ""])
        for threshold in THRESHOLDS:
            rows = cohort_table.loc[cohort_table["threshold"] == threshold].sort_values(
                "simultaneous_k"
            )
            lines.extend(
                [
                    f"### |z| > {threshold:g}",
                    "",
                    "| at least k | observed | Gaussian iid | fitted t independent | "
                    "fitted elliptical t | empirical marginals independent |",
                    "|---:|---:|---:|---:|---:|---:|",
                ]
            )
            for row in rows.itertuples(index=False):
                lines.append(
                    f"| {row.simultaneous_k} | "
                    f"{format_percent(row.empirical_at_least_probability)} | "
                    f"{format_percent(row.gaussian_iid_at_least_probability)} | "
                    f"{format_percent(row.student_t_independent_at_least_probability)} | "
                    f"{format_percent(row.student_t_elliptical_at_least_probability)} | "
                    f"{format_percent(row.empirical_marginal_independent_at_least_probability)} |"
                )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[table] {path}", flush=True)


def plot_summary(table: pd.DataFrame, output_stem: Path) -> None:
    cohorts = ("w1_all57", "w2_matched47")
    cohort_titles = {
        "w1_all57": "$w=1$: 57 classes, 570k samples",
        "w2_matched47": "$w=2$: 47 classes, 470k samples",
    }
    models = {
        "empirical_at_least_probability": ("observed", "#d62728", "o", "-"),
        "gaussian_iid_at_least_probability": (
            "Gaussian iid",
            "black",
            ".",
            "--",
        ),
        "student_t_independent_at_least_probability": (
            "fitted Student-t, independent",
            "#1f77b4",
            "s",
            "-",
        ),
        "student_t_elliptical_at_least_probability": (
            "fitted elliptical Student-t",
            "#9467bd",
            "^",
            "-.",
        ),
        "empirical_marginal_independent_at_least_probability": (
            "empirical marginals, independent",
            "#2ca02c",
            "x",
            ":",
        ),
    }
    figure, axes = plt.subplots(2, 2, figsize=(14.5, 10.0), sharex=True, sharey=True)
    for row_index, cohort in enumerate(cohorts):
        for column_index, threshold in enumerate(THRESHOLDS):
            axis = axes[row_index, column_index]
            rows = table.loc[
                (table["cohort"] == cohort) & (table["threshold"] == threshold)
            ].sort_values("simultaneous_k")
            for column, (label, color, marker, linestyle) in models.items():
                values = rows[column].to_numpy()
                if column == "empirical_at_least_probability":
                    n_samples = int(rows["n_samples"].iloc[0])
                    plotted = np.maximum(values, 0.5 / n_samples)
                else:
                    plotted = values
                axis.plot(
                    rows["simultaneous_k"],
                    plotted,
                    label=label,
                    color=color,
                    marker=marker,
                    linestyle=linestyle,
                    linewidth=1.7,
                    markersize=4.5,
                )
                if column == "empirical_at_least_probability":
                    zero = values == 0.0
                    if np.any(zero):
                        axis.scatter(
                            rows["simultaneous_k"].to_numpy()[zero],
                            plotted[zero],
                            marker="v",
                            s=40,
                            facecolors="none",
                            edgecolors=color,
                            linewidths=1.2,
                            zorder=5,
                        )
            axis.set_yscale("log")
            axis.set_xticks(range(MIN_SIMULTANEOUS, TOP_K + 1))
            axis.grid(alpha=0.2, which="both")
            axis.set_title(
                f"{cohort_titles[cohort]}; $|z_i|>{threshold:g}$",
                fontsize=10.5,
            )
            if row_index == len(cohorts) - 1:
                axis.set_xlabel(r"minimum simultaneous components $k$")
            if column_index == 0:
                axis.set_ylabel(r"$P(K_t\geq k)$")
    axes[0, 0].legend(fontsize=8.0, loc="lower left")
    figure.suptitle(
        "Heavy-tailed theoretical references for simultaneous final-image "
        "top-10 PCA extremes\n"
        "Student-t fits use one-dimensional marginals only; joint counts are "
        "held out from fitting",
        fontsize=13,
        y=0.99,
    )
    figure.text(
        0.5,
        0.008,
        "Open downward markers are zero observed events, displayed at 0.5/N "
        "only for the log scale.",
        ha="center",
        fontsize=8.5,
    )
    figure.tight_layout(rect=(0.0, 0.03, 1.0, 0.94))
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
    parser.add_argument("--output-table", type=Path, default=DEFAULT_OUTPUT_TABLE)
    parser.add_argument("--fit-table", type=Path, default=DEFAULT_FIT_TABLE)
    parser.add_argument("--markdown", type=Path, default=DEFAULT_MARKDOWN)
    parser.add_argument("--output-stem", type=Path, default=DEFAULT_OUTPUT_STEM)
    parser.add_argument("--expected-w1-classes", type=int, default=57)
    parser.add_argument("--expected-w2-classes", type=int, default=47)
    parser.add_argument("--expected-samples", type=int, default=10_000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--quadrature-order", type=int, default=160)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if min(
        args.expected_w1_classes,
        args.expected_w2_classes,
        args.expected_samples,
        args.batch_size,
        args.quadrature_order,
    ) < 1:
        raise ValueError("counts, batch size, and quadrature order must be positive")

    w1_all = load_w1_coordinates(
        args.w1_results.resolve(),
        args.expected_w1_classes,
        args.expected_samples,
    )
    w2 = load_w2_coordinates(
        args.data_root.resolve(),
        args.shared_basis_root.resolve(),
        args.w1_results.resolve() / "basis_cache",
        args.expected_w2_classes,
        args.expected_samples,
        args.batch_size,
    )
    w2_ids = {row.class_idx for row in w2}
    w1_matched = [row for row in w1_all if row.class_idx in w2_ids]
    if len(w1_matched) != len(w2):
        raise ValueError("matched class sets differ")

    cohorts = {
        "w1_all57": w1_all,
        "w1_matched47": w1_matched,
        "w2_matched47": w2,
    }
    fits: dict[str, StudentTFit] = {}
    prediction_rows: list[dict[str, float | int | str]] = []
    fit_table_rows: list[dict[str, float | int | str]] = []
    for cohort, coordinates in cohorts.items():
        standardized, _, _ = standardized_marginals(coordinates)
        fit = fit_unit_variance_student_t(cohort, standardized)
        fits[cohort] = fit
        prediction_rows.extend(
            cohort_predictions(
                cohort,
                coordinates,
                fit,
                THRESHOLDS,
                args.quadrature_order,
            )
        )
        fit_table_rows.extend(fit_rows(cohort, coordinates, fit))

    table = pd.DataFrame(prediction_rows)
    fit_table = pd.DataFrame(fit_table_rows)
    args.output_table.resolve().parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output_table.resolve(), index=False)
    fit_table.to_csv(args.fit_table.resolve(), index=False)
    print(f"[table] {args.output_table.resolve()}", flush=True)
    print(f"[table] {args.fit_table.resolve()}", flush=True)
    save_markdown(args.markdown.resolve(), table, fit_table)
    plot_summary(table, args.output_stem.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

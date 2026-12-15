#!/usr/bin/env python3
"""Test the strict version of the class-conditional terminal-ordering theorem.

For every within-class eigenmode pair with lambda_high > lambda_low, fit the
unconstrained absolute-H factorization on the other eight modes,

    dH_i/dtau = ell_c(tau) k_c(tau - tau_i),

and evaluate the strictness integral on the common observed support,

    Delta_strict = integral k_c(s)
        [ell_c(tau_low + s) - ell_c(tau_high + s)] ds.

When tau_high < tau_low, Delta_strict > 0 is the exact additional condition
that turns the theorem's non-strict endpoint ordering into a strict ordering.
The script also compares its sign with held-pair-out endpoint predictions and
with the observed terminal H and R^2 differences.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Callable, Iterable

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import Ridge

from analyze_absolute_h_factorization import (
    PRIMARY_ALPHA,
    class_geometry,
    prepare_data,
    timing_from_h50,
    training_arrays,
)


SCRIPT_DIR = Path('/path/to/workspace/Linear_CFG/edm/linearity_analysis/results_paper/scripts/source_snapshot/analyze_strict_terminal_ordering.py').parent
DEFAULT_RESULTS = SCRIPT_DIR / "results"
DEFAULT_OUTPUT = DEFAULT_RESULTS / "strict_terminal_ordering"
BOOTSTRAP_DRAWS = 5000
BOOTSTRAP_SEED = 20260905
INTEGRATION_POINTS = 801
SEED_BOOTSTRAP_DRAWS = 500
SEED_BOOTSTRAP_BATCH = 50


def write_csv(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    rows = list(rows)
    if not rows:
        raise ValueError(f"no rows for {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def trapezoid(y: np.ndarray, x: np.ndarray) -> float:
    return float(np.trapezoid(y, x))


def strict_integral(
    geometry: dict[str, Any],
    coefficient: np.ndarray,
    intercept: float,
    tau_high: float,
    tau_low: float,
    time_min: float,
    time_max: float,
) -> dict[str, float]:
    """Evaluate the theorem's weighted strictness integral on common support."""
    lower = max(time_min - tau_high, time_min - tau_low)
    upper = min(time_max - tau_high, time_max - tau_low)
    if not lower < upper:
        raise ValueError("empty common shifted-time support")
    s = np.linspace(lower, upper, INTEGRATION_POINTS)
    absolute_transform = geometry["absolute_transform"]
    kernel_transform = geometry["kernel_transform"]
    absolute_columns = geometry["absolute_basis"].shape[1]
    absolute_coefficient = coefficient[:absolute_columns]
    kernel_coefficient = coefficient[absolute_columns:]

    time_high = tau_high + s
    time_low = tau_low + s
    log_ell_high = (
        absolute_transform.transform(time_high[:, None]) @ absolute_coefficient
    )
    log_ell_low = (
        absolute_transform.transform(time_low[:, None]) @ absolute_coefficient
    )
    kernel_design = kernel_transform.transform(s[:, None])
    kernel = np.exp(kernel_design @ kernel_coefficient + intercept)
    ell_high = np.exp(log_ell_high)
    ell_low = np.exp(log_ell_low)
    difference = ell_low - ell_high

    h_high = trapezoid(kernel * ell_high, s)
    h_low = trapezoid(kernel * ell_low, s)
    delta = h_low - h_high
    absolute_delta = trapezoid(kernel * np.abs(difference), s)
    positive_delta = trapezoid(kernel * np.maximum(difference, 0.0), s)
    negative_delta = trapezoid(kernel * np.maximum(-difference, 0.0), s)
    kernel_mass = trapezoid(kernel, s)
    positive_support = trapezoid(kernel * (difference > 0.0), s) / kernel_mass
    return {
        "strict_integral": delta,
        "strict_integral_relative": delta / max(0.5 * (h_high + h_low), 1e-15),
        "strict_positive_contribution": positive_delta,
        "strict_negative_contribution": negative_delta,
        "strict_positive_share_of_absolute": positive_delta
        / max(absolute_delta, 1e-15),
        "k_weighted_positive_support_fraction": positive_support,
        "common_support_min": lower,
        "common_support_max": upper,
    }


def pairwise_analysis(prepared: dict[str, Any], alpha: float) -> list[dict[str, Any]]:
    data = prepared["data"]
    time = prepared["time"]
    interval_time = prepared["interval_time"]
    delta_time = prepared["delta_time"]
    h_all = prepared["h_monotone"]
    rates_all = prepared["rates"]
    h_final_all = prepared["h_final"]
    rows: list[dict[str, Any]] = []

    for class_position, class_idx in enumerate(data.class_ids):
        lam = data.eigenvalues[class_position]
        h_curve = h_all[class_position]
        rates = rates_all[class_position]
        h_final = h_final_all[class_position]
        r2_final = 1.0 / (1.0 + h_final)
        tau = timing_from_h50(time, h_curve)
        geometry = class_geometry(interval_time, tau)
        positive_rates = rates[rates > 0.0]
        rate_floor = float(np.median(positive_rates) * 1e-4)

        for first in range(lam.size - 1):
            for second in range(first + 1, lam.size):
                if lam[first] == lam[second]:
                    continue
                if lam[first] > lam[second]:
                    high, low = first, second
                else:
                    high, low = second, first
                train_modes = [
                    mode for mode in range(lam.size) if mode not in (high, low)
                ]
                designs, target, weight = training_arrays(
                    train_modes,
                    rates,
                    h_curve,
                    delta_time,
                    geometry,
                    rate_floor,
                )
                model = Ridge(alpha=alpha, fit_intercept=True).fit(
                    designs["factor"], target, sample_weight=weight
                )

                predicted_h: dict[int, float] = {}
                for mode in (high, low):
                    test_design = np.column_stack([
                        geometry["absolute_basis"],
                        geometry["kernel_basis"][mode],
                    ])
                    predicted_rate = np.exp(model.predict(test_design))
                    predicted_h[mode] = float(np.sum(predicted_rate * delta_time))

                integral = strict_integral(
                    geometry=geometry,
                    coefficient=np.asarray(model.coef_, dtype=np.float64),
                    intercept=float(model.intercept_),
                    tau_high=float(tau[high]),
                    tau_low=float(tau[low]),
                    time_min=float(interval_time.min()),
                    time_max=float(interval_time.max()),
                )
                predicted_delta_h = predicted_h[low] - predicted_h[high]
                predicted_delta_r2 = (
                    1.0 / (1.0 + predicted_h[high])
                    - 1.0 / (1.0 + predicted_h[low])
                )
                observed_delta_h = float(h_final[low] - h_final[high])
                observed_delta_r2 = float(r2_final[high] - r2_final[low])
                timing_ordered = bool(tau[high] < tau[low])
                rows.append({
                    "class_idx": int(class_idx),
                    "class_position": int(class_position),
                    "high_lambda_rank": int(high + 1),
                    "low_lambda_rank": int(low + 1),
                    "adjacent_rank_pair": bool(abs(high - low) == 1),
                    "lambda_high": float(lam[high]),
                    "lambda_low": float(lam[low]),
                    "log_lambda_ratio": float(np.log(lam[high] / lam[low])),
                    "tau_high": float(tau[high]),
                    "tau_low": float(tau[low]),
                    "tau_gap_low_minus_high": float(tau[low] - tau[high]),
                    "timing_ordered": timing_ordered,
                    **integral,
                    "strict_integral_positive": bool(
                        integral["strict_integral"] > 0.0
                    ),
                    "predicted_h_high": predicted_h[high],
                    "predicted_h_low": predicted_h[low],
                    "predicted_delta_h_low_minus_high": predicted_delta_h,
                    "predicted_delta_r2_high_minus_low": predicted_delta_r2,
                    "predicted_endpoint_strict": bool(predicted_delta_h > 0.0),
                    "observed_h_high": float(h_final[high]),
                    "observed_h_low": float(h_final[low]),
                    "observed_r2_high": float(r2_final[high]),
                    "observed_r2_low": float(r2_final[low]),
                    "observed_delta_h_low_minus_high": observed_delta_h,
                    "observed_delta_r2_high_minus_low": observed_delta_r2,
                    "observed_endpoint_strict": bool(observed_delta_h > 0.0),
                    "strict_integral_observed_sign_agreement": bool(
                        np.sign(integral["strict_integral"])
                        == np.sign(observed_delta_h)
                    ),
                    "predicted_observed_sign_agreement": bool(
                        np.sign(predicted_delta_h) == np.sign(observed_delta_h)
                    ),
                })
    return rows


def attach_seed_bootstrap_intervals(
    rows: list[dict[str, Any]],
    results_root: Path,
    draws: int = SEED_BOOTSTRAP_DRAWS,
) -> None:
    """Attach unadjusted paired-seed bootstrap intervals for observed Delta R^2."""
    grouped = {
        position: [row for row in rows if int(row["class_position"]) == position]
        for position in sorted({int(row["class_position"]) for row in rows})
    }
    for class_position, class_rows in grouped.items():
        class_idx = int(class_rows[0]["class_idx"])
        class_root = results_root / "_shared" / "per_class" / f"class_{class_idx:03d}"
        with np.load(class_root / "trajectory_coefficients.npz", allow_pickle=False) as payload:
            states = np.asarray(payload["state_coeff"], dtype=np.float64)
            sigma_initial = float(np.asarray(payload["sigma"], dtype=np.float64)[0])
        with np.load(class_root / "basis.npz", allow_pickle=False) as payload:
            mean_projection = np.asarray(payload["mean_projection"], dtype=np.float64)
        q = (states[:, 0, :] + mean_projection[None, :]) / sigma_initial
        endpoint = states[:, -1, :]
        sample_count, mode_count = q.shape
        boot_r2 = np.empty((draws, mode_count), dtype=np.float64)
        rng = np.random.default_rng(BOOTSTRAP_SEED + class_idx)
        for start in range(0, draws, SEED_BOOTSTRAP_BATCH):
            stop = min(start + SEED_BOOTSTRAP_BATCH, draws)
            index = rng.integers(0, sample_count, (stop - start, sample_count))
            qb = q[index]
            yb = endpoint[index]
            qb = qb - qb.mean(axis=1, keepdims=True)
            yb = yb - yb.mean(axis=1, keepdims=True)
            covariance = np.mean(qb * yb, axis=1)
            variance_q = np.mean(qb**2, axis=1)
            variance_y = np.mean(yb**2, axis=1)
            boot_r2[start:stop] = covariance**2 / np.maximum(
                variance_q * variance_y, 1e-30
            )
        for row in class_rows:
            high = int(row["high_lambda_rank"]) - 1
            low = int(row["low_lambda_rank"]) - 1
            difference = boot_r2[:, high] - boot_r2[:, low]
            lower = float(np.percentile(difference, 2.5))
            upper = float(np.percentile(difference, 97.5))
            row["observed_delta_r2_seed_bootstrap_p025"] = lower
            row["observed_delta_r2_seed_bootstrap_p975"] = upper
            row["observed_strict_unadjusted_95"] = bool(lower > 0.0)
            row["observed_reversed_unadjusted_95"] = bool(upper < 0.0)
            row["observed_order_inconclusive_unadjusted_95"] = bool(
                lower <= 0.0 <= upper
            )


def safe_correlation(
    x: np.ndarray, y: np.ndarray, method: str = "pearson"
) -> float:
    if x.size < 3 or np.std(x) == 0.0 or np.std(y) == 0.0:
        return float("nan")
    if method == "pearson":
        return float(pearsonr(x, y).statistic)
    return float(spearmanr(x, y).statistic)


def summarize_subset(rows: list[dict[str, Any]]) -> dict[str, float]:
    if not rows:
        return {}
    strict = np.asarray([row["strict_integral"] for row in rows])
    predicted = np.asarray([
        row["predicted_delta_h_low_minus_high"] for row in rows
    ])
    observed = np.asarray([
        row["observed_delta_h_low_minus_high"] for row in rows
    ])
    relative = np.asarray([row["strict_integral_relative"] for row in rows])
    return {
        "pairs": len(rows),
        "strict_integral_positive_fraction": float(np.mean(strict > 0.0)),
        "predicted_endpoint_strict_fraction": float(np.mean(predicted > 0.0)),
        "observed_endpoint_strict_fraction": float(np.mean(observed > 0.0)),
        "observed_strict_unadjusted_95_fraction": float(np.mean([
            row["observed_strict_unadjusted_95"] for row in rows
        ])),
        "observed_reversed_unadjusted_95_fraction": float(np.mean([
            row["observed_reversed_unadjusted_95"] for row in rows
        ])),
        "observed_order_inconclusive_unadjusted_95_fraction": float(np.mean([
            row["observed_order_inconclusive_unadjusted_95"] for row in rows
        ])),
        "strict_integral_observed_sign_agreement_fraction": float(np.mean(
            np.sign(strict) == np.sign(observed)
        )),
        "predicted_observed_sign_agreement_fraction": float(np.mean(
            np.sign(predicted) == np.sign(observed)
        )),
        "strict_integral_relative_mean": float(np.mean(relative)),
        "strict_integral_relative_median": float(np.median(relative)),
        "strict_vs_observed_delta_h_pearson": safe_correlation(strict, observed),
        "strict_vs_observed_delta_h_spearman": safe_correlation(
            strict, observed, method="spearman"
        ),
        "predicted_vs_observed_delta_h_pearson": safe_correlation(
            predicted, observed
        ),
        "predicted_vs_observed_delta_h_spearman": safe_correlation(
            predicted, observed, method="spearman"
        ),
    }


def class_summaries(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output = []
    for class_position in sorted({int(row["class_position"]) for row in rows}):
        class_rows = [
            row for row in rows if int(row["class_position"]) == class_position
        ]
        eligible = [row for row in class_rows if row["timing_ordered"]]
        adjacent = [row for row in eligible if row["adjacent_rank_pair"]]
        row: dict[str, Any] = {
            "class_idx": int(class_rows[0]["class_idx"]),
            "class_position": class_position,
            "all_pairs": len(class_rows),
            "timing_ordered_pairs": len(eligible),
            "timing_ordered_fraction": len(eligible) / len(class_rows),
        }
        for prefix, selected in (("eligible", eligible), ("adjacent", adjacent)):
            values = summarize_subset(selected)
            for key, value in values.items():
                row[f"{prefix}_{key}"] = value
        output.append(row)
    return output


def bootstrap_class_metric(
    class_rows: list[dict[str, Any]],
    key: str,
    draws: int = BOOTSTRAP_DRAWS,
) -> dict[str, float]:
    values = np.asarray([row[key] for row in class_rows], dtype=np.float64)
    values = values[np.isfinite(values)]
    rng = np.random.default_rng(BOOTSTRAP_SEED + sum(map(ord, key)))
    selected = rng.integers(0, values.size, (draws, values.size))
    boot = np.mean(values[selected], axis=1)
    return {
        "class_macro_mean": float(np.mean(values)),
        "class_cluster_bootstrap_p025": float(np.percentile(boot, 2.5)),
        "class_cluster_bootstrap_p975": float(np.percentile(boot, 97.5)),
        "classes": int(values.size),
    }


def clustered_correlation_bootstrap(
    rows: list[dict[str, Any]],
    x_key: str,
    y_key: str,
    draws: int = 2000,
) -> dict[str, float]:
    positions = sorted({int(row["class_position"]) for row in rows})
    grouped = {
        position: [row for row in rows if int(row["class_position"]) == position]
        for position in positions
    }
    x = np.asarray([row[x_key] for row in rows], dtype=np.float64)
    y = np.asarray([row[y_key] for row in rows], dtype=np.float64)
    rng = np.random.default_rng(BOOTSTRAP_SEED + 911)
    pearson = np.empty(draws)
    spearman = np.empty(draws)
    for draw in range(draws):
        chosen = rng.integers(0, len(positions), len(positions))
        sampled = [item for index in chosen for item in grouped[positions[index]]]
        bx = np.asarray([row[x_key] for row in sampled], dtype=np.float64)
        by = np.asarray([row[y_key] for row in sampled], dtype=np.float64)
        pearson[draw] = safe_correlation(bx, by)
        spearman[draw] = safe_correlation(bx, by, method="spearman")
    return {
        "pearson": safe_correlation(x, y),
        "pearson_class_cluster_bootstrap_p025": float(np.nanpercentile(pearson, 2.5)),
        "pearson_class_cluster_bootstrap_p975": float(np.nanpercentile(pearson, 97.5)),
        "spearman": safe_correlation(x, y, method="spearman"),
        "spearman_class_cluster_bootstrap_p025": float(np.nanpercentile(spearman, 2.5)),
        "spearman_class_cluster_bootstrap_p975": float(np.nanpercentile(spearman, 97.5)),
    }


def plot_results(rows: list[dict[str, Any]], class_rows: list[dict[str, Any]], path: Path) -> None:
    eligible = [row for row in rows if row["timing_ordered"]]
    strict = np.asarray([row["strict_integral"] for row in eligible])
    observed = np.asarray([
        row["observed_delta_h_low_minus_high"] for row in eligible
    ])
    predicted = np.asarray([
        row["predicted_delta_h_low_minus_high"] for row in eligible
    ])
    rank_gap = np.asarray([
        row["low_lambda_rank"] - row["high_lambda_rank"] for row in eligible
    ])

    fig, axes = plt.subplots(1, 3, figsize=(17.4, 5.2), constrained_layout=True)
    scatter = axes[0].scatter(
        strict,
        observed,
        c=rank_gap,
        cmap="viridis",
        s=14,
        alpha=0.38,
    )
    axes[0].axvline(0.0, color="black", linewidth=1)
    axes[0].axhline(0.0, color="black", linewidth=1)
    axes[0].set_xlabel(r"held-pair-out strictness integral $\widehat{\Delta}_{H}$")
    axes[0].set_ylabel(r"observed $H_{low,f}-H_{high,f}$")
    axes[0].set_title("Strict condition versus observed endpoint order")
    fig.colorbar(scatter, ax=axes[0], label="rank separation")

    axes[1].scatter(predicted, observed, s=14, alpha=0.38, color="#277da1")
    axes[1].axvline(0.0, color="black", linewidth=1)
    axes[1].axhline(0.0, color="black", linewidth=1)
    axes[1].set_xlabel(r"held-pair-out predicted $\Delta H_f$")
    axes[1].set_ylabel(r"observed $\Delta H_f$")
    axes[1].set_title("Endpoint magnitude comparison")

    metrics = [
        "eligible_strict_integral_positive_fraction",
        "eligible_predicted_endpoint_strict_fraction",
        "eligible_observed_endpoint_strict_fraction",
        "eligible_observed_strict_unadjusted_95_fraction",
        "eligible_strict_integral_observed_sign_agreement_fraction",
    ]
    labels = [
        "strict\nintegral > 0",
        "predicted\norder",
        "observed\norder",
        "observed > 0\n95% interval",
        "strict/observed\nsign match",
    ]
    means = [np.mean([row[key] for row in class_rows]) for key in metrics]
    intervals = [bootstrap_class_metric(class_rows, key) for key in metrics]
    errors = np.asarray([
        [means[index] - item["class_cluster_bootstrap_p025"] for index, item in enumerate(intervals)],
        [item["class_cluster_bootstrap_p975"] - means[index] for index, item in enumerate(intervals)],
    ])
    axes[2].bar(
        labels,
        means,
        color=["#2a9d8f", "#457b9d", "#e9c46a", "#f4a261", "#e76f51"],
    )
    axes[2].errorbar(np.arange(len(means)), means, yerr=errors, fmt="none", color="black", capsize=4)
    axes[2].axhline(0.5, color="black", linestyle="--", linewidth=1)
    axes[2].set_ylim(0.0, 1.03)
    axes[2].set_ylabel("class-macro fraction (95% class bootstrap CI)")
    axes[2].set_title("Pairwise strict-order diagnostics")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description=__doc__,
    )
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--alpha", type=float, default=PRIMARY_ALPHA)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_root = args.output_root.resolve()
    prepared = prepare_data(args.results_root.resolve())
    rows = pairwise_analysis(prepared, alpha=args.alpha)
    attach_seed_bootstrap_intervals(rows, args.results_root.resolve())
    class_rows = class_summaries(rows)
    eligible = [row for row in rows if row["timing_ordered"]]
    adjacent_eligible = [
        row for row in eligible if row["adjacent_rank_pair"]
    ]

    table_root = output_root / "tables"
    figure_root = output_root / "figures"
    write_csv(table_root / "pairwise_strictness.csv", rows)
    write_csv(table_root / "class_summary.csv", class_rows)
    plot_results(rows, class_rows, figure_root / "strict_terminal_ordering.png")

    bootstrap_keys = [
        "timing_ordered_fraction",
        "eligible_strict_integral_positive_fraction",
        "eligible_predicted_endpoint_strict_fraction",
        "eligible_observed_endpoint_strict_fraction",
        "eligible_observed_strict_unadjusted_95_fraction",
        "eligible_observed_reversed_unadjusted_95_fraction",
        "eligible_observed_order_inconclusive_unadjusted_95_fraction",
        "eligible_strict_integral_observed_sign_agreement_fraction",
        "eligible_predicted_observed_sign_agreement_fraction",
        "eligible_strict_integral_relative_mean",
        "adjacent_strict_integral_positive_fraction",
        "adjacent_observed_endpoint_strict_fraction",
    ]
    bootstrap = {
        key: bootstrap_class_metric(class_rows, key) for key in bootstrap_keys
    }
    correlation = clustered_correlation_bootstrap(
        eligible,
        "strict_integral",
        "observed_delta_h_low_minus_high",
    )
    endpoint_correlation = clustered_correlation_bootstrap(
        eligible,
        "predicted_delta_h_low_minus_high",
        "observed_delta_h_low_minus_high",
    )
    strict_ci = bootstrap["eligible_strict_integral_relative_mean"]
    strict_supported = strict_ci["class_cluster_bootstrap_p025"] > 0.0

    data = prepared["data"]
    summary = {
        "hypothesis": {
            "non_strict_theorem": (
                "Under A1-A3, lambda_high > lambda_low implies "
                "R2_high,f >= R2_low,f within a fixed class."
            ),
            "strict_additional_condition": (
                "Integral k_c(s)[ell_c(tau_low+s)-ell_c(tau_high+s)] ds > 0."
            ),
            "scope": "within-class mode pairs only",
        },
        "dataset": {
            "classes": int(data.class_ids.size),
            "modes_per_class": int(data.eigenvalues.shape[1]),
            "pairs_per_class": int(data.eigenvalues.shape[1] * (data.eigenvalues.shape[1] - 1) // 2),
            "total_pairs": len(rows),
            "timing_ordered_pairs": len(eligible),
            "adjacent_timing_ordered_pairs": len(adjacent_eligible),
            "seeds_per_class": int(data.seeds.size),
        },
        "design": {
            "transition_location": "50% crossing of monotone normalized H progress",
            "factorization_fit": (
                "For each target pair, fit the unconstrained class-specific factorization "
                "on the other eight modes."
            ),
            "strict_integral_support": (
                "common shifted-time support for which tau_high+s and tau_low+s are both observed"
            ),
            "endpoint_comparison": "held-pair-out prediction versus observed terminal H and R2",
            "uncertainty": "class-cluster bootstrap over 100 classes",
            "pairwise_endpoint_uncertainty": (
                "500-draw paired-seed percentile bootstrap; individual 95% intervals "
                "are unadjusted for the 4,500 pairwise comparisons"
            ),
            "alpha": float(args.alpha),
        },
        "all_pairs": summarize_subset(rows),
        "timing_ordered_pairs": summarize_subset(eligible),
        "adjacent_timing_ordered_pairs": summarize_subset(adjacent_eligible),
        "class_macro_bootstrap": bootstrap,
        "strict_integral_observed_delta_correlation": correlation,
        "held_pair_out_endpoint_delta_correlation": endpoint_correlation,
        "verdict": {
            "positive_weighted_strictness_supported_at_class_population_level": strict_supported,
            "mathematical_strict_inequality_proved_by_experiment": False,
            "interpretation": (
                "The held-pair-out estimates provide class-population evidence for a "
                "positive k-weighted increase of ell between ordered transition locations. "
                "Finite-sample observational evidence cannot prove strict positivity for "
                "every class and mode pair."
            ),
        },
    }
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[summary] {output_root / 'summary.json'}")
    print(json.dumps(summary["dataset"], indent=2))
    print(json.dumps(summary["class_macro_bootstrap"], indent=2))
    print(json.dumps(summary["verdict"], indent=2))


if __name__ == "__main__":
    main()

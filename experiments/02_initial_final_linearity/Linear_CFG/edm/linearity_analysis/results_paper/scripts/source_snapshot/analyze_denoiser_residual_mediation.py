#!/usr/bin/env python3
"""Test whether mode-dependent denoiser nonlinearity explains residual H loss.

The baseline model is the class-specific, mode-held-out factorization

    dH_c,i/dtau = ell_c(tau) k_c(tau - tau_c,i).

The augmented model adds a measured local denoiser nonlinearity covariate.  Its
primary definition is log(1 - local affine R^2), where local affine R^2 is the
pair-axis squared correlation between

    u_i^T D(alpha x_1 + beta x_2)

and

    u_i^T [alpha D(x_1) + beta D(x_2)].

Every endpoint prediction leaves the target mode out.  The primary audit also
cross-fits samples: H is measured on one half of the 1024 seeds and denoiser
linearity on the disjoint half, then the roles are reversed.  This prevents
shared finite-sample noise from manufacturing mediation.
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import Ridge

from analyze_absolute_h_factorization import (
    PRIMARY_ALPHA,
    class_geometry,
    fixed_effect_slope,
    prepare_data,
    timing_from_h50,
    training_arrays,
)
from analyze_logsnr_collapse import TrajectoryMetrics, squared_correlation_to_initial
from denoiser_linearity_common import projected_linearity_metrics


SCRIPT_DIR = Path('/path/to/workspace/Linear_CFG/edm/linearity_analysis/results_paper/scripts/source_snapshot/analyze_denoiser_residual_mediation.py').parent
DEFAULT_RESULTS = SCRIPT_DIR / "results"
DEFAULT_OUTPUT = DEFAULT_RESULTS / "denoiser_residual_mediation"
FEATURES = (
    "affine_error",
    "affine_early_half",
    "affine_late_half",
    "affine_mode_mean",
    "affine_time_reversed",
    "raw_nmse",
    "cosine_error",
    "log_lambda",
)
EPS = 1e-8


@dataclass(frozen=True)
class FoldData:
    name: str
    prepared: dict[str, Any]
    denoiser_metrics: dict[str, np.ndarray]


def write_csv(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    rows = list(rows)
    if not rows:
        raise ValueError(f"no rows for {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def prepared_from_metrics(data: TrajectoryMetrics) -> dict[str, Any]:
    positive_sigma = data.sigmas[:-1]
    time = np.log(positive_sigma[0] / positive_sigma)
    interval_time = 0.5 * (time[:-1] + time[1:])
    delta_time = np.diff(time)
    r2_positive = data.r2[:, :-1, :]
    h_raw = (1.0 - r2_positive) / r2_positive
    h_monotone = np.maximum.accumulate(h_raw, axis=1)
    rates = np.transpose(
        np.diff(h_monotone, axis=1) / delta_time[None, :, None],
        (0, 2, 1),
    )
    h_final = (1.0 - data.r2[:, -1, :]) / data.r2[:, -1, :]
    return {
        "data": data,
        "time": time,
        "interval_time": interval_time,
        "delta_time": delta_time,
        "h_raw": h_raw,
        "h_monotone": h_monotone,
        "rates": rates,
        "h_final": h_final,
    }


def load_h_half(results_root: Path, half: int) -> dict[str, Any]:
    paths = sorted((results_root / "_shared" / "per_class").glob(
        "class_*/trajectory_coefficients.npz"
    ))
    if not paths:
        raise FileNotFoundError("no cached trajectories")
    class_ids: list[int] = []
    eigenvalues: list[np.ndarray] = []
    r2_values: list[np.ndarray] = []
    reference_seeds: np.ndarray | None = None
    reference_sigmas: np.ndarray | None = None

    for path in paths:
        class_idx = int(path.parent.name.split("_")[1])
        with np.load(path, allow_pickle=False) as payload:
            seeds = payload["seed"].astype(np.int64)
            sigmas = payload["sigma"].astype(np.float64)
            states = payload["state_coeff"].astype(np.float64)
        with np.load(path.parent / "basis.npz", allow_pickle=False) as basis:
            lam = basis["eigenvalues"].astype(np.float64)
            mean_projection = basis["mean_projection"].astype(np.float64)
        split = seeds.size // 2
        selection = slice(0, split) if half == 0 else slice(split, seeds.size)
        selected_seeds = seeds[selection]
        selected_states = states[selection]
        q = (selected_states[:, 0, :] + mean_projection[None, :]) / sigmas[0]
        r2 = squared_correlation_to_initial(q, selected_states)
        if reference_seeds is None:
            reference_seeds = selected_seeds
            reference_sigmas = sigmas
        elif not (
            np.array_equal(reference_seeds, selected_seeds)
            and np.array_equal(reference_sigmas, sigmas)
        ):
            raise ValueError("split seeds or sigma schedule differ across classes")
        class_ids.append(class_idx)
        eigenvalues.append(lam)
        r2_values.append(r2)

    r2_array = np.stack(r2_values)
    final_loss = 1.0 - r2_array[:, -1:, :]
    progress = np.maximum.accumulate(
        np.clip((1.0 - r2_array) / final_loss, 0.0, 1.0), axis=1
    )
    progress[:, 0, :] = 0.0
    data = TrajectoryMetrics(
        class_ids=np.asarray(class_ids, dtype=np.int64),
        seeds=np.asarray(reference_seeds, dtype=np.int64),
        sigmas=np.asarray(reference_sigmas, dtype=np.float64),
        eigenvalues=np.stack(eigenvalues),
        r2=r2_array,
        progress=progress,
    )
    return prepared_from_metrics(data)


def load_denoiser_metrics(
    results_root: Path,
    class_ids: np.ndarray,
    pair_half: int | None,
) -> dict[str, np.ndarray]:
    collected: dict[str, list[np.ndarray]] = {}
    for class_idx in class_ids:
        class_root = (
            results_root
            / "denoiser_linearity"
            / "per_class"
            / f"class_{int(class_idx):03d}"
        )
        if pair_half is None:
            with np.load(class_root / "metrics.npz", allow_pickle=False) as payload:
                metrics = {key: payload[key].astype(np.float64) for key in payload.files}
        else:
            with np.load(
                class_root / "pair_coefficients.npz", allow_pickle=False
            ) as payload:
                pair_count = payload["seed_x1"].size
                split = pair_count // 2
                selection = slice(0, split) if pair_half == 0 else slice(split, pair_count)
                metrics = projected_linearity_metrics(
                    payload["denoised_mixed_coeff"][selection],
                    payload["denoised_linear_combo_coeff"][selection],
                    payload["full_pair_cosine"][selection],
                    payload["full_pair_nmse"][selection],
                )
        for key in ("projected_pearson_r2", "projected_nmse", "projected_cosine"):
            collected.setdefault(key, []).append(np.asarray(metrics[key], dtype=np.float64))
    return {key: np.stack(values) for key, values in collected.items()}


def feature_values(
    metrics: dict[str, np.ndarray],
    class_position: int,
    feature: str,
    interval_count: int,
) -> np.ndarray:
    """Return [mode, interval] covariates; interval uses its left denoiser state."""
    if feature in (
        "affine_error",
        "affine_early_half",
        "affine_late_half",
        "affine_mode_mean",
        "affine_time_reversed",
    ):
        raw = 1.0 - metrics["projected_pearson_r2"][class_position]
        values = np.log(np.maximum(raw, EPS))
    elif feature == "raw_nmse":
        raw = metrics["projected_nmse"][class_position]
        values = np.log(np.maximum(raw, EPS))
    elif feature == "cosine_error":
        cosine = metrics["projected_cosine"][class_position]
        values = np.log(np.maximum(1.0 - cosine**2, EPS))
    else:
        raise ValueError(feature)
    values = values[:interval_count].T
    if feature == "affine_mode_mean":
        values = np.repeat(values.mean(axis=1, keepdims=True), interval_count, axis=1)
    elif feature == "affine_time_reversed":
        values = values[:, ::-1]
    elif feature in ("affine_early_half", "affine_late_half"):
        split = (interval_count + 1) // 2
        if feature == "affine_early_half":
            values[:, split:] = 0.0
        else:
            values[:, :split] = 0.0
    return values


def run_mode_cv(
    fold: FoldData,
    features: tuple[str, ...] = FEATURES,
    alpha: float = PRIMARY_ALPHA,
) -> list[dict[str, Any]]:
    prepared = fold.prepared
    data = prepared["data"]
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
        tau = timing_from_h50(prepared["time"], h_curve)
        geometry = class_geometry(interval_time, tau)
        positive_rates = rates[rates > 0.0]
        rate_floor = float(np.median(positive_rates) * 1e-4)
        covariates = {
            feature: (
                np.repeat(np.log(lam)[:, None], interval_time.size, axis=1)
                if feature == "log_lambda"
                else feature_values(
                    fold.denoiser_metrics,
                    class_position,
                    feature,
                    interval_time.size,
                )
            )
            for feature in features
        }

        for held_out in range(lam.size):
            train_modes = [mode for mode in range(lam.size) if mode != held_out]
            designs, target, weight = training_arrays(
                train_modes,
                rates,
                h_curve,
                delta_time,
                geometry,
                rate_floor,
            )
            base_model = Ridge(alpha=alpha, fit_intercept=True).fit(
                designs["factor"], target, sample_weight=weight
            )
            base_test = np.column_stack([
                geometry["absolute_basis"], geometry["kernel_basis"][held_out]
            ])
            predictions: dict[str, np.ndarray] = {
                "baseline": np.exp(base_model.predict(base_test))
            }
            coefficients: dict[str, float] = {}

            for feature, raw_covariate in covariates.items():
                # Remove the across-mode mean at every absolute time.  This makes
                # the covariate a mode-specific deviation rather than a duplicate
                # of ell_c(tau), and all centering uses training modes only.
                if feature == "log_lambda":
                    center = np.full(
                        interval_time.size, np.mean(raw_covariate[train_modes])
                    )
                else:
                    center = np.mean(raw_covariate[train_modes], axis=0)
                centered = raw_covariate - center[None, :]
                scale = float(np.std(centered[train_modes]))
                standardized = centered / max(scale, 1e-12)
                train_feature = np.concatenate([
                    standardized[mode] for mode in train_modes
                ])
                train_design = np.column_stack([
                    designs["factor"], train_feature
                ])
                model = Ridge(alpha=alpha, fit_intercept=True).fit(
                    train_design, target, sample_weight=weight
                )
                test_design = np.column_stack([
                    base_test, standardized[held_out]
                ])
                predictions[feature] = np.exp(model.predict(test_design))
                coefficients[feature] = float(model.coef_[-1] / max(scale, 1e-12))

            observed_rate = rates[held_out]
            observed_curve = h_curve[:, held_out]
            observed_final = float(h_final_all[class_position, held_out])
            observed_increment = observed_rate * delta_time
            test_weight = (
                0.05
                + 0.95
                * observed_increment
                / max(observed_curve[-1], 1e-15)
                * delta_time.size
            )
            observed_log_rate = np.log(np.maximum(observed_rate, rate_floor))
            row: dict[str, Any] = {
                "fold": fold.name,
                "class_idx": int(class_idx),
                "class_position": int(class_position),
                "rank": held_out + 1,
                "lambda": float(lam[held_out]),
                "log_lambda": float(np.log(lam[held_out])),
                "tau": float(tau[held_out]),
                "observed_h_final": observed_final,
            }
            for model_name, predicted_rate in predictions.items():
                predicted_curve = np.r_[
                    0.0, np.cumsum(predicted_rate * delta_time)
                ]
                predicted_final = float(predicted_curve[-1])
                row[f"{model_name}_h_final"] = predicted_final
                row[f"{model_name}_endpoint_relative_error"] = float(
                    abs(predicted_final - observed_final) / observed_final
                )
                row[f"{model_name}_trajectory_nrmse"] = float(
                    np.sqrt(np.mean((predicted_curve - observed_curve) ** 2))
                    / observed_final
                )
                row[f"{model_name}_weighted_log_rate_rmse"] = float(
                    np.sqrt(
                        np.sum(
                            test_weight
                            * (np.log(predicted_rate) - observed_log_rate) ** 2
                        )
                        / np.sum(test_weight)
                    )
                )
                if model_name in coefficients:
                    row[f"{model_name}_coefficient"] = coefficients[model_name]
            rows.append(row)
        if (class_position + 1) % 20 == 0:
            print(
                f"[{fold.name}] classes {class_position + 1}/{data.class_ids.size}",
                flush=True,
            )
    return rows


def grouped_arrays(
    rows: list[dict[str, Any]], model: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    groups = np.asarray([
        f"{row['fold']}:{row['class_idx']}" for row in rows
    ])
    unique = np.unique(groups)
    mode_count = sum(groups == unique[0])
    x = np.vstack([
        [float(row["log_lambda"]) for row in rows if group == f"{row['fold']}:{row['class_idx']}"]
        for group in unique
    ])
    observed = np.vstack([
        [float(row["observed_h_final"]) for row in rows if group == f"{row['fold']}:{row['class_idx']}"]
        for group in unique
    ])
    predicted = np.vstack([
        [float(row[f"{model}_h_final"]) for row in rows if group == f"{row['fold']}:{row['class_idx']}"]
        for group in unique
    ])
    if x.shape[1] != mode_count:
        raise ValueError("inconsistent mode count")
    class_ids = np.asarray([int(group.split(":")[1]) for group in unique])
    return x, observed, predicted, class_ids


def model_summary(rows: list[dict[str, Any]], model: str) -> dict[str, float]:
    x, observed, predicted, _ = grouped_arrays(rows, model)
    residual = np.log(observed) - np.log(predicted)
    class_correlations = [
        np.corrcoef(observed[index], predicted[index])[0, 1]
        for index in range(observed.shape[0])
    ]
    relative_error = np.asarray([
        row[f"{model}_endpoint_relative_error"] for row in rows
    ])
    output = {
        "global_endpoint_correlation": float(np.corrcoef(
            observed.ravel(), predicted.ravel()
        )[0, 1]),
        "within_group_endpoint_correlation_median": float(
            np.nanmedian(class_correlations)
        ),
        "endpoint_relative_error_median": float(np.median(relative_error)),
        "trajectory_nrmse_median": float(np.median([
            row[f"{model}_trajectory_nrmse"] for row in rows
        ])),
        "weighted_log_rate_rmse_median": float(np.median([
            row[f"{model}_weighted_log_rate_rmse"] for row in rows
        ])),
        "residual_fixed_effect_slope": fixed_effect_slope(x, residual),
        "residual_class_demeaned_correlation": float(np.corrcoef(
            (x - x.mean(axis=1, keepdims=True)).ravel(),
            (residual - residual.mean(axis=1, keepdims=True)).ravel(),
        )[0, 1]),
    }
    coefficient_key = f"{model}_coefficient"
    if coefficient_key in rows[0]:
        coefficient = np.asarray([row[coefficient_key] for row in rows])
        output.update({
            "coefficient_median": float(np.median(coefficient)),
            "positive_coefficient_fraction": float(np.mean(coefficient > 0.0)),
        })
    return output


def mediation_summary(rows: list[dict[str, Any]]) -> dict[str, float]:
    x, observed, baseline, _ = grouped_arrays(rows, "baseline")
    _, _, augmented, _ = grouped_arrays(rows, "affine_error")
    total = fixed_effect_slope(x, np.log(observed))
    baseline_residual = fixed_effect_slope(x, np.log(observed) - np.log(baseline))
    augmented_residual = fixed_effect_slope(x, np.log(observed) - np.log(augmented))
    return {
        "total_fixed_effect_slope": total,
        "baseline_residual_slope": baseline_residual,
        "augmented_residual_slope": augmented_residual,
        "baseline_total_explained_fraction": float(1.0 - baseline_residual / total),
        "augmented_total_explained_fraction": float(1.0 - augmented_residual / total),
        "fraction_of_previous_residual_explained": float(
            1.0 - augmented_residual / baseline_residual
        ),
    }


def bootstrap_mediation(
    rows: list[dict[str, Any]], draws: int = 4000
) -> dict[str, float]:
    x, observed, baseline, group_class = grouped_arrays(rows, "baseline")
    _, _, augmented, _ = grouped_arrays(rows, "affine_error")
    classes = np.unique(group_class)
    positions = {item: np.flatnonzero(group_class == item) for item in classes}
    rng = np.random.default_rng(20260905)
    output = {
        "baseline_residual": np.empty(draws),
        "augmented_residual": np.empty(draws),
        "previous_residual_explained": np.empty(draws),
        "augmented_total_explained": np.empty(draws),
    }
    for draw in range(draws):
        sampled = rng.choice(classes, size=classes.size, replace=True)
        selected = np.concatenate([positions[item] for item in sampled])
        sx = x[selected]
        sy = np.log(observed[selected])
        total = fixed_effect_slope(sx, sy)
        base = fixed_effect_slope(sx, sy - np.log(baseline[selected]))
        aug = fixed_effect_slope(sx, sy - np.log(augmented[selected]))
        output["baseline_residual"][draw] = base
        output["augmented_residual"][draw] = aug
        output["previous_residual_explained"][draw] = 1.0 - aug / base
        output["augmented_total_explained"][draw] = 1.0 - aug / total
    summary: dict[str, float] = {"draws": draws}
    for key, values in output.items():
        summary[f"{key}_p025"] = float(np.percentile(values, 2.5))
        summary[f"{key}_p975"] = float(np.percentile(values, 97.5))
    return summary


def bootstrap_predictive_deltas(
    rows: list[dict[str, Any]], draws: int = 4000
) -> dict[str, Any]:
    class_ids = np.asarray([int(row["class_idx"]) for row in rows])
    classes = np.unique(class_ids)
    positions = {item: np.flatnonzero(class_ids == item) for item in classes}
    comparisons = (
        ("affine_vs_baseline", "affine_error", "baseline"),
        ("affine_vs_mode_mean", "affine_error", "affine_mode_mean"),
        ("affine_vs_time_reversed", "affine_error", "affine_time_reversed"),
        ("affine_vs_early_half", "affine_error", "affine_early_half"),
        ("affine_vs_late_half", "affine_error", "affine_late_half"),
        ("early_half_vs_baseline", "affine_early_half", "baseline"),
        ("late_half_vs_baseline", "affine_late_half", "baseline"),
        ("affine_vs_log_lambda", "affine_error", "log_lambda"),
    )
    rng = np.random.default_rng(20260906)
    output: dict[str, Any] = {"draws": draws, "comparisons": {}}
    for label, candidate, reference in comparisons:
        result: dict[str, float] = {}
        for metric in ("endpoint_relative_error", "trajectory_nrmse"):
            candidate_values = np.asarray([
                row[f"{candidate}_{metric}"] for row in rows
            ])
            reference_values = np.asarray([
                row[f"{reference}_{metric}"] for row in rows
            ])
            delta = np.empty(draws)
            for draw in range(draws):
                sampled = rng.choice(classes, size=classes.size, replace=True)
                selected = np.concatenate([positions[item] for item in sampled])
                delta[draw] = (
                    np.median(candidate_values[selected])
                    - np.median(reference_values[selected])
                )
            result[f"{metric}_median_delta"] = float(
                np.median(candidate_values) - np.median(reference_values)
            )
            result[f"{metric}_median_delta_p025"] = float(np.percentile(delta, 2.5))
            result[f"{metric}_median_delta_p975"] = float(np.percentile(delta, 97.5))
            result[f"{metric}_paired_improvement_fraction"] = float(np.mean(
                candidate_values < reference_values
            ))
        output["comparisons"][label] = result
    return output


def plot_results(
    full_rows: list[dict[str, Any]],
    crossfit_rows: list[dict[str, Any]],
    output: Path,
) -> None:
    summary = mediation_summary(crossfit_rows)
    x, observed, baseline, _ = grouped_arrays(crossfit_rows, "baseline")
    _, _, augmented, _ = grouped_arrays(crossfit_rows, "affine_error")
    xc = x - x.mean(axis=1, keepdims=True)
    base_residual = np.log(observed) - np.log(baseline)
    aug_residual = np.log(observed) - np.log(augmented)
    base_centered = base_residual - base_residual.mean(axis=1, keepdims=True)
    aug_centered = aug_residual - aug_residual.mean(axis=1, keepdims=True)
    xx = np.linspace(xc.min(), xc.max(), 100)

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 10), constrained_layout=True)
    axes[0, 0].scatter(xc, base_centered, s=9, alpha=0.18, color="#7b2cbf")
    axes[0, 0].plot(
        xx, summary["baseline_residual_slope"] * xx,
        color="#d1495b", linewidth=2.5,
    )
    axes[0, 0].axhline(0.0, color="black", linewidth=0.8)
    axes[0, 0].set_title(
        f"Timing-factor residual: slope={summary['baseline_residual_slope']:.3f}"
    )
    axes[0, 0].set_xlabel("within-class centered log lambda")
    axes[0, 0].set_ylabel("centered residual log H")

    axes[0, 1].scatter(xc, aug_centered, s=9, alpha=0.18, color="#238b8e")
    axes[0, 1].plot(
        xx, summary["augmented_residual_slope"] * xx,
        color="#d1495b", linewidth=2.5,
    )
    axes[0, 1].axhline(0.0, color="black", linewidth=0.8)
    axes[0, 1].set_title(
        "After local denoiser nonlinearity: "
        f"slope={summary['augmented_residual_slope']:.3f}"
    )
    axes[0, 1].set_xlabel("within-class centered log lambda")
    axes[0, 1].set_ylabel("centered residual log H")

    models = ["baseline", "affine_error", "raw_nmse", "cosine_error", "log_lambda"]
    labels = ["timing", "+ affine error", "+ raw NMSE", "+ cosine error", "+ log lambda"]
    endpoint = [[row[f"{model}_endpoint_relative_error"] for row in crossfit_rows]
                for model in models]
    axes[1, 0].boxplot(endpoint, tick_labels=labels, showfliers=False)
    axes[1, 0].tick_params(axis="x", rotation=18)
    axes[1, 0].set_ylabel("mode-held-out endpoint relative error")
    axes[1, 0].set_title("Disjoint-sample predictive validation")
    axes[1, 0].grid(axis="y", alpha=0.2)

    full_med = mediation_summary(full_rows)
    categories = ["timing path", "local nonlinearity", "remaining"]
    full_parts = [
        full_med["baseline_total_explained_fraction"],
        full_med["augmented_total_explained_fraction"]
        - full_med["baseline_total_explained_fraction"],
        1.0 - full_med["augmented_total_explained_fraction"],
    ]
    cross_parts = [
        summary["baseline_total_explained_fraction"],
        summary["augmented_total_explained_fraction"]
        - summary["baseline_total_explained_fraction"],
        1.0 - summary["augmented_total_explained_fraction"],
    ]
    bottom = np.zeros(2)
    colors = ["#457b9d", "#2a9d8f", "#e76f51"]
    for label, full_value, cross_value, color in zip(
        categories, full_parts, cross_parts, colors
    ):
        values = np.asarray([full_value, cross_value])
        axes[1, 1].bar(["full sample", "disjoint cross-fit"], values,
                       bottom=bottom, label=label, color=color)
        bottom += values
    axes[1, 1].set_ylim(0.0, max(1.02, float(bottom.max()) * 1.03))
    axes[1, 1].set_ylabel("fraction of total log-lambda slope")
    axes[1, 1].set_title("Descriptive slope decomposition")
    axes[1, 1].legend(fontsize=9)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description=__doc__,
    )
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    results_root = args.results_root.resolve()
    output_root = args.output_root.resolve()
    table_root = output_root / "tables"
    figure_root = output_root / "figures"
    table_root.mkdir(parents=True, exist_ok=True)
    figure_root.mkdir(parents=True, exist_ok=True)

    full_prepared = prepare_data(results_root)
    full_fold = FoldData(
        name="full",
        prepared=full_prepared,
        denoiser_metrics=load_denoiser_metrics(
            results_root, full_prepared["data"].class_ids, pair_half=None
        ),
    )
    full_rows = run_mode_cv(full_fold)
    write_csv(table_root / "full_sample_mode_heldout.csv", full_rows)

    crossfit_rows: list[dict[str, Any]] = []
    fold_specs = [
        ("h_first__d_second", 0, 1),
        ("h_second__d_first", 1, 0),
    ]
    for name, h_half, denoiser_half in fold_specs:
        prepared = load_h_half(results_root, h_half)
        fold = FoldData(
            name=name,
            prepared=prepared,
            denoiser_metrics=load_denoiser_metrics(
                results_root, prepared["data"].class_ids, pair_half=denoiser_half
            ),
        )
        crossfit_rows.extend(run_mode_cv(fold))
    write_csv(table_root / "disjoint_crossfit_mode_heldout.csv", crossfit_rows)

    full_summary = {
        "models": {model: model_summary(full_rows, model) for model in (
            "baseline", "affine_error", "affine_early_half", "affine_late_half",
            "affine_mode_mean", "affine_time_reversed",
            "raw_nmse", "cosine_error", "log_lambda"
        )},
        "mediation": mediation_summary(full_rows),
        "class_bootstrap": bootstrap_mediation(full_rows),
        "predictive_bootstrap": bootstrap_predictive_deltas(full_rows),
    }
    crossfit_summary = {
        "models": {model: model_summary(crossfit_rows, model) for model in (
            "baseline", "affine_error", "affine_early_half", "affine_late_half",
            "affine_mode_mean", "affine_time_reversed",
            "raw_nmse", "cosine_error", "log_lambda"
        )},
        "mediation": mediation_summary(crossfit_rows),
        "class_bootstrap": bootstrap_mediation(crossfit_rows),
        "predictive_bootstrap": bootstrap_predictive_deltas(crossfit_rows),
    }
    interval = crossfit_summary["class_bootstrap"]
    augmented_interval_contains_zero = (
        interval["augmented_residual_p025"] <= 0.0
        <= interval["augmented_residual_p975"]
    )
    predictive_improvement = (
        crossfit_summary["models"]["affine_error"]["endpoint_relative_error_median"]
        < crossfit_summary["models"]["baseline"]["endpoint_relative_error_median"]
        and crossfit_summary["models"]["affine_error"]["trajectory_nrmse_median"]
        < crossfit_summary["models"]["baseline"]["trajectory_nrmse_median"]
    )
    summary = {
        "question": (
            "Does measured mode-dependent denoiser nonlinearity explain the "
            "lambda-aligned endpoint residual left by timing factorization?"
        ),
        "primary_feature": {
            "name": "log local affine nonlinearity",
            "formula": "log(max(1 - Corr^2(D(mix), mix(D)), 1e-8))",
            "reason": (
                "affine-invariant like endpoint R^2; centered across training modes "
                "at each absolute time"
            ),
        },
        "design": {
            "classes": int(full_prepared["data"].class_ids.size),
            "modes_per_class": int(full_prepared["data"].eigenvalues.shape[1]),
            "mode_validation": "leave one mode out within every class",
            "sample_validation": (
                "two-way cross-fit: H on 512 seeds and denoiser linearity on the "
                "disjoint 512 seeds"
            ),
            "baseline": "class-specific log-rate factorization with H50 timing",
            "augmented": "baseline + one contemporaneous mode-specific nonlinearity covariate",
            "controls": [
                "time-averaged affine error",
                "time-reversed affine error",
                "early-half-only and late-half-only affine error",
                "raw superposition NMSE",
                "cosine-direction error",
                "log lambda repeated over time",
            ],
        },
        "full_sample": full_summary,
        "disjoint_crossfit": crossfit_summary,
        "verdict": {
            "local_nonlinearity_predictively_improves_factorization": predictive_improvement,
            "complete_empirical_mediation_after_augmentation": augmented_interval_contains_zero,
            "interpretation": (
                "Mode-dependent denoiser nonlinearity explains a reproducible portion "
                "of the previous residual beyond timing, but a nonzero lambda-aligned "
                "residual remains under the disjoint-sample audit."
                if not augmented_interval_contains_zero
                else
                "After adding mode-dependent denoiser nonlinearity, the residual slope "
                "interval includes zero; this is compatible with complete empirical "
                "mediation, but is not an interventional causal proof."
            ),
        },
    }
    (output_root / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    plot_results(
        full_rows,
        crossfit_rows,
        figure_root / "denoiser_residual_mediation.png",
    )
    print(json.dumps(summary["verdict"], indent=2), flush=True)
    print(f"[summary] {output_root / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()

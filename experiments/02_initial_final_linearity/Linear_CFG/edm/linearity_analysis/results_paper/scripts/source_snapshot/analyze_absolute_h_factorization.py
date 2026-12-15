#!/usr/bin/env python3
"""Test class-specific absolute H generation and forcing-time ordering.

For a fixed class c, the structural hypothesis is

    d H_c,i(t) / dt = ell_c(t) k_c(t - tau_c,i),
    H = (1 - R^2) / R^2.

Each class receives its own ell_c and k_c.  Models are evaluated by leaving one
eigenmode out, fitting on the other nine modes, and predicting the held-out
mode's unnormalised H trajectory and endpoint.  A monotone I-spline version of
log ell_c tests whether later absolute time has non-decreasing forcing.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Iterable

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import BSpline
from scipy.optimize import lsq_linear
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.preprocessing import SplineTransformer

from analyze_logsnr_collapse import TrajectoryMetrics, discover_and_load


SCRIPT_DIR = Path('/path/to/workspace/Linear_CFG/edm/linearity_analysis/results_paper/scripts/source_snapshot/analyze_absolute_h_factorization.py').parent
DEFAULT_RESULTS = SCRIPT_DIR / "results"
DEFAULT_OUTPUT = SCRIPT_DIR / "results" / "absolute_h_factorization"
PRIMARY_ALPHA = 0.1
PRIMARY_TIMING = "h50"
PRIMARY_KAPPA = 0.4


def timing_from_h50(time: np.ndarray, h: np.ndarray) -> np.ndarray:
    """Scale-free 50% crossing of monotone H, one value per mode."""
    output = np.empty(h.shape[1], dtype=np.float64)
    for mode in range(h.shape[1]):
        progress = h[:, mode] / h[-1, mode]
        output[mode] = np.interp(0.5, progress, time)
    return output


def timing_from_lambda(lam: np.ndarray, kappa: float) -> np.ndarray:
    log_lam = np.log(lam)
    return -kappa * (log_lam - np.mean(log_lam))


def integrated_spline_basis(
    x: np.ndarray,
    x_min: float,
    x_max: float,
    degree: int = 2,
    internal_knots: int = 4,
) -> np.ndarray:
    """I-spline-like non-decreasing basis made from integrated B-splines."""
    interior = np.linspace(x_min, x_max, internal_knots + 2)[1:-1]
    knots = np.r_[
        np.repeat(x_min, degree + 1),
        interior,
        np.repeat(x_max, degree + 1),
    ]
    n_basis = knots.size - degree - 1
    clipped = np.clip(np.asarray(x, dtype=np.float64), x_min, x_max)
    columns = []
    for index in range(n_basis):
        coefficient = np.zeros(n_basis, dtype=np.float64)
        coefficient[index] = 1.0
        primitive = BSpline(knots, coefficient, degree).antiderivative()
        values = primitive(clipped) - primitive(x_min)
        total = float(primitive(x_max) - primitive(x_min))
        columns.append(values / total)
    return np.column_stack(columns)


def bounded_ridge(
    design: np.ndarray,
    target: np.ndarray,
    weight: np.ndarray,
    monotone_columns: int,
    alpha: float,
) -> np.ndarray:
    """Weighted ridge with nonnegative coefficients for I-spline columns."""
    x = np.column_stack([design, np.ones(design.shape[0])])
    sqrt_weight = np.sqrt(weight)
    lhs = x * sqrt_weight[:, None]
    rhs = target * sqrt_weight
    penalty = np.sqrt(alpha) * np.eye(x.shape[1])
    penalty[-1, -1] = 0.0
    lhs = np.vstack([lhs, penalty])
    rhs = np.r_[rhs, np.zeros(x.shape[1])]
    lower = np.r_[
        np.zeros(monotone_columns),
        np.full(x.shape[1] - monotone_columns, -np.inf),
    ]
    solution = lsq_linear(
        lhs,
        rhs,
        bounds=(lower, np.full(x.shape[1], np.inf)),
        lsmr_tol="auto",
    )
    if not solution.success:
        raise RuntimeError(solution.message)
    return solution.x


def write_csv(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    rows = list(rows)
    if not rows:
        raise ValueError(f"no rows for {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def prepare_data(results_root: Path, max_modes: int | None = None) -> dict[str, Any]:
    data = discover_and_load(results_root)
    if max_modes is not None:
        if max_modes < 2:
            raise ValueError("max_modes must be at least 2")
        if max_modes > data.eigenvalues.shape[1]:
            raise ValueError(
                f"requested {max_modes} modes but cache has "
                f"{data.eigenvalues.shape[1]}"
            )
        data = TrajectoryMetrics(
            class_ids=data.class_ids,
            seeds=data.seeds,
            sigmas=data.sigmas,
            eigenvalues=data.eigenvalues[:, :max_modes],
            r2=data.r2[:, :, :max_modes],
            progress=data.progress[:, :, :max_modes],
        )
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
    final_gap = np.abs(h_final - h_monotone[:, -1, :]) / h_final
    raw_increment = np.diff(h_raw, axis=1)
    envelope_gap = h_monotone - h_raw

    return {
        "data": data,
        "time": time,
        "interval_time": interval_time,
        "delta_time": delta_time,
        "h_raw": h_raw,
        "h_monotone": h_monotone,
        "rates": rates,
        "h_final": h_final,
        "final_gap": final_gap,
        "negative_increment_fraction": float(np.mean(raw_increment < 0.0)),
        "max_envelope_gap": float(np.max(envelope_gap)),
    }


def class_geometry(
    interval_time: np.ndarray,
    tau: np.ndarray,
    absolute_knots: int = 5,
    kernel_knots: int = 7,
) -> dict[str, Any]:
    absolute_transform = SplineTransformer(
        n_knots=absolute_knots,
        degree=3,
        include_bias=False,
        extrapolation="linear",
    ).fit(interval_time[:, None])
    kernel_coordinate = np.concatenate([interval_time - item for item in tau])
    kernel_transform = SplineTransformer(
        n_knots=kernel_knots,
        degree=3,
        include_bias=False,
        extrapolation="linear",
    ).fit(kernel_coordinate[:, None])
    absolute_basis = absolute_transform.transform(interval_time[:, None])
    monotone_basis = integrated_spline_basis(
        interval_time,
        float(interval_time.min()),
        float(interval_time.max()),
    )
    kernel_basis = [
        kernel_transform.transform((interval_time - item)[:, None]) for item in tau
    ]
    return {
        "absolute_transform": absolute_transform,
        "kernel_transform": kernel_transform,
        "absolute_basis": absolute_basis,
        "monotone_basis": monotone_basis,
        "kernel_basis": kernel_basis,
    }


def training_arrays(
    modes: Iterable[int],
    rates: np.ndarray,
    h_curve: np.ndarray,
    delta_time: np.ndarray,
    geometry: dict[str, Any],
    rate_floor: float,
) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    designs: dict[str, list[np.ndarray]] = {
        "shift": [],
        "factor": [],
        "monotone": [],
    }
    targets = []
    weights = []
    for mode in modes:
        rate = rates[mode]
        increment = rate * delta_time
        final_h = h_curve[-1, mode]
        weight = 0.05 + 0.95 * increment / max(final_h, 1e-15) * delta_time.size
        kernel = geometry["kernel_basis"][mode]
        designs["shift"].append(kernel)
        designs["factor"].append(
            np.column_stack([geometry["absolute_basis"], kernel])
        )
        designs["monotone"].append(
            np.column_stack([geometry["monotone_basis"], kernel])
        )
        targets.append(np.log(np.maximum(rate, rate_floor)))
        weights.append(weight)
    return (
        {name: np.vstack(value) for name, value in designs.items()},
        np.concatenate(targets),
        np.concatenate(weights),
    )


def run_mode_cv(
    prepared: dict[str, Any],
    timing: str,
    alpha: float,
    kappa: float = PRIMARY_KAPPA,
    absolute_knots: int = 5,
    kernel_knots: int = 7,
    include_monotone: bool = True,
) -> list[dict[str, Any]]:
    data = prepared["data"]
    interval_time = prepared["interval_time"]
    delta_time = prepared["delta_time"]
    h_curve_all = prepared["h_monotone"]
    rates_all = prepared["rates"]
    h_final_all = prepared["h_final"]
    rows: list[dict[str, Any]] = []

    for class_position, class_idx in enumerate(data.class_ids):
        lam = data.eigenvalues[class_position]
        h_curve = h_curve_all[class_position]
        rates = rates_all[class_position]
        if timing == "h50":
            tau = timing_from_h50(prepared["time"], h_curve)
        elif timing == "lambda":
            tau = timing_from_lambda(lam, kappa)
        else:
            raise ValueError(timing)

        geometry = class_geometry(
            interval_time,
            tau,
            absolute_knots=absolute_knots,
            kernel_knots=kernel_knots,
        )
        positive_rates = rates[rates > 0.0]
        rate_floor = float(np.median(positive_rates) * 1e-4)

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

            predictions: dict[str, np.ndarray] = {}
            for model_name in ("shift", "factor"):
                model = Ridge(alpha=alpha, fit_intercept=True).fit(
                    designs[model_name], target, sample_weight=weight
                )
                if model_name == "shift":
                    test_design = geometry["kernel_basis"][held_out]
                else:
                    test_design = np.column_stack([
                        geometry["absolute_basis"],
                        geometry["kernel_basis"][held_out],
                    ])
                predictions[model_name] = np.exp(model.predict(test_design))

            if include_monotone:
                monotone_columns = geometry["monotone_basis"].shape[1]
                coefficient = bounded_ridge(
                    designs["monotone"],
                    target,
                    weight,
                    monotone_columns=monotone_columns,
                    alpha=alpha,
                )
                test_design = np.column_stack([
                    geometry["monotone_basis"],
                    geometry["kernel_basis"][held_out],
                    np.ones(interval_time.size),
                ])
                predictions["monotone"] = np.exp(test_design @ coefficient)

            observed_rate = rates[held_out]
            observed_curve = h_curve[:, held_out]
            observed_final = float(h_final_all[class_position, held_out])
            observed_log_rate = np.log(np.maximum(observed_rate, rate_floor))
            observed_increment = observed_rate * delta_time
            test_weight = (
                0.05
                + 0.95
                * observed_increment
                / max(observed_curve[-1], 1e-15)
                * delta_time.size
            )

            row: dict[str, Any] = {
                "class_idx": int(class_idx),
                "class_position": int(class_position),
                "rank": held_out + 1,
                "lambda": float(lam[held_out]),
                "log_lambda": float(np.log(lam[held_out])),
                "timing": timing,
                "tau": float(tau[held_out]),
                "alpha": float(alpha),
                "kappa": float(kappa),
                "observed_h_final": observed_final,
                "observed_loss_final": float(observed_final / (1.0 + observed_final)),
            }
            for model_name, predicted_rate in predictions.items():
                predicted_curve = np.r_[
                    0.0, np.cumsum(predicted_rate * delta_time)
                ]
                predicted_final = float(predicted_curve[-1])
                oracle_scale = observed_final / max(predicted_final, 1e-15)
                oracle_curve = predicted_curve * oracle_scale
                row[f"{model_name}_h_final"] = predicted_final
                row[f"{model_name}_loss_final"] = float(
                    predicted_final / (1.0 + predicted_final)
                )
                row[f"{model_name}_endpoint_relative_error"] = float(
                    abs(predicted_final - observed_final) / observed_final
                )
                row[f"{model_name}_trajectory_nrmse"] = float(
                    np.sqrt(np.mean((predicted_curve - observed_curve) ** 2))
                    / observed_final
                )
                row[f"{model_name}_oracle_trajectory_nrmse"] = float(
                    np.sqrt(np.mean((oracle_curve - observed_curve) ** 2))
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

            train_mask = np.ones(lam.size, dtype=bool)
            train_mask[held_out] = False
            endpoint_coefficient = np.polyfit(
                np.log(lam[train_mask]),
                np.log(h_final_all[class_position, train_mask]),
                1,
            )
            endpoint_prediction = float(
                np.exp(np.polyval(endpoint_coefficient, np.log(lam[held_out])))
            )
            row["endpoint_loglambda_h_final"] = endpoint_prediction
            row["endpoint_loglambda_relative_error"] = float(
                abs(endpoint_prediction - observed_final) / observed_final
            )
            rows.append(row)
    return rows


def forcing_estimates(
    prepared: dict[str, Any],
    timing: str,
    alpha: float,
    kappa: float,
) -> tuple[list[dict[str, Any]], np.ndarray]:
    data = prepared["data"]
    interval_time = prepared["interval_time"]
    delta_time = prepared["delta_time"]
    h_all = prepared["h_monotone"]
    rates_all = prepared["rates"]
    rows: list[dict[str, Any]] = []
    log_ell_curves = np.full(
        (data.class_ids.size, interval_time.size), np.nan, dtype=np.float64
    )

    for class_position, class_idx in enumerate(data.class_ids):
        lam = data.eigenvalues[class_position]
        h_curve = h_all[class_position]
        rates = rates_all[class_position]
        if timing == "h50":
            tau = timing_from_h50(prepared["time"], h_curve)
        else:
            tau = timing_from_lambda(lam, kappa)
        geometry = class_geometry(interval_time, tau)
        rate_floor = float(np.median(rates[rates > 0.0]) * 1e-4)
        designs, target, weight = training_arrays(
            range(lam.size),
            rates,
            h_curve,
            delta_time,
            geometry,
            rate_floor,
        )
        model = Ridge(alpha=alpha, fit_intercept=True).fit(
            designs["factor"], target, sample_weight=weight
        )
        absolute_columns = geometry["absolute_basis"].shape[1]
        log_ell = (
            geometry["absolute_basis"] @ model.coef_[:absolute_columns]
        )

        progress = h_curve / h_curve[-1:, :]
        active = np.any(
            (progress[:-1] > 0.02) & (progress[:-1] < 0.98), axis=1
        )
        active_time = interval_time[active]
        active_log_ell = log_ell[active]
        log_ell = log_ell - np.median(active_log_ell)
        log_ell_curves[class_position] = log_ell
        rho = float(spearmanr(active_time, active_log_ell).statistic)
        slope = float(np.polyfit(active_time, active_log_ell, 1)[0])
        adjacent_fraction = float(np.mean(np.diff(active_log_ell) >= 0.0))
        rows.append({
            "class_idx": int(class_idx),
            "spearman_time_log_ell": rho,
            "linear_slope_log_ell": slope,
            "adjacent_nondecreasing_fraction": adjacent_fraction,
            "fully_nondecreasing": bool(adjacent_fraction == 1.0),
            "active_time_min": float(active_time.min()),
            "active_time_max": float(active_time.max()),
        })
    return rows, log_ell_curves


def fixed_effect_slope(x: np.ndarray, y: np.ndarray) -> float:
    x_centered = x - np.mean(x, axis=1, keepdims=True)
    y_centered = y - np.mean(y, axis=1, keepdims=True)
    return float(np.sum(x_centered * y_centered) / np.sum(x_centered**2))


def prediction_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    class_positions = np.asarray([row["class_position"] for row in rows])
    class_count = int(class_positions.max()) + 1
    mode_count = len(rows) // class_count
    observed = np.asarray([row["observed_h_final"] for row in rows]).reshape(
        class_count, mode_count
    )
    log_lambda = np.asarray([row["log_lambda"] for row in rows]).reshape(
        class_count, mode_count
    )

    models = ("shift", "factor", "monotone")
    output: dict[str, Any] = {"models": {}}
    for model_name in models:
        predicted = np.asarray(
            [row[f"{model_name}_h_final"] for row in rows]
        ).reshape(class_count, mode_count)
        class_correlations = [
            np.corrcoef(observed[position], predicted[position])[0, 1]
            for position in range(class_count)
        ]
        output["models"][model_name] = {
            "global_endpoint_correlation": float(
                np.corrcoef(observed.reshape(-1), predicted.reshape(-1))[0, 1]
            ),
            "within_class_endpoint_correlation_median": float(
                np.nanmedian(class_correlations)
            ),
            "endpoint_relative_error_median": float(
                np.median([
                    row[f"{model_name}_endpoint_relative_error"] for row in rows
                ])
            ),
            "trajectory_nrmse_median": float(
                np.median([
                    row[f"{model_name}_trajectory_nrmse"] for row in rows
                ])
            ),
            "oracle_trajectory_nrmse_median": float(
                np.median([
                    row[f"{model_name}_oracle_trajectory_nrmse"] for row in rows
                ])
            ),
            "weighted_log_rate_rmse_median": float(
                np.median([
                    row[f"{model_name}_weighted_log_rate_rmse"] for row in rows
                ])
            ),
        }

    factor_predicted = np.asarray(
        [row["factor_h_final"] for row in rows]
    ).reshape(class_count, mode_count)
    log_observed = np.log(observed)
    log_predicted = np.log(factor_predicted)
    residual = log_observed - log_predicted
    beta_total = fixed_effect_slope(log_lambda, log_observed)
    beta_residual = fixed_effect_slope(log_lambda, residual)
    output["mediation"] = {
        "total_fixed_effect_slope": beta_total,
        "residual_fixed_effect_slope": beta_residual,
        "mediated_fraction": float(1.0 - beta_residual / beta_total),
        "residual_class_demeaned_correlation": float(np.corrcoef(
            (log_lambda - log_lambda.mean(axis=1, keepdims=True)).reshape(-1),
            (residual - residual.mean(axis=1, keepdims=True)).reshape(-1),
        )[0, 1]),
        "within_class_residual_correlation_median": float(np.median([
            np.corrcoef(log_lambda[position], residual[position])[0, 1]
            for position in range(class_count)
        ])),
    }

    direct_error = np.asarray([
        row["endpoint_loglambda_relative_error"] for row in rows
    ])
    output["direct_endpoint_control"] = {
        "endpoint_relative_error_median": float(np.median(direct_error)),
    }
    return output


def bootstrap_mediation(
    rows: list[dict[str, Any]], draws: int = 2000
) -> dict[str, Any]:
    class_count = max(row["class_position"] for row in rows) + 1
    mode_count = len(rows) // class_count
    observed = np.asarray([row["observed_h_final"] for row in rows]).reshape(
        class_count, mode_count
    )
    predicted = np.asarray([row["factor_h_final"] for row in rows]).reshape(
        class_count, mode_count
    )
    log_lambda = np.asarray([row["log_lambda"] for row in rows]).reshape(
        class_count, mode_count
    )
    rng = np.random.default_rng(20260903)
    total = np.empty(draws)
    residual = np.empty(draws)
    mediated = np.empty(draws)
    for draw in range(draws):
        selected = rng.integers(0, class_count, class_count)
        x = log_lambda[selected]
        y = np.log(observed[selected])
        e = y - np.log(predicted[selected])
        total[draw] = fixed_effect_slope(x, y)
        residual[draw] = fixed_effect_slope(x, e)
        mediated[draw] = 1.0 - residual[draw] / total[draw]
    return {
        "draws": draws,
        "total_slope_p025": float(np.percentile(total, 2.5)),
        "total_slope_p975": float(np.percentile(total, 97.5)),
        "residual_slope_p025": float(np.percentile(residual, 2.5)),
        "residual_slope_p975": float(np.percentile(residual, 97.5)),
        "mediated_fraction_p025": float(np.percentile(mediated, 2.5)),
        "mediated_fraction_p975": float(np.percentile(mediated, 97.5)),
    }


def forcing_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    rho = np.asarray([row["spearman_time_log_ell"] for row in rows])
    slope = np.asarray([row["linear_slope_log_ell"] for row in rows])
    adjacent = np.asarray([
        row["adjacent_nondecreasing_fraction"] for row in rows
    ])
    active_min = np.asarray([row["active_time_min"] for row in rows])
    active_max = np.asarray([row["active_time_max"] for row in rows])
    rng = np.random.default_rng(20260904)
    draws = 5000
    selections = rng.integers(0, len(rows), (draws, len(rows)))
    median_rho = np.median(rho[selections], axis=1)
    median_slope = np.median(slope[selections], axis=1)
    return {
        "classes": len(rows),
        "positive_spearman_fraction": float(np.mean(rho > 0.0)),
        "positive_slope_fraction": float(np.mean(slope > 0.0)),
        "fully_nondecreasing_fraction": float(np.mean(adjacent == 1.0)),
        "spearman_median": float(np.median(rho)),
        "spearman_median_bootstrap_p025": float(np.percentile(median_rho, 2.5)),
        "spearman_median_bootstrap_p975": float(np.percentile(median_rho, 97.5)),
        "slope_median": float(np.median(slope)),
        "slope_median_bootstrap_p025": float(np.percentile(median_slope, 2.5)),
        "slope_median_bootstrap_p975": float(np.percentile(median_slope, 97.5)),
        "adjacent_nondecreasing_fraction_median": float(np.median(adjacent)),
        "active_time_min_median": float(np.median(active_min)),
        "active_time_max_median": float(np.median(active_max)),
    }


def plot_factorization(
    rows: list[dict[str, Any]], output: Path
) -> None:
    observed = np.asarray([row["observed_h_final"] for row in rows])
    rank = np.asarray([row["rank"] for row in rows])
    models = ["shift", "factor", "monotone"]
    colors = {"shift": "#8d99ae", "factor": "#20639b", "monotone": "#2a9d8f"}
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2), constrained_layout=True)

    predicted = np.asarray([row["factor_h_final"] for row in rows])
    scatter = axes[0].scatter(
        observed,
        predicted,
        c=rank,
        cmap="viridis",
        s=16,
        alpha=0.55,
    )
    limits = [min(observed.min(), predicted.min()), max(observed.max(), predicted.max())]
    axes[0].plot(limits, limits, "k--", linewidth=1)
    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("observed endpoint H")
    axes[0].set_ylabel("mode-held-out predicted endpoint H")
    axes[0].set_title("Absolute endpoint prediction")
    fig.colorbar(scatter, ax=axes[0], label="rank")

    trajectory = [[row[f"{model}_trajectory_nrmse"] for row in rows] for model in models]
    endpoint = [[row[f"{model}_endpoint_relative_error"] for row in rows] for model in models]
    axes[1].boxplot(trajectory, tick_labels=models, showfliers=False)
    axes[1].set_ylabel("held-out trajectory NRMSE")
    axes[1].set_title("Absolute trajectory error")
    axes[2].boxplot(endpoint, tick_labels=models, showfliers=False)
    axes[2].set_ylabel("held-out endpoint relative error")
    axes[2].set_title("Absolute amplitude error")
    for axis in axes[1:]:
        axis.grid(axis="y", alpha=0.2)
        for tick, model in zip(axis.get_xticklabels(), models):
            tick.set_color(colors[model])
    fig.savefig(output, dpi=180)
    plt.close(fig)


def plot_forcing(
    prepared: dict[str, Any],
    forcing_rows: list[dict[str, Any]],
    log_ell_curves: np.ndarray,
    prediction_rows: list[dict[str, Any]],
    output: Path,
) -> None:
    time = prepared["interval_time"]
    rho = np.asarray([row["spearman_time_log_ell"] for row in forcing_rows])
    slope = np.asarray([row["linear_slope_log_ell"] for row in forcing_rows])
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2), constrained_layout=True)
    masked_curves = np.full_like(log_ell_curves, np.nan)
    for position, (curve, row) in enumerate(zip(log_ell_curves, forcing_rows)):
        active = (time >= row["active_time_min"]) & (time <= row["active_time_max"])
        masked_curves[position, active] = curve[active]
        axes[0].plot(
            time,
            np.exp(masked_curves[position]),
            color="#277da1",
            alpha=0.10,
            linewidth=0.9,
        )
    valid_time = np.any(np.isfinite(masked_curves), axis=0)
    axes[0].plot(
        time[valid_time],
        np.exp(np.nanmedian(masked_curves[:, valid_time], axis=0)),
        color="#d1495b",
        linewidth=2.8,
        label="class median",
    )
    axes[0].set_yscale("log")
    axes[0].set_xlabel(r"absolute reverse time $\tau$")
    axes[0].set_ylabel(r"relative $\ell_c(\tau)$")
    axes[0].set_title("Forcing on each class's transition support")
    axes[0].legend()

    axes[1].hist(slope, bins=18, color="#457b9d", alpha=0.85)
    axes[1].axvline(0.0, color="black", linestyle="--")
    axes[1].set_xlabel(r"slope of log $\ell_c$ versus $\tau$")
    axes[1].set_ylabel("classes")
    axes[1].set_title("Unconstrained forcing trend")

    factor_error = np.asarray([
        row["factor_trajectory_nrmse"] for row in prediction_rows
    ])
    monotone_error = np.asarray([
        row["monotone_trajectory_nrmse"] for row in prediction_rows
    ])
    axes[2].scatter(factor_error, monotone_error, s=13, alpha=0.35, color="#2a9d8f")
    limit = max(np.percentile(factor_error, 99), np.percentile(monotone_error, 99))
    axes[2].plot([0, limit], [0, limit], "k--", linewidth=1)
    axes[2].set_xlim(0, limit)
    axes[2].set_ylim(0, limit)
    axes[2].set_xlabel("unconstrained trajectory NRMSE")
    axes[2].set_ylabel("monotone-forcing trajectory NRMSE")
    axes[2].set_title("Does monotonicity cost prediction?")
    fig.savefig(output, dpi=180)
    plt.close(fig)


def plot_mediation(rows: list[dict[str, Any]], output: Path) -> None:
    class_count = max(row["class_position"] for row in rows) + 1
    mode_count = len(rows) // class_count
    x = np.asarray([row["log_lambda"] for row in rows]).reshape(class_count, mode_count)
    observed = np.log(np.asarray([
        row["observed_h_final"] for row in rows
    ]).reshape(class_count, mode_count))
    predicted = np.log(np.asarray([
        row["factor_h_final"] for row in rows
    ]).reshape(class_count, mode_count))
    residual = observed - predicted
    x_centered = x - x.mean(axis=1, keepdims=True)
    y_centered = observed - observed.mean(axis=1, keepdims=True)
    residual_centered = residual - residual.mean(axis=1, keepdims=True)
    beta_total = fixed_effect_slope(x, observed)
    beta_residual = fixed_effect_slope(x, residual)

    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2), constrained_layout=True)
    axes[0].scatter(x_centered, y_centered, s=12, alpha=0.28, color="#3a6ea5")
    xx = np.linspace(x_centered.min(), x_centered.max(), 100)
    axes[0].plot(xx, beta_total * xx, color="#d1495b", linewidth=2.5)
    axes[0].set_xlabel("within-class centered log lambda")
    axes[0].set_ylabel("within-class centered log endpoint H")
    axes[0].set_title(f"Total association: slope={beta_total:.3f}")

    axes[1].scatter(x_centered, residual_centered, s=12, alpha=0.28, color="#7b2cbf")
    axes[1].plot(xx, beta_residual * xx, color="#d1495b", linewidth=2.5)
    axes[1].axhline(0.0, color="black", linewidth=1)
    axes[1].set_xlabel("within-class centered log lambda")
    axes[1].set_ylabel("factorization residual log H")
    axes[1].set_title(f"Residual association: slope={beta_residual:.3f}")

    mediated = 1.0 - beta_residual / beta_total
    axes[2].bar(
        ["mediated", "residual"],
        [mediated, beta_residual / beta_total],
        color=["#2a9d8f", "#e76f51"],
    )
    axes[2].axhline(0.0, color="black", linewidth=1)
    axes[2].set_ylabel("fraction of total fixed-effect slope")
    axes[2].set_title("Empirical mediation decomposition")
    fig.savefig(output, dpi=180)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description=__doc__,
    )
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--max-modes",
        type=int,
        default=None,
        help="Use only the leading N modes from a wider trajectory cache.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    results_root = args.results_root.resolve()
    output_root = args.output_root.resolve()
    table_root = output_root / "tables"
    figure_root = output_root / "figures"
    table_root.mkdir(parents=True, exist_ok=True)
    figure_root.mkdir(parents=True, exist_ok=True)

    prepared = prepare_data(results_root, max_modes=args.max_modes)
    primary_rows = run_mode_cv(
        prepared,
        timing=PRIMARY_TIMING,
        alpha=PRIMARY_ALPHA,
        include_monotone=True,
    )
    write_csv(table_root / "mode_heldout_predictions.csv", primary_rows)
    primary_summary = prediction_summary(primary_rows)
    primary_summary["mediation"]["class_bootstrap"] = bootstrap_mediation(primary_rows)

    forcing_rows, log_ell_curves = forcing_estimates(
        prepared,
        timing=PRIMARY_TIMING,
        alpha=PRIMARY_ALPHA,
        kappa=PRIMARY_KAPPA,
    )
    write_csv(table_root / "class_forcing_order.csv", forcing_rows)
    forcing_stats = forcing_summary(forcing_rows)

    sensitivity_rows = []
    sensitivity_specs = [
        ("h50", 0.1, 0.4),
        ("h50", 1.0, 0.4),
        ("lambda", 0.1, 0.36),
        ("lambda", 0.1, 0.40),
        ("lambda", 0.1, 0.50),
    ]
    for timing, alpha, kappa in sensitivity_specs:
        if timing == PRIMARY_TIMING and alpha == PRIMARY_ALPHA:
            rows = primary_rows
            spec_forcing = forcing_stats
        else:
            rows = run_mode_cv(
                prepared,
                timing=timing,
                alpha=alpha,
                kappa=kappa,
                include_monotone=False,
            )
            spec_forcing_rows, _ = forcing_estimates(
                prepared,
                timing=timing,
                alpha=alpha,
                kappa=kappa,
            )
            spec_forcing = forcing_summary(spec_forcing_rows)
        metrics = prediction_summary([
            ({**row, **{
                "monotone_h_final": row.get("monotone_h_final", row["factor_h_final"]),
                "monotone_endpoint_relative_error": row.get(
                    "monotone_endpoint_relative_error",
                    row["factor_endpoint_relative_error"],
                ),
                "monotone_trajectory_nrmse": row.get(
                    "monotone_trajectory_nrmse", row["factor_trajectory_nrmse"]
                ),
                "monotone_oracle_trajectory_nrmse": row.get(
                    "monotone_oracle_trajectory_nrmse",
                    row["factor_oracle_trajectory_nrmse"],
                ),
                "monotone_weighted_log_rate_rmse": row.get(
                    "monotone_weighted_log_rate_rmse",
                    row["factor_weighted_log_rate_rmse"],
                ),
            }}) for row in rows
        ])
        factor = metrics["models"]["factor"]
        sensitivity_rows.append({
            "timing": timing,
            "alpha": alpha,
            "kappa": kappa,
            "trajectory_nrmse_median": factor["trajectory_nrmse_median"],
            "endpoint_relative_error_median": factor["endpoint_relative_error_median"],
            "global_endpoint_correlation": factor["global_endpoint_correlation"],
            "within_class_endpoint_correlation_median": factor[
                "within_class_endpoint_correlation_median"
            ],
            "mediated_fraction": metrics["mediation"]["mediated_fraction"],
            "residual_fixed_effect_slope": metrics["mediation"][
                "residual_fixed_effect_slope"
            ],
            "forcing_positive_slope_fraction": spec_forcing[
                "positive_slope_fraction"
            ],
            "forcing_slope_median": spec_forcing["slope_median"],
        })
    write_csv(table_root / "sensitivity.csv", sensitivity_rows)

    plot_factorization(
        primary_rows, figure_root / "absolute_h_factorization_validation.png"
    )
    plot_forcing(
        prepared,
        forcing_rows,
        log_ell_curves,
        primary_rows,
        figure_root / "forcing_ordering_validation.png",
    )
    plot_mediation(primary_rows, figure_root / "mediation_residual.png")

    factor = primary_summary["models"]["factor"]
    shift = primary_summary["models"]["shift"]
    monotone = primary_summary["models"]["monotone"]
    mediation = primary_summary["mediation"]
    residual_interval = mediation["class_bootstrap"]
    factorization_approximate = (
        factor["trajectory_nrmse_median"] < shift["trajectory_nrmse_median"]
        and factor["within_class_endpoint_correlation_median"] > 0.8
    )
    forcing_supported = (
        forcing_stats["positive_slope_fraction"] >= 0.95
        and monotone["trajectory_nrmse_median"]
        <= 1.05 * factor["trajectory_nrmse_median"]
    )
    complete_mediation = (
        residual_interval["residual_slope_p025"] <= 0.0
        <= residual_interval["residual_slope_p975"]
    )

    data = prepared["data"]
    summary = {
        "hypotheses": {
            "absolute_factorization": "dH_c,i/dtau = ell_c(tau) k_c(tau-tau_c,i)",
            "forcing_order": "ell_c(tau) is nondecreasing on transition supports",
            "scope": "class-specific ell_c and k_c; mode-held-out within each class",
        },
        "dataset": {
            "classes": int(data.class_ids.size),
            "modes_per_class": int(data.eigenvalues.shape[1]),
            "seeds_per_class": int(data.seeds.size),
            "positive_noise_states": int(data.sigmas.size - 1),
            "time_coordinate": "tau = log(sigma_T / sigma), positive sigma states only",
        },
        "primary_design": {
            "timing": "scale-free 50% crossing of monotone H; no absolute H amplitude used",
            "cross_validation": "leave-one-mode-out within every class",
            "alpha": PRIMARY_ALPHA,
            "absolute_spline_knots": 5,
            "kernel_spline_knots": 7,
            "monotone_model": "nonnegative I-spline coefficients for log ell_c",
        },
        "measurement_checks": {
            "negative_raw_h_increment_fraction": prepared[
                "negative_increment_fraction"
            ],
            "max_monotone_envelope_absolute_gap": prepared["max_envelope_gap"],
            "terminal_zero_state_relative_h_gap_median": float(
                np.median(prepared["final_gap"])
            ),
            "terminal_zero_state_relative_h_gap_max": float(
                np.max(prepared["final_gap"])
            ),
        },
        "absolute_factorization": primary_summary,
        "forcing_ordering": forcing_stats,
        "sensitivity": sensitivity_rows,
        "verdict": {
            "approximate_absolute_factorization_supported": factorization_approximate,
            "forcing_ordering_supported": forcing_supported,
            "complete_empirical_mediation": complete_mediation,
            "interpretation": (
                "Class-specific absolute factorization and monotone forcing are useful "
                "approximations, but a remaining within-class lambda association in the "
                "held-out endpoint residual rejects complete empirical mediation."
                if not complete_mediation
                else
                "The residual fixed-effect interval includes zero; the measured paths are "
                "compatible with complete empirical mediation, without establishing an "
                "interventional causal effect."
            ),
        },
    }
    (output_root / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[summary] {output_root / 'summary.json'}")
    print(json.dumps(summary["verdict"], indent=2))


if __name__ == "__main__":
    main()

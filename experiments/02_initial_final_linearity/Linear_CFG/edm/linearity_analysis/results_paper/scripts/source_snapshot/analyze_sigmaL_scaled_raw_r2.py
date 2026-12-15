#!/usr/bin/env python3
"""Test whether endpoint raw R2 follows lambda_i / sigma_L,c^2.

The class scale sigma_L,c is measured independently from the paper-style
denoiser additivity experiment.  It is never fitted to endpoint R2.  The
primary definition is the first high-noise-side crossing at 50% of the drop
from the class's high-noise projected-cosine plateau to its minimum.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, Iterable, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


SCRIPT_DIR = Path('/path/to/workspace/Linear_CFG/edm/linearity_analysis/results_paper/scripts/source_snapshot/analyze_sigmaL_scaled_raw_r2.py').parent
DEFAULT_RESULTS_ROOT = SCRIPT_DIR / "results"
DEFAULT_ENDPOINT_ROOT = SCRIPT_DIR.parent / "eigenvectors_linearity" / "results"
DEFAULT_OUTPUT_ROOT = DEFAULT_RESULTS_ROOT / "raw_r2_sigmaL_scaling"
PRIMARY_SCALE = "projected_cosine_50"
EPS = np.finfo(np.float64).eps


def class_id(path: Path) -> int:
    for token in path.stem.split("_") + path.parent.name.split("_"):
        if token.isdigit():
            return int(token)
    raise ValueError(f"cannot parse class id from {path}")


def write_json(path: Path, payload: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_csv(path: Path, fieldnames: Sequence[str], rows: Iterable[Dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def cosine_across_pairs(target: np.ndarray, predicted: np.ndarray) -> np.ndarray:
    dot = np.sum(target * predicted, axis=0)
    denominator = np.sqrt(np.sum(target**2, axis=0) * np.sum(predicted**2, axis=0))
    return dot / np.maximum(denominator, EPS)


def transition_scale(
    sigmas: np.ndarray,
    score: np.ndarray,
    fraction: float,
    high_noise_steps: int = 3,
) -> Dict[str, float]:
    """Return the first high-noise-side fractional drop crossing in log sigma."""
    sigmas = np.asarray(sigmas, dtype=np.float64)
    score = np.asarray(score, dtype=np.float64)
    if sigmas.ndim != 1 or score.shape != sigmas.shape:
        raise ValueError("sigma and score must be matching one-dimensional arrays")
    if np.any(sigmas <= 0.0) or np.any(np.diff(sigmas) >= 0.0):
        raise ValueError("expected a strictly descending positive sigma schedule")
    if not 0.0 < fraction < 1.0:
        raise ValueError("fraction must lie in (0, 1)")

    baseline = float(np.mean(score[:high_noise_steps]))
    minimum_step = int(np.argmin(score))
    minimum = float(score[minimum_step])
    depth = baseline - minimum
    if minimum_step <= 0 or depth <= 1e-10:
        return {
            "sigma": float("nan"),
            "baseline": baseline,
            "minimum": minimum,
            "minimum_sigma": float(sigmas[minimum_step]),
            "depth": depth,
        }

    progress = np.clip((baseline - score[: minimum_step + 1]) / depth, 0.0, 1.0)
    progress = np.maximum.accumulate(progress)
    step = int(np.searchsorted(progress, fraction, side="left"))
    if step <= 0:
        sigma = float(sigmas[0])
    else:
        before = float(progress[step - 1])
        after = float(progress[step])
        weight = (fraction - before) / max(after - before, EPS)
        log_sigma = (
            (1.0 - weight) * np.log(sigmas[step - 1])
            + weight * np.log(sigmas[step])
        )
        sigma = float(np.exp(log_sigma))
    return {
        "sigma": sigma,
        "baseline": baseline,
        "minimum": minimum,
        "minimum_sigma": float(sigmas[minimum_step]),
        "depth": depth,
    }


def load_linearity_scales(results_root: Path) -> tuple[Dict[int, Dict], np.ndarray]:
    per_class_root = results_root / "denoiser_linearity" / "per_class"
    paths = sorted(per_class_root.glob("class_*/metrics.npz"))
    if not paths:
        raise FileNotFoundError(f"no denoiser-linearity metrics under {per_class_root}")

    output: Dict[int, Dict] = {}
    reference_sigmas = None
    for metrics_path in paths:
        cid = class_id(metrics_path)
        raw_path = metrics_path.with_name("pair_coefficients.npz")
        with np.load(metrics_path, allow_pickle=False) as metrics, np.load(
            raw_path, allow_pickle=False
        ) as raw:
            sigmas = np.asarray(raw["sigma"], dtype=np.float64)
            projected_cosine = np.asarray(metrics["projected_cosine"], dtype=np.float64)
            projected_pearson = np.asarray(
                metrics["projected_pearson_r2"], dtype=np.float64
            )
            full_cosine = np.asarray(metrics["full_cosine"], dtype=np.float64)
            mixed = np.asarray(raw["denoised_mixed_coeff"], dtype=np.float64)
            linear = np.asarray(raw["denoised_linear_combo_coeff"], dtype=np.float64)

        if reference_sigmas is None:
            reference_sigmas = sigmas
        elif not np.array_equal(reference_sigmas, sigmas):
            raise ValueError(f"sigma schedule mismatch for class {cid}")

        projected_score = np.median(projected_cosine, axis=1)
        pearson_score = np.median(projected_pearson, axis=1)
        scales = {
            "projected_cosine_25": transition_scale(sigmas, projected_score, 0.25),
            PRIMARY_SCALE: transition_scale(sigmas, projected_score, 0.50),
            "projected_cosine_75": transition_scale(sigmas, projected_score, 0.75),
            "projected_pearson_50": transition_scale(sigmas, pearson_score, 0.50),
            "full_cosine_50": transition_scale(sigmas, full_cosine, 0.50),
        }

        even_score = np.median(cosine_across_pairs(mixed[::2], linear[::2]), axis=1)
        odd_score = np.median(cosine_across_pairs(mixed[1::2], linear[1::2]), axis=1)
        even = transition_scale(sigmas, even_score, 0.50)
        odd = transition_scale(sigmas, odd_score, 0.50)
        output[cid] = {
            "class_idx": cid,
            "sigmas": sigmas,
            "projected_score": projected_score,
            "scales": scales,
            "split_even_sigma": even["sigma"],
            "split_odd_sigma": odd["sigma"],
        }
    assert reference_sigmas is not None
    return output, reference_sigmas


def load_endpoint(
    endpoint_root: Path,
    available_classes: set[int],
    top_k: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    paths = sorted((endpoint_root / "per_class").glob("class_*_metrics.npz"))
    classes = []
    lambdas = []
    r2_values = []
    for path in paths:
        cid = class_id(path)
        if cid not in available_classes:
            continue
        with np.load(path, allow_pickle=False) as payload:
            lam = np.asarray(payload["lambda"][:top_k], dtype=np.float64)
            r2 = np.asarray(payload["r2_pred_to_gen"][:top_k], dtype=np.float64)
        if lam.size != top_k or r2.size != top_k:
            raise ValueError(f"class {cid} has fewer than {top_k} endpoint modes")
        classes.append(cid)
        lambdas.append(lam)
        r2_values.append(r2)
    if not classes:
        raise RuntimeError("no overlap between endpoint and denoiser-linearity classes")
    return (
        np.asarray(classes, dtype=np.int64),
        np.stack(lambdas),
        np.stack(r2_values),
    )


def spline_design(
    x: np.ndarray,
    centre: float,
    scale: float,
    knots: np.ndarray | None,
) -> np.ndarray:
    z = (x - centre) / scale
    columns = [np.ones_like(z), z]
    if knots is not None:
        columns.extend(np.maximum(z - knot, 0.0) for knot in knots)
    return np.column_stack(columns)


def grouped_curve_predictions(
    x: np.ndarray,
    y: np.ndarray,
    class_position: np.ndarray,
    folds: int,
    kind: str,
    n_knots: int = 10,
) -> np.ndarray:
    prediction = np.empty_like(y)
    for fold in range(folds):
        train = class_position % folds != fold
        test = ~train
        centre = float(np.median(x[train]))
        scale = max(float(np.std(x[train])), EPS)
        knots = None
        if kind == "spline":
            standardized = (x[train] - centre) / scale
            knots = np.unique(np.quantile(standardized, np.linspace(0.05, 0.95, n_knots)))
        elif kind != "linear":
            raise ValueError(f"unknown curve kind {kind}")
        train_design = spline_design(x[train], centre, scale, knots)
        coefficient, *_ = np.linalg.lstsq(train_design, y[train], rcond=None)
        prediction[test] = spline_design(x[test], centre, scale, knots) @ coefficient
    return prediction


def grouped_multivariate_predictions(
    columns: Sequence[np.ndarray],
    y: np.ndarray,
    class_position: np.ndarray,
    folds: int,
) -> np.ndarray:
    prediction = np.empty_like(y)
    design = np.column_stack([np.ones_like(y), *columns])
    for fold in range(folds):
        train = class_position % folds != fold
        test = ~train
        coefficient, *_ = np.linalg.lstsq(design[train], y[train], rcond=None)
        prediction[test] = design[test] @ coefficient
    return prediction


def prediction_metrics(y: np.ndarray, prediction: np.ndarray) -> Dict[str, float]:
    residual = prediction - y
    total = np.sum((y - np.mean(y)) ** 2)
    return {
        "rmse": float(np.sqrt(np.mean(residual**2))),
        "q2": float(1.0 - np.sum(residual**2) / total),
    }


def fixed_rank_correlations(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.asarray(
        [np.corrcoef(x[:, rank], y[:, rank])[0, 1] for rank in range(x.shape[1])],
        dtype=np.float64,
    )


def endpoint_analysis(
    classes: np.ndarray,
    lambdas: np.ndarray,
    r2_values: np.ndarray,
    scales: np.ndarray,
    folds: int,
    exponent_grid: np.ndarray,
) -> tuple[Dict, list[Dict], Dict[str, np.ndarray], list[Dict]]:
    n_classes, top_k = lambdas.shape
    shape = lambdas.shape
    class_position_2d = np.broadcast_to(np.arange(n_classes)[:, None], shape)
    class_position = class_position_2d.reshape(-1)
    log_lambda_2d = np.log(lambdas)
    log_sigma_2d = np.broadcast_to(np.log(scales)[:, None], shape)
    log_rank_2d = np.broadcast_to(np.log(np.arange(1, top_k + 1))[None, :], shape)
    y = r2_values.reshape(-1)

    x_lambda = log_lambda_2d.reshape(-1)
    x_ratio = (log_lambda_2d - 2.0 * log_sigma_2d).reshape(-1)
    x_rank = log_rank_2d.reshape(-1)
    x_sigma = log_sigma_2d.reshape(-1)

    predictions = {
        "log_lambda_linear": grouped_curve_predictions(
            x_lambda, y, class_position, folds, "linear"
        ),
        "log_lambda_spline": grouped_curve_predictions(
            x_lambda, y, class_position, folds, "spline"
        ),
        "log_rank_linear": grouped_curve_predictions(
            x_rank, y, class_position, folds, "linear"
        ),
        "ratio_linear": grouped_curve_predictions(
            x_ratio, y, class_position, folds, "linear"
        ),
        "ratio_spline": grouped_curve_predictions(
            x_ratio, y, class_position, folds, "spline"
        ),
        "lambda_sigma_free_linear": grouped_multivariate_predictions(
            [x_lambda, x_sigma], y, class_position, folds
        ),
    }
    model_summary = {
        name: prediction_metrics(y, prediction) for name, prediction in predictions.items()
    }
    model_summary["ratio_linear"]["rmse_reduction_vs_log_lambda_percent"] = float(
        100.0
        * (
            1.0
            - model_summary["ratio_linear"]["rmse"]
            / model_summary["log_lambda_linear"]["rmse"]
        )
    )
    model_summary["ratio_spline"]["rmse_reduction_vs_log_lambda_percent"] = float(
        100.0
        * (
            1.0
            - model_summary["ratio_spline"]["rmse"]
            / model_summary["log_lambda_spline"]["rmse"]
        )
    )

    scan_rows = []
    for exponent in exponent_grid:
        x = (log_lambda_2d - exponent * log_sigma_2d).reshape(-1)
        for kind in ("linear", "spline"):
            prediction = grouped_curve_predictions(x, y, class_position, folds, kind)
            scan_rows.append(
                {"exponent": float(exponent), "curve": kind, **prediction_metrics(y, prediction)}
            )
    best_by_kind = {}
    for kind in ("linear", "spline"):
        selected = [row for row in scan_rows if row["curve"] == kind]
        best_by_kind[kind] = min(selected, key=lambda row: row["rmse"])

    ratio_corr = fixed_rank_correlations(log_lambda_2d - 2.0 * log_sigma_2d, r2_values)
    lambda_corr = fixed_rank_correlations(log_lambda_2d, r2_values)

    global_design = np.column_stack(
        [np.ones(y.size), x_lambda, x_sigma]
    )
    global_coefficient, *_ = np.linalg.lstsq(global_design, y, rcond=None)
    fitted_exponent = float(-global_coefficient[2] / global_coefficient[1])

    summary = {
        "models": model_summary,
        "best_exponent_scan": best_by_kind,
        "free_linear_coefficients": {
            "intercept": float(global_coefficient[0]),
            "log_lambda": float(global_coefficient[1]),
            "log_sigma_L": float(global_coefficient[2]),
            "implied_sigma_exponent": fitted_exponent,
        },
        "fixed_rank_correlation": {
            "log_lambda_median": float(np.median(lambda_corr)),
            "scaled_ratio_median": float(np.median(ratio_corr)),
            "log_lambda_mean": float(np.mean(lambda_corr)),
            "scaled_ratio_mean": float(np.mean(ratio_corr)),
        },
    }

    arrays = {
        "class_position": class_position,
        "log_lambda": x_lambda,
        "log_ratio": x_ratio,
        "log_rank": x_rank,
        "log_sigma": x_sigma,
        "target": y,
        "lambda_fixed_rank_corr": lambda_corr,
        "ratio_fixed_rank_corr": ratio_corr,
        **predictions,
    }

    prediction_rows = []
    for class_pos, cid in enumerate(classes):
        for rank in range(top_k):
            flat = class_pos * top_k + rank
            prediction_rows.append(
                {
                    "class_idx": int(cid),
                    "rank": rank + 1,
                    "lambda": float(lambdas[class_pos, rank]),
                    "sigma_L": float(scales[class_pos]),
                    "lambda_over_sigma_L_squared": float(
                        lambdas[class_pos, rank] / scales[class_pos] ** 2
                    ),
                    "raw_r2": float(r2_values[class_pos, rank]),
                    "pred_log_lambda_linear": float(predictions["log_lambda_linear"][flat]),
                    "pred_ratio_linear": float(predictions["ratio_linear"][flat]),
                    "pred_ratio_spline": float(predictions["ratio_spline"][flat]),
                }
            )
    return summary, scan_rows, arrays, prediction_rows


def bootstrap_exponent(
    log_lambda: np.ndarray,
    log_sigma: np.ndarray,
    r2_values: np.ndarray,
    draws: int,
    seed: int,
) -> Dict[str, float]:
    rng = np.random.default_rng(seed)
    n_classes, top_k = log_lambda.shape
    values = np.empty(draws, dtype=np.float64)
    for draw in range(draws):
        selected = rng.integers(0, n_classes, n_classes)
        ll = log_lambda[selected].reshape(-1)
        ls = np.repeat(log_sigma[selected], top_k)
        y = r2_values[selected].reshape(-1)
        coefficient, *_ = np.linalg.lstsq(
            np.column_stack([np.ones(y.size), ll, ls]), y, rcond=None
        )
        values[draw] = -coefficient[2] / coefficient[1]
    return {
        "draws": int(draws),
        "p025": float(np.percentile(values, 2.5)),
        "median": float(np.median(values)),
        "p975": float(np.percentile(values, 97.5)),
    }


def permutation_test(
    log_lambda: np.ndarray,
    log_sigma: np.ndarray,
    r2_values: np.ndarray,
    folds: int,
    draws: int,
    seed: int,
) -> tuple[Dict[str, float], np.ndarray]:
    n_classes, top_k = log_lambda.shape
    group = np.repeat(np.arange(n_classes), top_k)
    y = r2_values.reshape(-1)

    def score(scales: np.ndarray) -> float:
        x = (log_lambda - 2.0 * scales[:, None]).reshape(-1)
        prediction = grouped_curve_predictions(x, y, group, folds, "linear")
        return prediction_metrics(y, prediction)["rmse"]

    actual = score(log_sigma)
    rng = np.random.default_rng(seed)
    null = np.asarray([score(rng.permutation(log_sigma)) for _ in range(draws)])
    return (
        {
            "draws": int(draws),
            "actual_rmse": actual,
            "null_rmse_median": float(np.median(null)),
            "null_rmse_p025": float(np.percentile(null, 2.5)),
            "null_rmse_p975": float(np.percentile(null, 97.5)),
            "one_sided_p": float((1 + np.sum(null <= actual)) / (draws + 1)),
        },
        null,
    )


def sensitivity_analysis(
    classes: np.ndarray,
    lambdas: np.ndarray,
    r2_values: np.ndarray,
    linearity: Dict[int, Dict],
    folds: int,
    exponent_grid: np.ndarray,
) -> list[Dict]:
    rows = []
    for scale_name in (
        "projected_cosine_25",
        PRIMARY_SCALE,
        "projected_cosine_75",
        "projected_pearson_50",
        "full_cosine_50",
    ):
        scales = np.asarray(
            [linearity[int(cid)]["scales"][scale_name]["sigma"] for cid in classes]
        )
        valid = np.isfinite(scales)
        c = classes[valid]
        lam = lambdas[valid]
        y2 = r2_values[valid]
        sigma = scales[valid]
        group = np.repeat(np.arange(c.size), lam.shape[1])
        y = y2.reshape(-1)
        x0 = np.log(lam).reshape(-1)
        x2 = (np.log(lam) - 2.0 * np.log(sigma)[:, None]).reshape(-1)
        base_prediction = grouped_curve_predictions(x0, y, group, folds, "linear")
        ratio_prediction = grouped_curve_predictions(x2, y, group, folds, "linear")
        base = prediction_metrics(y, base_prediction)
        ratio = prediction_metrics(y, ratio_prediction)
        best = None
        for exponent in exponent_grid:
            x = (np.log(lam) - exponent * np.log(sigma)[:, None]).reshape(-1)
            prediction = grouped_curve_predictions(x, y, group, folds, "linear")
            metrics = prediction_metrics(y, prediction)
            if best is None or metrics["rmse"] < best["rmse"]:
                best = {"exponent": float(exponent), **metrics}
        assert best is not None
        rows.append(
            {
                "scale_definition": scale_name,
                "classes": int(c.size),
                "sigma_min": float(np.min(sigma)),
                "sigma_median": float(np.median(sigma)),
                "sigma_max": float(np.max(sigma)),
                "baseline_rmse": base["rmse"],
                "ratio_squared_rmse": ratio["rmse"],
                "ratio_squared_q2": ratio["q2"],
                "rmse_reduction_percent": float(100.0 * (1.0 - ratio["rmse"] / base["rmse"])),
                "best_exponent": best["exponent"],
                "best_rmse": best["rmse"],
            }
        )
    return rows


def stepwise_replication(
    results_root: Path,
    linearity: Dict[int, Dict],
    folds: int,
    exponent_grid: np.ndarray,
) -> Dict[str, float]:
    classes = []
    lambdas = []
    r2_values = []
    scales = []
    paths = sorted((results_root / "_shared" / "per_class").glob("class_*/trajectory_coefficients.npz"))
    for path in paths:
        cid = class_id(path)
        if cid not in linearity:
            continue
        with np.load(path, allow_pickle=False) as payload:
            state = np.asarray(payload["state_coeff"], dtype=np.float64)
        initial = state[:, 0, :] - np.mean(state[:, 0, :], axis=0, keepdims=True)
        final = state[:, -1, :] - np.mean(state[:, -1, :], axis=0, keepdims=True)
        correlation = np.sum(initial * final, axis=0) / np.sqrt(
            np.sum(initial**2, axis=0) * np.sum(final**2, axis=0)
        )
        basis_path = results_root / "_shared" / "basis_cache" / f"class_{cid:03d}_top10.npz"
        with np.load(basis_path, allow_pickle=False) as basis:
            lam = np.asarray(basis["lambda_top"], dtype=np.float64)
        classes.append(cid)
        lambdas.append(lam)
        r2_values.append(correlation**2)
        scales.append(linearity[cid]["scales"][PRIMARY_SCALE]["sigma"])
    lam = np.stack(lambdas)
    y2 = np.stack(r2_values)
    sigma = np.asarray(scales)
    group = np.repeat(np.arange(len(classes)), lam.shape[1])
    y = y2.reshape(-1)

    def evaluate(exponent: float) -> Dict[str, float]:
        x = (np.log(lam) - exponent * np.log(sigma)[:, None]).reshape(-1)
        prediction = grouped_curve_predictions(x, y, group, folds, "linear")
        return prediction_metrics(y, prediction)

    baseline = evaluate(0.0)
    ratio = evaluate(2.0)
    scanned = [{"exponent": float(value), **evaluate(float(value))} for value in exponent_grid]
    best = min(scanned, key=lambda row: row["rmse"])
    lambda_corr = fixed_rank_correlations(np.log(lam), y2)
    ratio_corr = fixed_rank_correlations(
        np.log(lam) - 2.0 * np.log(sigma)[:, None], y2
    )
    return {
        "classes": len(classes),
        "top_k": int(lam.shape[1]),
        "baseline_rmse": baseline["rmse"],
        "baseline_q2": baseline["q2"],
        "ratio_squared_rmse": ratio["rmse"],
        "ratio_squared_q2": ratio["q2"],
        "rmse_reduction_percent": float(100.0 * (1.0 - ratio["rmse"] / baseline["rmse"])),
        "best_exponent": best["exponent"],
        "best_rmse": best["rmse"],
        "lambda_fixed_rank_correlation_median": float(np.median(lambda_corr)),
        "ratio_fixed_rank_correlation_median": float(np.median(ratio_corr)),
    }


def finish(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)
    print(f"[figure] {path}", flush=True)


def plot_sigma_definition(
    linearity: Dict[int, Dict],
    sigmas: np.ndarray,
    figures: Path,
) -> None:
    classes = sorted(linearity)
    curves = np.stack([linearity[cid]["projected_score"] for cid in classes])
    scales = np.asarray(
        [linearity[cid]["scales"][PRIMARY_SCALE]["sigma"] for cid in classes]
    )
    halves_a = np.asarray([linearity[cid]["split_even_sigma"] for cid in classes])
    halves_b = np.asarray([linearity[cid]["split_odd_sigma"] for cid in classes])

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.4))
    for curve in curves:
        axes[0].plot(sigmas, curve, color="#5b8db8", alpha=0.12, linewidth=0.8)
    axes[0].plot(sigmas, np.median(curves, axis=0), color="#174f7a", linewidth=2.6)
    axes[0].set_xscale("log")
    axes[0].invert_xaxis()
    axes[0].set_xlabel(r"sampling noise $\sigma$ (reverse direction)")
    axes[0].set_ylabel("median top-10 projected additivity cosine")
    axes[0].set_title("Independent class-linearity trajectories")
    axes[0].grid(alpha=0.2)

    axes[1].hist(scales, bins=16, color="#4b8bb6", edgecolor="white")
    axes[1].axvline(np.median(scales), color="#b43737", linewidth=2)
    axes[1].set_xlabel(r"measured $\sigma_{L,c}$")
    axes[1].set_ylabel("classes")
    axes[1].set_title("Class-specific 50% departure scale")
    axes[1].grid(axis="y", alpha=0.2)

    finite = np.isfinite(halves_a) & np.isfinite(halves_b)
    correlation = np.corrcoef(np.log(halves_a[finite]), np.log(halves_b[finite]))[0, 1]
    low = float(min(np.min(halves_a[finite]), np.min(halves_b[finite])))
    high = float(max(np.max(halves_a[finite]), np.max(halves_b[finite])))
    axes[2].scatter(halves_a[finite], halves_b[finite], s=20, alpha=0.65, color="#24745c")
    axes[2].plot([low, high], [low, high], "--", color="black", linewidth=1)
    axes[2].set_xscale("log")
    axes[2].set_yscale("log")
    axes[2].set_xlabel("even-pair half estimate")
    axes[2].set_ylabel("odd-pair half estimate")
    axes[2].set_title(rf"Split-half reliability: $r={correlation:.3f}$")
    axes[2].grid(alpha=0.2)
    finish(fig, figures / "sigmaL_definition.png")


def plot_scaled_collapse(
    classes: np.ndarray,
    lambdas: np.ndarray,
    r2_values: np.ndarray,
    scales: np.ndarray,
    figures: Path,
) -> None:
    raw_x = np.log(lambdas)
    scaled_x = np.log(lambdas / scales[:, None] ** 2)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2), sharey=True)
    for axis, x, label, title in (
        (axes[0], raw_x, r"$\log\lambda_{c,i}$", "Raw eigenvalue"),
        (
            axes[1],
            scaled_x,
            r"$\log(\lambda_{c,i}/\sigma_{L,c}^2)$",
            "Class-linearity-scaled eigenvalue",
        ),
    ):
        for row_x, row_y in zip(x, r2_values):
            order = np.argsort(row_x)
            axis.plot(row_x[order], row_y[order], color="#5d8fb8", alpha=0.16, linewidth=0.8)
        flat_x = x.reshape(-1)
        flat_y = r2_values.reshape(-1)
        edges = np.quantile(flat_x, np.linspace(0.0, 1.0, 19))
        centres = []
        means = []
        for left, right in zip(edges[:-1], edges[1:]):
            mask = (flat_x >= left) & (flat_x <= right)
            centres.append(float(np.mean(flat_x[mask])))
            means.append(float(np.mean(flat_y[mask])))
        axis.plot(centres, means, "o-", color="#b52d2d", linewidth=2.4, markersize=4)
        axis.set_xlabel(label)
        axis.set_title(title)
        axis.grid(alpha=0.2)
    axes[0].set_ylabel(r"endpoint raw $R^2(q_i,a_i)$")
    fig.suptitle(f"Endpoint curves across {len(classes)} classes (independent 10,000-seed data)")
    finish(fig, figures / "raw_r2_sigmaL_collapse.png")


def plot_validation(
    summary: Dict,
    scan_rows: list[Dict],
    arrays: Dict[str, np.ndarray],
    null_rmse: np.ndarray,
    figures: Path,
) -> None:
    endpoint = summary["endpoint_primary"]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    for kind, color in (("linear", "#245d8c"), ("spline", "#a84a3a")):
        selected = [row for row in scan_rows if row["curve"] == kind]
        axes[0].plot(
            [row["exponent"] for row in selected],
            [row["rmse"] for row in selected],
            label=kind,
            color=color,
            linewidth=2,
        )
    axes[0].axvline(2.0, color="black", linestyle="--", linewidth=1.4, label=r"$\sigma_L^2$")
    axes[0].set_xlabel(r"exponent $\kappa$ in $\log\lambda-\kappa\log\sigma_L$")
    axes[0].set_ylabel("class-held-out RMSE")
    axes[0].set_title("Exponent scan")
    axes[0].legend(frameon=False)
    axes[0].grid(alpha=0.2)

    names = ["log lambda", "log rank", "ratio linear", "ratio spline"]
    keys = ["log_lambda_linear", "log_rank_linear", "ratio_linear", "ratio_spline"]
    values = [endpoint["models"][key]["rmse"] for key in keys]
    axes[1].bar(names, values, color=["#8395a7", "#a3adb8", "#3478a8", "#2a8a68"])
    axes[1].set_ylabel("class-held-out RMSE")
    axes[1].set_title("Universal endpoint predictor")
    axes[1].tick_params(axis="x", rotation=24)
    axes[1].grid(axis="y", alpha=0.2)

    actual = endpoint["permutation"]["actual_rmse"]
    axes[2].hist(null_rmse, bins=32, color="#b8c1ca", edgecolor="white")
    axes[2].axvline(actual, color="#b52d2d", linewidth=2.4, label="actual class assignment")
    axes[2].set_xlabel("RMSE after permuting class sigma_L")
    axes[2].set_ylabel("permutations")
    axes[2].set_title(rf"Assignment test: $p={endpoint['permutation']['one_sided_p']:.4g}$")
    axes[2].legend(frameon=False)
    axes[2].grid(axis="y", alpha=0.2)
    finish(fig, figures / "sigmaL_model_validation.png")


def run(args: argparse.Namespace) -> int:
    output_root = args.output_root.resolve()
    tables = output_root / "tables"
    figures = output_root / "figures"
    linearity, sigmas = load_linearity_scales(args.results_root.resolve())
    classes, lambdas, r2_values = load_endpoint(
        args.endpoint_root.resolve(), set(linearity), args.top_k
    )
    scales = np.asarray(
        [linearity[int(cid)]["scales"][PRIMARY_SCALE]["sigma"] for cid in classes]
    )
    if np.any(~np.isfinite(scales)):
        raise RuntimeError("primary sigma_L definition must be finite for every endpoint class")

    exponent_grid = np.round(
        np.arange(args.exponent_min, args.exponent_max + args.exponent_step / 2, args.exponent_step),
        10,
    )
    endpoint_summary, scan_rows, arrays, prediction_rows = endpoint_analysis(
        classes, lambdas, r2_values, scales, args.folds, exponent_grid
    )
    bootstrap = bootstrap_exponent(
        np.log(lambdas), np.log(scales), r2_values, args.bootstrap_draws, args.seed
    )
    permutation, null_rmse = permutation_test(
        np.log(lambdas), np.log(scales), r2_values, args.folds, args.permutation_draws, args.seed
    )
    endpoint_summary["bootstrap_implied_exponent"] = bootstrap
    endpoint_summary["permutation"] = permutation

    split_a = np.asarray([linearity[cid]["split_even_sigma"] for cid in sorted(linearity)])
    split_b = np.asarray([linearity[cid]["split_odd_sigma"] for cid in sorted(linearity)])
    split_valid = np.isfinite(split_a) & np.isfinite(split_b)
    all_scales = np.asarray(
        [linearity[cid]["scales"][PRIMARY_SCALE]["sigma"] for cid in sorted(linearity)]
    )
    sensitivity = sensitivity_analysis(
        classes, lambdas, r2_values, linearity, args.folds, exponent_grid
    )
    replication = stepwise_replication(
        args.results_root.resolve(), linearity, args.folds, exponent_grid
    )

    log_lambda = np.log(lambdas)
    log_sigma = np.log(scales)
    raw_coefficient = np.polyfit(log_lambda.reshape(-1), r2_values.reshape(-1), 1)
    raw_residual = r2_values - np.polyval(raw_coefficient, log_lambda)
    scaled_x = log_lambda - 2.0 * log_sigma[:, None]
    scaled_coefficient = np.polyfit(scaled_x.reshape(-1), r2_values.reshape(-1), 1)
    scaled_residual = r2_values - np.polyval(scaled_coefficient, scaled_x)

    summary = {
        "hypothesis": "raw R2_c,i = F(lambda_c,i / sigma_L,c^2)",
        "sigma_L_definition": {
            "source": "paper-style denoiser additivity, independent seed range 100000-101023",
            "score": "median top-10 projected cosine across 512 independent pairs",
            "boundary": "first high-noise-side 50% crossing from the mean of the first three steps to the class minimum",
            "classes_measured": len(linearity),
            "all_class_sigma_min": float(np.nanmin(all_scales)),
            "all_class_sigma_median": float(np.nanmedian(all_scales)),
            "all_class_sigma_max": float(np.nanmax(all_scales)),
            "split_half_log_correlation": float(
                np.corrcoef(np.log(split_a[split_valid]), np.log(split_b[split_valid]))[0, 1]
            ),
            "split_half_log_mae": float(
                np.mean(np.abs(np.log(split_a[split_valid]) - np.log(split_b[split_valid])))
            ),
        },
        "endpoint_data": {
            "classes": int(classes.size),
            "top_k": int(lambdas.shape[1]),
            "class_mode_rows": int(lambdas.size),
            "seed_range": "0-9999",
            "sigma_L_min": float(np.min(scales)),
            "sigma_L_median": float(np.median(scales)),
            "sigma_L_max": float(np.max(scales)),
        },
        "endpoint_primary": endpoint_summary,
        "class_residual_diagnostics": {
            "corr_log_sigma_L_with_mean_raw_R2": float(
                np.corrcoef(log_sigma, np.mean(r2_values, axis=1))[0, 1]
            ),
            "corr_log_sigma_L_with_log_lambda_model_class_residual": float(
                np.corrcoef(log_sigma, np.mean(raw_residual, axis=1))[0, 1]
            ),
            "log_lambda_class_mean_residual_std": float(np.std(np.mean(raw_residual, axis=1))),
            "scaled_ratio_class_mean_residual_std": float(
                np.std(np.mean(scaled_residual, axis=1))
            ),
        },
        "sensitivity": sensitivity,
        "stepwise_top10_replication": replication,
        "interpretation": {
            "supported": (
                "An independently measured class linearity scale materially improves raw endpoint R2 "
                "prediction, and the primary exponent is compatible with sigma_L squared."
            ),
            "not_supported": (
                "The scaled ratio is not a complete universal determinant; substantial held-out "
                "residual and definition sensitivity remain."
            ),
        },
    }

    class_rows = []
    endpoint_set = set(int(value) for value in classes)
    for cid in sorted(linearity):
        item = linearity[cid]
        row = {
            "class_idx": cid,
            "in_endpoint_57": int(cid in endpoint_set),
            "split_even_sigma": item["split_even_sigma"],
            "split_odd_sigma": item["split_odd_sigma"],
        }
        for name, estimate in item["scales"].items():
            row[f"{name}_sigma"] = estimate["sigma"]
            row[f"{name}_baseline"] = estimate["baseline"]
            row[f"{name}_minimum"] = estimate["minimum"]
        class_rows.append(row)

    write_json(output_root / "summary.json", summary)
    write_csv(tables / "class_sigmaL.csv", list(class_rows[0]), class_rows)
    write_csv(tables / "endpoint_scaled_predictions.csv", list(prediction_rows[0]), prediction_rows)
    write_csv(tables / "exponent_scan.csv", list(scan_rows[0]), scan_rows)
    write_csv(tables / "sensitivity.csv", list(sensitivity[0]), sensitivity)

    plot_sigma_definition(linearity, sigmas, figures)
    plot_scaled_collapse(classes, lambdas, r2_values, scales, figures)
    plot_validation(summary, scan_rows, arrays, null_rmse, figures)

    print(json.dumps(summary["endpoint_primary"], indent=2, sort_keys=True), flush=True)
    print(f"[summary] {output_root / 'summary.json'}", flush=True)
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT)
    parser.add_argument("--endpoint-root", type=Path, default=DEFAULT_ENDPOINT_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--exponent-min", type=float, default=-1.0)
    parser.add_argument("--exponent-max", type=float, default=4.0)
    parser.add_argument("--exponent-step", type=float, default=0.05)
    parser.add_argument("--bootstrap-draws", type=int, default=5000)
    parser.add_argument("--permutation-draws", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=20260902)
    return parser.parse_args()


if __name__ == "__main__":
    raise SystemExit(run(parse_args()))

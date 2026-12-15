#!/usr/bin/env python3
"""Test whether eigenmode decorrelation follows a shared log-SNR timeline.

For each class and PCA mode, this script measures

    R_i^2(sigma) = Corr^2(u_i^T epsilon, u_i^T(x_sigma - mu))

from the saved deterministic EDM trajectories.  It then compares a common
curve on log(sigma) against the predicted aligned coordinate

    log(sigma) - 0.5 log(lambda_i).

Because the final R^2 plateau varies by mode, the script tests both raw R^2
and the fraction of the final decorrelation accumulated by each state.
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


SCRIPT_DIR = Path('/path/to/workspace/Linear_CFG/edm/linearity_analysis/results_paper/scripts/source_snapshot/analyze_logsnr_collapse.py').parent
TRANSITION_FRACTIONS = (0.10, 0.25, 0.50, 0.75, 0.90)
SHIFT_COEFFICIENTS = np.linspace(0.0, 0.8, 33)
RANK_COLORS = plt.get_cmap("viridis")(np.linspace(0.05, 0.95, 10))


@dataclass(frozen=True)
class TrajectoryMetrics:
    class_ids: np.ndarray
    seeds: np.ndarray
    sigmas: np.ndarray
    eigenvalues: np.ndarray
    r2: np.ndarray
    progress: np.ndarray


def squared_correlation_to_initial(initial: np.ndarray, states: np.ndarray) -> np.ndarray:
    """Column-wise Corr^2(initial[:, i], states[:, step, i])."""
    q = np.asarray(initial, dtype=np.float64)
    y = np.asarray(states, dtype=np.float64)
    qc = q - q.mean(axis=0)
    yc = y - y.mean(axis=0, keepdims=True)
    covariance = np.mean(yc * qc[:, None, :], axis=0)
    variance_q = np.mean(qc**2, axis=0)
    variance_y = np.mean(yc**2, axis=0)
    denominator = variance_q[None, :] * variance_y
    return covariance**2 / np.where(denominator > 0.0, denominator, np.nan)


def discover_and_load(results_root: Path) -> TrajectoryMetrics:
    paths = sorted((results_root / "_shared" / "per_class").glob(
        "class_*/trajectory_coefficients.npz"
    ))
    if not paths:
        raise FileNotFoundError("no step-resolved trajectory caches found")

    class_ids = []
    eigenvalues = []
    r2_values = []
    reference_seeds = None
    reference_sigmas = None
    reference_shape = None

    for trajectory_path in paths:
        class_idx = int(trajectory_path.parent.name.split("_")[1])
        basis_path = trajectory_path.parent / "basis.npz"
        if not basis_path.is_file():
            raise FileNotFoundError(basis_path)

        with np.load(trajectory_path, allow_pickle=False) as payload:
            seeds = np.asarray(payload["seed"], dtype=np.int64)
            sigmas = np.asarray(payload["sigma"], dtype=np.float64)
            states = np.asarray(payload["state_coeff"], dtype=np.float64)
        with np.load(basis_path, allow_pickle=False) as basis:
            lam = np.asarray(basis["eigenvalues"], dtype=np.float64)
            mean_projection = np.asarray(basis["mean_projection"], dtype=np.float64)

        if states.shape != (seeds.size, sigmas.size, lam.size):
            raise ValueError(f"shape mismatch in {trajectory_path}: {states.shape}")
        if reference_shape is None:
            reference_shape = states.shape
            reference_seeds = seeds
            reference_sigmas = sigmas
        elif (
            states.shape != reference_shape
            or not np.array_equal(seeds, reference_seeds)
            or not np.array_equal(sigmas, reference_sigmas)
        ):
            raise ValueError(f"seed, sigma, or shape mismatch in {trajectory_path}")
        if sigmas[0] <= 0.0 or np.any(sigmas[:-1] <= 0.0) or sigmas[-1] != 0.0:
            raise ValueError("expected positive schedule followed by a single zero")

        # state[:, 0, i] = sigma_T q_i - u_i^T mu.  Construct q_i explicitly;
        # no Gaussian prediction, gain, or final-state information enters here.
        alignment = (states[:, 0, :] + mean_projection[None, :]) / sigmas[0]
        r2 = squared_correlation_to_initial(alignment, states)
        if not np.allclose(r2[0], 1.0, rtol=0.0, atol=2e-12):
            raise ValueError(f"initial state is not affine in q for class {class_idx}")

        class_ids.append(class_idx)
        eigenvalues.append(lam)
        r2_values.append(r2)

    r2_array = np.stack(r2_values, axis=0)
    final_loss = 1.0 - r2_array[:, -1:, :]
    if np.any(final_loss <= 0.0):
        raise ValueError("normalized decorrelation requires a positive final loss")
    progress = np.clip((1.0 - r2_array) / final_loss, 0.0, 1.0)
    progress[:, 0, :] = 0.0
    # Sampling noise creates tiny reversals.  The crossing statistic concerns
    # accumulated decorrelation, so use its monotone envelope.
    progress = np.maximum.accumulate(progress, axis=1)

    return TrajectoryMetrics(
        class_ids=np.asarray(class_ids, dtype=np.int64),
        seeds=np.asarray(reference_seeds, dtype=np.int64),
        sigmas=np.asarray(reference_sigmas, dtype=np.float64),
        eigenvalues=np.stack(eigenvalues, axis=0),
        r2=r2_array,
        progress=progress,
    )


def linear_fit(x: np.ndarray, y: np.ndarray) -> Dict[str, float]:
    slope, intercept = np.polyfit(x, y, 1)
    prediction = intercept + slope * x
    total = np.sum((y - y.mean()) ** 2)
    fit_r2 = 1.0 - np.sum((y - prediction) ** 2) / total
    return {"slope": float(slope), "intercept": float(intercept), "r2": float(fit_r2)}


def transition_rows(data: TrajectoryMetrics) -> list[Dict[str, float]]:
    rows: list[Dict[str, float]] = []
    for class_pos, class_idx in enumerate(data.class_ids):
        for rank_pos, lam in enumerate(data.eigenvalues[class_pos]):
            values = data.progress[class_pos, :, rank_pos]
            for fraction in TRANSITION_FRACTIONS:
                step = int(np.searchsorted(values, fraction, side="left"))
                if step <= 0 or step >= data.sigmas.size - 1:
                    continue
                before = float(values[step - 1])
                after = float(values[step])
                weight = (fraction - before) / max(after - before, 1e-15)
                log_sigma = (
                    (1.0 - weight) * np.log(data.sigmas[step - 1])
                    + weight * np.log(data.sigmas[step])
                )
                rows.append({
                    "class_idx": int(class_idx),
                    "rank": rank_pos + 1,
                    "lambda": float(lam),
                    "fraction": float(fraction),
                    "log_sigma_cross": float(log_sigma),
                    "sigma_cross": float(np.exp(log_sigma)),
                    "aligned_half": float(log_sigma - 0.5 * np.log(lam)),
                })
    return rows


def class_bootstrap_slope(
    log_lambda: np.ndarray,
    log_sigma: np.ndarray,
    class_ids: np.ndarray,
    draws: int = 2000,
) -> Tuple[float, float]:
    """Class-cluster bootstrap interval for the transition scaling exponent."""
    unique_classes = np.unique(class_ids)
    positions = {class_idx: np.flatnonzero(class_ids == class_idx) for class_idx in unique_classes}
    rng = np.random.default_rng(20260902)
    slopes = np.empty(draws, dtype=np.float64)
    for draw in range(draws):
        sampled = rng.choice(unique_classes, size=unique_classes.size, replace=True)
        selected = np.concatenate([positions[class_idx] for class_idx in sampled])
        slopes[draw] = np.polyfit(log_lambda[selected], log_sigma[selected], 1)[0]
    return float(np.percentile(slopes, 2.5)), float(np.percentile(slopes, 97.5))


def transition_summary(rows: Sequence[Dict[str, float]]) -> Dict[str, Dict[str, float]]:
    output: Dict[str, Dict[str, float]] = {}
    for fraction in TRANSITION_FRACTIONS:
        selected = [row for row in rows if row["fraction"] == fraction]
        log_lambda = np.asarray([np.log(row["lambda"]) for row in selected])
        log_sigma = np.asarray([row["log_sigma_cross"] for row in selected])
        aligned = log_sigma - 0.5 * log_lambda
        ranks = np.asarray([row["rank"] for row in selected])
        class_ids = np.asarray([row["class_idx"] for row in selected])
        within_rank = []
        for rank in np.unique(ranks):
            mask = ranks == rank
            within_rank.append(float(np.corrcoef(log_lambda[mask], log_sigma[mask])[0, 1]))
        fit = linear_fit(log_lambda, log_sigma)
        slope_low, slope_high = class_bootstrap_slope(log_lambda, log_sigma, class_ids)
        output[f"{fraction:.2f}"] = {
            "n": len(selected),
            **fit,
            "slope_class_bootstrap_p025": slope_low,
            "slope_class_bootstrap_p975": slope_high,
            "aligned_half_mean": float(np.mean(aligned)),
            "aligned_half_std": float(np.std(aligned)),
            "aligned_half_p10": float(np.percentile(aligned, 10)),
            "aligned_half_p90": float(np.percentile(aligned, 90)),
            "within_rank_correlation_median": float(np.median(within_rank)),
            "within_rank_correlation_min": float(np.min(within_rank)),
            "within_rank_correlation_max": float(np.max(within_rank)),
        }
    return output


def spline_design(
    x: np.ndarray,
    centre: float,
    scale: float,
    knots: np.ndarray,
) -> np.ndarray:
    z = (x - centre) / scale
    columns = [np.ones_like(z), z]
    columns.extend(np.maximum(z - knot, 0.0) for knot in knots)
    return np.column_stack(columns)


def grouped_curve_cv(
    x: np.ndarray,
    y: np.ndarray,
    class_position: np.ndarray,
    folds: int,
    n_knots: int = 12,
) -> Dict[str, float]:
    prediction = np.empty_like(y)
    for fold in range(folds):
        train = class_position % folds != fold
        test = ~train
        centre = float(np.median(x[train]))
        scale = float(np.std(x[train]))
        raw_knots = np.quantile(x[train], np.linspace(0.05, 0.95, n_knots))
        knots = np.unique((raw_knots - centre) / scale)
        train_design = spline_design(x[train], centre, scale, knots)
        coefficient, *_ = np.linalg.lstsq(train_design, y[train], rcond=None)
        prediction[test] = spline_design(x[test], centre, scale, knots) @ coefficient

    residual = prediction - y
    total = np.sum((y - y.mean()) ** 2)
    return {
        "rmse": float(np.sqrt(np.mean(residual**2))),
        "q2": float(1.0 - np.sum(residual**2) / total),
    }


def flattened_positive_states(
    data: TrajectoryMetrics,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n_classes, _, top_k = data.r2.shape
    n_positive = data.sigmas.size - 1
    shape = (n_classes, n_positive, top_k)
    class_position = np.broadcast_to(np.arange(n_classes)[:, None, None], shape).reshape(-1)
    rank_position = np.broadcast_to(np.arange(top_k)[None, None, :], shape).reshape(-1)
    log_sigma = np.broadcast_to(np.log(data.sigmas[:-1])[None, :, None], shape).reshape(-1)
    log_lambda = np.broadcast_to(np.log(data.eigenvalues)[:, None, :], shape).reshape(-1)
    rank_log_lambda = np.log(data.eigenvalues).mean(axis=0)
    log_lambda_rank_only = np.broadcast_to(
        rank_log_lambda[None, None, :], shape
    ).reshape(-1)
    return (
        class_position,
        rank_position,
        log_sigma,
        log_lambda,
        log_lambda_rank_only,
        data.r2[:, :-1, :].reshape(-1),
    )


def collapse_analysis(
    data: TrajectoryMetrics,
    folds: int,
) -> Tuple[Dict[str, Dict], list[Dict[str, float]]]:
    class_position, _, log_sigma, log_lambda, rank_log_lambda, raw_r2 = (
        flattened_positive_states(data)
    )
    progress = data.progress[:, :-1, :].reshape(-1)
    targets = {
        "raw_r2_all": (raw_r2, np.ones(raw_r2.size, dtype=bool)),
        "progress_all": (progress, np.ones(progress.size, dtype=bool)),
        "progress_active": (progress, (progress >= 0.05) & (progress <= 0.95)),
    }
    summary: Dict[str, Dict] = {}
    scan_rows: list[Dict[str, float]] = []

    for target_name, (target, mask) in targets.items():
        ci = class_position[mask]
        ls = log_sigma[mask]
        ll = log_lambda[mask]
        lr = rank_log_lambda[mask]
        y = target[mask]
        models = {
            "raw_log_sigma": ls,
            "rank_only_half_log_snr": ls - 0.5 * lr,
            "actual_half_log_snr": ls - 0.5 * ll,
        }
        target_summary = {
            name: grouped_curve_cv(x, y, ci, folds) for name, x in models.items()
        }

        best = None
        for coefficient in SHIFT_COEFFICIENTS:
            metrics = grouped_curve_cv(ls - coefficient * ll, y, ci, folds)
            row = {
                "target": target_name,
                "coefficient": float(coefficient),
                **metrics,
            }
            scan_rows.append(row)
            if best is None or metrics["rmse"] < best["rmse"]:
                best = {"coefficient": float(coefficient), **metrics}
        target_summary["best_actual_shift"] = best
        summary[target_name] = target_summary

    return summary, scan_rows


def write_csv(path: Path, fieldnames: Sequence[str], rows: Iterable[Dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def trajectory_rows(data: TrajectoryMetrics) -> Iterable[Dict]:
    for class_pos, class_idx in enumerate(data.class_ids):
        for step, sigma in enumerate(data.sigmas):
            for rank_pos, lam in enumerate(data.eigenvalues[class_pos]):
                positive = sigma > 0.0
                yield {
                    "class_idx": int(class_idx),
                    "rank": rank_pos + 1,
                    "lambda": float(lam),
                    "step": step,
                    "sigma": float(sigma),
                    "log_sigma": float(np.log(sigma)) if positive else "",
                    "aligned_half": (
                        float(np.log(sigma) - 0.5 * np.log(lam)) if positive else ""
                    ),
                    "r2_initial_to_state": float(data.r2[class_pos, step, rank_pos]),
                    "decorrelation_progress": float(data.progress[class_pos, step, rank_pos]),
                }


def rank_summary(data: TrajectoryMetrics) -> list[Dict[str, float]]:
    rows = []
    for rank_pos in range(data.eigenvalues.shape[1]):
        final = data.r2[:, -1, rank_pos]
        lam = data.eigenvalues[:, rank_pos]
        rows.append({
            "rank": rank_pos + 1,
            "lambda_mean": float(np.mean(lam)),
            "lambda_median": float(np.median(lam)),
            "final_r2_mean": float(np.mean(final)),
            "final_r2_median": float(np.median(final)),
            "final_r2_p10": float(np.percentile(final, 10)),
            "final_r2_p90": float(np.percentile(final, 90)),
        })
    return rows


def finish(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)
    print(f"[figure] {path}", flush=True)


def plot_raw_r2(data: TrajectoryMetrics, figures: Path) -> None:
    positive_sigmas = data.sigmas[:-1]
    log_sigma = np.log(positive_sigmas)
    mean_log_lambda = np.log(data.eigenvalues).mean(axis=0)
    mean_r2 = data.r2[:, :-1, :].mean(axis=0)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.5))
    for rank_pos in range(mean_r2.shape[1]):
        label = f"rank {rank_pos + 1}"
        axes[0].plot(log_sigma, mean_r2[:, rank_pos], color=RANK_COLORS[rank_pos], label=label)
        axes[1].plot(
            log_sigma - 0.5 * mean_log_lambda[rank_pos],
            mean_r2[:, rank_pos],
            color=RANK_COLORS[rank_pos],
            label=label,
        )
    axes[0].set_xlabel(r"$\log\sigma$")
    axes[0].set_title("Raw sampling time")
    axes[1].set_xlabel(r"$\log\sigma - \frac{1}{2}\log\lambda_i$")
    axes[1].set_title("Predicted log-SNR alignment")
    for ax in axes:
        ax.invert_xaxis()
        ax.set_ylim(0.74, 1.005)
        ax.set_ylabel(r"$R^2(u_i^\top x_T,\,a_i(\sigma))$")
        ax.grid(alpha=0.2)
    axes[1].legend(ncol=2, fontsize=8)
    fig.suptitle("Initial-mode memory along the real EDM trajectory")
    finish(fig, figures / "r2_curve_collapse.png")


def plot_progress(
    data: TrajectoryMetrics,
    best_coefficient: float,
    figures: Path,
) -> None:
    log_sigma = np.log(data.sigmas[:-1])
    mean_log_lambda = np.log(data.eigenvalues).mean(axis=0)
    mean_progress = data.progress[:, :-1, :].mean(axis=0)
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.5))
    shifts = (0.0, 0.5, best_coefficient)
    titles = (
        "Raw sampling time",
        r"Predicted shift: $\frac{1}{2}\log\lambda_i$",
        rf"Best shift: ${best_coefficient:.3f}\log\lambda_i$",
    )
    for ax, coefficient, title in zip(axes, shifts, titles):
        for rank_pos in range(mean_progress.shape[1]):
            x = log_sigma - coefficient * mean_log_lambda[rank_pos]
            ax.plot(x, mean_progress[:, rank_pos], color=RANK_COLORS[rank_pos])
        ax.invert_xaxis()
        ax.set_xlabel(
            r"$\log\sigma$" if coefficient == 0.0
            else rf"$\log\sigma - {coefficient:.3g}\log\lambda_i$"
        )
        ax.set_title(title)
        ax.set_ylim(-0.02, 1.02)
        ax.grid(alpha=0.2)
    axes[0].set_ylabel("fraction of final decorrelation accumulated")
    fig.suptitle("Timing collapse after removing the mode-dependent final plateau")
    finish(fig, figures / "decorrelation_progress_collapse.png")


def plot_transition_scaling(
    rows: Sequence[Dict[str, float]],
    summary: Dict[str, Dict[str, float]],
    figures: Path,
) -> None:
    fractions = (0.10, 0.50, 0.90)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    for ax, fraction in zip(axes, fractions):
        selected = [row for row in rows if row["fraction"] == fraction]
        x = np.asarray([np.log(row["lambda"]) for row in selected])
        y = np.asarray([row["log_sigma_cross"] for row in selected])
        rank = np.asarray([row["rank"] for row in selected])
        ax.scatter(x, y, c=RANK_COLORS[rank - 1], s=7, alpha=0.25, linewidths=0)
        fit = summary[f"{fraction:.2f}"]
        grid = np.linspace(x.min(), x.max(), 200)
        ax.plot(grid, fit["intercept"] + fit["slope"] * grid, color="#d62728", linewidth=2,
                label=rf"fit slope={fit['slope']:.3f}")
        reference_intercept = float(np.mean(y - 0.5 * x))
        ax.plot(grid, reference_intercept + 0.5 * grid, color="#444444", linestyle="--",
                linewidth=1.4, label="SNR prediction: slope=0.5")
        ax.set_xlabel(r"$\log\lambda_i$")
        ax.set_ylabel(r"$\log\sigma_{\mathrm{cross}}$")
        ax.set_title(f"{int(100 * fraction)}% of final decorrelation")
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)
    fig.suptitle(
        r"Does the decorrelation time scale as $\sigma_{cross} \propto \sqrt{\lambda_i}$?"
    )
    finish(fig, figures / "transition_scaling.png")


def plot_scan(rows: Sequence[Dict[str, float]], figures: Path) -> None:
    targets = (
        ("raw_r2_all", "raw $R^2$"),
        ("progress_active", "normalized decorrelation (active transition)"),
    )
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    for ax, (target, title) in zip(axes, targets):
        selected = [row for row in rows if row["target"] == target]
        coefficient = np.asarray([row["coefficient"] for row in selected])
        rmse = np.asarray([row["rmse"] for row in selected])
        best = int(np.argmin(rmse))
        ax.plot(coefficient, rmse, color="#1f77b4", linewidth=2)
        ax.axvline(0.5, color="#444444", linestyle="--", linewidth=1.3, label="SNR prediction")
        ax.scatter([coefficient[best]], [rmse[best]], color="#d62728", zorder=3,
                   label=f"best={coefficient[best]:.3f}")
        ax.set_xlabel(r"alignment coefficient $c$ in $\log\sigma-c\log\lambda_i$")
        ax.set_ylabel("class-held-out RMSE")
        ax.set_title(title)
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)
    fig.suptitle("Common-curve collapse as a function of the lambda shift")
    finish(fig, figures / "collapse_coefficient_scan.png")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description=__doc__.split("\n")[0],
    )
    parser.add_argument("--results-root", type=Path, default=SCRIPT_DIR / "results")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--folds", type=int, default=5)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    results_root = args.results_root.resolve()
    output_dir = (
        args.output_dir.resolve() if args.output_dir is not None
        else results_root / "logsnr_collapse"
    )
    tables = output_dir / "tables"
    figures = output_dir / "figures"

    data = discover_and_load(results_root)
    print(
        f"[load] classes={data.class_ids.size} seeds={data.seeds.size} "
        f"states={data.sigmas.size} ranks={data.eigenvalues.shape[1]}",
        flush=True,
    )
    crossings = transition_rows(data)
    crossing_summary = transition_summary(crossings)
    collapse_summary, scan_rows = collapse_analysis(data, args.folds)
    ranks = rank_summary(data)

    write_csv(
        tables / "r2_trajectories.csv",
        [
            "class_idx", "rank", "lambda", "step", "sigma", "log_sigma",
            "aligned_half", "r2_initial_to_state", "decorrelation_progress",
        ],
        trajectory_rows(data),
    )
    write_csv(
        tables / "transition_crossings.csv",
        [
            "class_idx", "rank", "lambda", "fraction", "log_sigma_cross",
            "sigma_cross", "aligned_half",
        ],
        crossings,
    )
    write_csv(
        tables / "collapse_coefficient_scan.csv",
        ["target", "coefficient", "rmse", "q2"],
        scan_rows,
    )
    write_csv(
        tables / "rank_summary.csv",
        [
            "rank", "lambda_mean", "lambda_median", "final_r2_mean",
            "final_r2_median", "final_r2_p10", "final_r2_p90",
        ],
        ranks,
    )

    summary = {
        "definition": {
            "r2": "Corr^2(u_i^T epsilon, u_i^T(x_sigma - mu)) across paired seeds",
            "aligned_coordinate": "log(sigma) - 0.5 log(lambda_i)",
            "progress": "monotone envelope of (1 - R2(sigma)) / (1 - R2(final))",
        },
        "dataset": {
            "class_count": int(data.class_ids.size),
            "classes": data.class_ids.tolist(),
            "seed_count": int(data.seeds.size),
            "seed_first": int(data.seeds[0]),
            "seed_last": int(data.seeds[-1]),
            "state_count": int(data.sigmas.size),
            "top_k": int(data.eigenvalues.shape[1]),
            "lambda_min": float(data.eigenvalues.min()),
            "lambda_max": float(data.eigenvalues.max()),
        },
        "class_held_out_curve_cv": collapse_summary,
        "transition_crossings": crossing_summary,
        "rank_summary": ranks,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, sort_keys=True)
        handle.write("\n")

    best = collapse_summary["progress_active"]["best_actual_shift"]["coefficient"]
    plot_raw_r2(data, figures)
    plot_progress(data, best, figures)
    plot_transition_scaling(crossings, crossing_summary, figures)
    plot_scan(scan_rows, figures)
    print(f"[output] {output_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

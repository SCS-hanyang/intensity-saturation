#!/usr/bin/env python3
"""Validate the analytic CPC guided trajectory against cached Gaussian models.

This script deliberately does not call a trained denoiser.  It compares the
analytic CPC formula, its same-grid diagonal Heun discretisation, and the full
non-commuting Gaussian CFG ODE built from cached means/covariances.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import re
import subprocess
import time
from pathlib import Path
from typing import Any, Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from cpc_metrics import column_norms, load_svd
from trajectory_metrics import (
    cpc_h,
    cpc_homogeneous_gain,
    edm_sigma_schedule,
    full_heun_adjoint_rows,
    full_heun_particular,
    integrate_continuous_mean_shift,
    prepare_resolvent,
    projected_eigenvalues,
    scalar_cpc_heun,
)


HERE = Path('/path/to/workspace/Linear_CFG/edm/cpc_basis_alignment/trajectory_validation.py').parent
DEFAULT_STATS_ROOT = Path("/path/to/outputs/Covariance_ImageNetGenerated")
DEFAULT_OUTPUT = HERE / "results" / "trajectory_validation"
CLASS_RE = re.compile(r"^class_(\d+)$")
COMPARISONS = (
    ("formula_full", "analytic CPC", "full Gaussian Heun"),
    ("diagonal_full", "CPC diagonal Heun", "full Gaussian Heun"),
    ("formula_diagonal", "analytic CPC", "CPC diagonal Heun"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description="Directly validate the analytic CPC trajectory without a trained model.",
    )
    parser.add_argument("--stats-root", type=Path, default=DEFAULT_STATS_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", choices=("float32", "float64"), default="float32")
    parser.add_argument("--classes", type=int, nargs="*", default=None)
    parser.add_argument("--max-classes", type=int, default=None)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--gammas", type=float, nargs="+", default=[1.0, 3.0, 5.0])
    parser.add_argument(
        "--checkpoint-indices",
        type=int,
        nargs="+",
        default=[7, 8, 9, 10, 11],
        help="Indices in the exact 32-step EDM schedule (sigma_T at index 0).",
    )
    parser.add_argument("--n-steps", type=int, default=32)
    parser.add_argument("--continuous-substeps", type=int, default=12000)
    parser.add_argument(
        "--resolvent-energy",
        type=float,
        default=0.99999,
        help="Frobenius energy retained in the resolvent correction at the lowest checkpoint.",
    )
    parser.add_argument("--max-resolvent-rank", type=int, default=4096)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--aggregate-only", action="store_true")
    args = parser.parse_args()
    if not args.stats_root.is_dir():
        parser.error(f"stats root does not exist: {args.stats_root}")
    if args.top_k <= 0:
        parser.error("top-k must be positive")
    if not args.gammas or any(g < 0 for g in args.gammas):
        parser.error("gammas must be non-negative")
    if not 0 < args.resolvent_energy <= 1:
        parser.error("resolvent-energy must lie in (0,1]")
    if args.max_resolvent_rank < args.top_k:
        parser.error("max-resolvent-rank must be at least top-k")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("CUDA was requested but is unavailable")
    checkpoints = sorted(set(args.checkpoint_indices))
    if checkpoints != args.checkpoint_indices:
        parser.error("checkpoint-indices must be sorted and unique")
    if checkpoints[0] <= 0 or checkpoints[-1] >= args.n_steps:
        parser.error("checkpoint-indices must be in [1, n_steps-1]")
    return args


def discover_classes(root: Path) -> list[int]:
    classes: list[int] = []
    for child in root.iterdir():
        match = CLASS_RE.match(child.name)
        if match and (child / "covariance.pt").is_file() and (child / "mean.pt").is_file():
            classes.append(int(match.group(1)))
    return sorted(classes)


def select_classes(args: argparse.Namespace) -> list[int]:
    available = discover_classes(args.stats_root)
    if args.classes:
        missing = sorted(set(args.classes) - set(available))
        if missing:
            raise FileNotFoundError(f"missing requested classes: {missing}")
        chosen = sorted(set(args.classes))
    else:
        chosen = available
    if args.max_classes is not None:
        chosen = chosen[: args.max_classes]
    if not chosen:
        raise RuntimeError("no classes selected")
    return chosen


def torch_load(path: Path) -> Any:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:  # pragma: no cover
        return torch.load(path, map_location="cpu")


def load_mean(path: Path, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    value = torch_load(path)
    if isinstance(value, dict):
        tensor_values = [v for v in value.values() if isinstance(v, torch.Tensor)]
        if len(tensor_values) != 1:
            raise TypeError(f"{path}: cannot identify mean tensor")
        value = tensor_values[0]
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{path}: expected a tensor mean")
    return value.reshape(-1).to(device=device, dtype=dtype).contiguous()


def jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(jsonable(value), indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"cannot write empty table: {path}")
    fieldnames: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                fieldnames.append(key)
                seen.add(key)
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def source_hash() -> str:
    digest = hashlib.sha256()
    for name in ("trajectory_validation.py", "trajectory_metrics.py", "trajectory_selftest.py"):
        digest.update(name.encode())
        digest.update((HERE / name).read_bytes())
    return digest.hexdigest()


def git_revision() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "-C", str(HERE), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def comparison_arrays(
    prediction_rows: torch.Tensor,
    prediction_shift: torch.Tensor,
    reference_rows: torch.Tensor,
    reference_shift: torch.Tensor,
    mu_c: torch.Tensor,
    sigma_t: float,
) -> dict[str, torch.Tensor]:
    """Exact per-rank errors for x_T~N(0,sigma_T^2 I), plus components."""
    row_diff = prediction_rows - reference_rows
    pred_norm_sq = prediction_rows.square().sum(dim=0)
    ref_norm_sq = reference_rows.square().sum(dim=0)
    diff_norm_sq = row_diff.square().sum(dim=0)
    dot = (prediction_rows * reference_rows).sum(dim=0)
    eps = torch.finfo(prediction_rows.dtype).tiny
    pred_bias = -(prediction_rows.T @ mu_c) + prediction_shift
    ref_bias = -(reference_rows.T @ mu_c) + reference_shift
    bias_diff = pred_bias - ref_bias
    reference_energy = sigma_t**2 * ref_norm_sq + ref_bias.square()
    total_error_energy = sigma_t**2 * diff_norm_sq + bias_diff.square()
    return {
        "prediction_row_norm_sq": pred_norm_sq,
        "reference_row_norm_sq": ref_norm_sq,
        "row_diff_norm_sq": diff_norm_sq,
        "row_dot": dot,
        "homogeneous_relative_error": torch.sqrt(diff_norm_sq / ref_norm_sq.clamp_min(eps)),
        "homogeneous_cosine": dot / torch.sqrt((pred_norm_sq * ref_norm_sq).clamp_min(eps)),
        "prediction_bias": pred_bias,
        "reference_bias": ref_bias,
        "bias_diff": bias_diff,
        "reference_energy": reference_energy,
        "total_error_energy": total_error_energy,
        "total_nrmse": torch.sqrt(total_error_energy / reference_energy.clamp_min(eps)),
        "mean_shift_diff_sq": (prediction_shift - reference_shift).square(),
        "prediction_shift_sq": prediction_shift.square(),
        "reference_shift_sq": reference_shift.square(),
    }


def prefix_value(arrays: dict[str, torch.Tensor], prefix: int) -> dict[str, float]:
    sl = slice(0, prefix)
    eps = torch.finfo(arrays["reference_energy"].dtype).tiny
    row_diff = arrays["row_diff_norm_sq"][sl].sum()
    ref_row = arrays["reference_row_norm_sq"][sl].sum()
    pred_row = arrays["prediction_row_norm_sq"][sl].sum()
    row_dot = arrays["row_dot"][sl].sum()
    total_error = arrays["total_error_energy"][sl].sum()
    reference_energy = arrays["reference_energy"][sl].sum()
    mean_diff = arrays["mean_shift_diff_sq"][sl].sum()
    reference_shift = arrays["reference_shift_sq"][sl].sum()
    symmetric_shift_denom = (
        torch.sqrt(arrays["prediction_shift_sq"][sl].sum())
        + torch.sqrt(reference_shift)
    ).clamp_min(eps)
    return {
        "homogeneous_relative_error": float(torch.sqrt(row_diff / ref_row.clamp_min(eps))),
        "homogeneous_cosine": float(row_dot / torch.sqrt((pred_row * ref_row).clamp_min(eps))),
        "total_nrmse": float(torch.sqrt(total_error / reference_energy.clamp_min(eps))),
        "mean_shift_relative_error": float(torch.sqrt(mean_diff / reference_shift.clamp_min(eps))),
        "mean_shift_symmetric_relative_error": float(2.0 * torch.sqrt(mean_diff) / symmetric_shift_denom),
        "mean_shift_abs_l2_error": float(torch.sqrt(mean_diff)),
        "bias_abs_l2_error": float(torch.linalg.vector_norm(arrays["bias_diff"][sl])),
        "reference_rms_l2": float(torch.sqrt(reference_energy)),
    }


def tensor_rows(anchor: torch.Tensor, gains: np.ndarray, dtype: torch.dtype) -> torch.Tensor:
    weights = torch.as_tensor(gains, device=anchor.device, dtype=dtype)
    return anchor * weights.unsqueeze(0)


@torch.no_grad()
def analyze_one_class(
    class_id: int,
    args: argparse.Namespace,
    device: torch.device,
    dtype: torch.dtype,
    sigmas: np.ndarray,
    unconditional,
    unconditional_mean: torch.Tensor,
    unconditional_norms: torch.Tensor,
    unconditional_resolvent,
) -> dict[str, Any]:
    started = time.time()
    class_dir = args.stats_root / f"class_{class_id}"
    conditional = load_svd(class_dir / "covariance.pt", device=device, dtype=dtype)
    conditional_mean = load_mean(class_dir / "mean.pt", device=device, dtype=dtype)
    if conditional.U.shape != unconditional.U.shape or conditional_mean.shape != unconditional_mean.shape:
        raise ValueError(f"class_{class_id}: conditional/unconditional dimensions differ")
    if args.top_k > conditional.U.shape[1]:
        raise ValueError("top-k exceeds covariance dimension")

    top = conditional.U[:, : args.top_k]
    top = top / torch.linalg.vector_norm(top, dim=0).clamp_min(torch.finfo(dtype).eps).unsqueeze(0)
    lambda_c = conditional.S[: args.top_k].double().cpu().numpy()
    lambda_uc_tensor = projected_eigenvalues(
        top, unconditional.U, unconditional.S, unconditional_norms
    )
    lambda_uc = lambda_uc_tensor.double().cpu().numpy()
    delta = conditional_mean - unconditional_mean
    delta_top = (top.T @ delta).double().cpu().numpy()
    min_sigma = float(sigmas[args.checkpoint_indices[-1]])
    conditional_resolvent = prepare_resolvent(
        conditional.U,
        conditional.S,
        min_sigma,
        args.resolvent_energy,
        args.max_resolvent_rank,
    )

    checkpoint_sigmas = sigmas[args.checkpoint_indices]
    continuous_base = cpc_homogeneous_gain(
        checkpoint_sigmas, lambda_c, lambda_uc, gamma=0.0, sigma_t=float(sigmas[0])
    )
    discrete_base, _ = scalar_cpc_heun(
        sigmas,
        args.checkpoint_indices,
        lambda_c,
        lambda_uc,
        gamma=0.0,
        delta=np.zeros_like(delta_top),
    )

    per_rank: list[dict[str, Any]] = []
    per_prefix: list[dict[str, Any]] = []
    gamma_records: list[dict[str, Any]] = []
    for gamma in args.gammas:
        analytic_gain = cpc_homogeneous_gain(
            checkpoint_sigmas, lambda_c, lambda_uc, gamma, sigma_t=float(sigmas[0])
        )
        analytic_shift = integrate_continuous_mean_shift(
            lambda_c,
            lambda_uc,
            gamma,
            delta_top,
            checkpoint_sigmas,
            sigma_t=float(sigmas[0]),
            n_substeps=args.continuous_substeps,
        )
        diagonal_gain, diagonal_shift = scalar_cpc_heun(
            sigmas,
            args.checkpoint_indices,
            lambda_c,
            lambda_uc,
            gamma,
            delta_top,
        )
        full_rows = full_heun_adjoint_rows(
            sigmas,
            args.checkpoint_indices,
            top,
            gamma,
            conditional_resolvent,
            unconditional_resolvent,
        )
        full_particular = full_heun_particular(
            sigmas,
            args.checkpoint_indices,
            gamma,
            delta,
            conditional_resolvent,
            unconditional_resolvent,
        )

        gamma_record: dict[str, Any] = {"gamma": gamma, "checkpoints": []}
        for cp_position, checkpoint in enumerate(args.checkpoint_indices):
            sigma = float(sigmas[checkpoint])
            formula_rows = tensor_rows(top, analytic_gain[cp_position], dtype)
            diagonal_rows = tensor_rows(top, diagonal_gain[cp_position], dtype)
            reference_rows = full_rows[checkpoint]
            formula_shift = torch.as_tensor(
                analytic_shift[cp_position], device=device, dtype=dtype
            )
            diagonal_shift_tensor = torch.as_tensor(
                diagonal_shift[cp_position], device=device, dtype=dtype
            )
            reference_shift = top.T @ full_particular[checkpoint]
            variants = {
                "analytic": (formula_rows, formula_shift),
                "diagonal": (diagonal_rows, diagonal_shift_tensor),
                "full": (reference_rows, reference_shift),
            }
            comparisons = {
                "formula_full": comparison_arrays(
                    *variants["analytic"], *variants["full"], conditional_mean, float(sigmas[0])
                ),
                "diagonal_full": comparison_arrays(
                    *variants["diagonal"], *variants["full"], conditional_mean, float(sigmas[0])
                ),
                "formula_diagonal": comparison_arrays(
                    *variants["analytic"], *variants["diagonal"], conditional_mean, float(sigmas[0])
                ),
            }
            h_values = cpc_h(sigma, lambda_c, lambda_uc, float(sigmas[0]))
            full_norm_sq = reference_rows.square().sum(dim=0).double().cpu().numpy()
            full_variance_ratio = full_norm_sq / np.maximum(discrete_base[cp_position] ** 2, 1e-300)
            formula_variance_ratio = np.maximum(h_values**gamma, 1e-300)
            diagonal_variance_ratio = np.maximum(
                diagonal_gain[cp_position] ** 2 / np.maximum(discrete_base[cp_position] ** 2, 1e-300),
                1e-300,
            )

            for rank in range(args.top_k):
                row: dict[str, Any] = {
                    "class_id": class_id,
                    "gamma": gamma,
                    "checkpoint_index": checkpoint,
                    "sigma": sigma,
                    "rank": rank + 1,
                    "lambda_c": lambda_c[rank],
                    "lambda_uc_projected": lambda_uc[rank],
                    "h": h_values[rank],
                    "analytic_gain": analytic_gain[cp_position, rank],
                    "diagonal_gain": diagonal_gain[cp_position, rank],
                    "analytic_mean_shift": analytic_shift[cp_position, rank],
                    "diagonal_mean_shift": diagonal_shift[cp_position, rank],
                    "full_mean_shift": float(reference_shift[rank]),
                    "formula_variance_ratio": formula_variance_ratio[rank],
                    "diagonal_variance_ratio": diagonal_variance_ratio[rank],
                    "full_variance_ratio": full_variance_ratio[rank],
                    "formula_full_abs_log_variance_ratio_error": abs(
                        math.log(formula_variance_ratio[rank]) - math.log(max(full_variance_ratio[rank], 1e-300))
                    ),
                    "diagonal_full_abs_log_variance_ratio_error": abs(
                        math.log(diagonal_variance_ratio[rank]) - math.log(max(full_variance_ratio[rank], 1e-300))
                    ),
                    "formula_full_variance_suppression_agreement": int(
                        (formula_variance_ratio[rank] <= 1.0) == (full_variance_ratio[rank] <= 1.0)
                    ),
                }
                for comparison_name, arrays in comparisons.items():
                    for metric in (
                        "homogeneous_relative_error",
                        "homogeneous_cosine",
                        "total_nrmse",
                        "prediction_bias",
                        "reference_bias",
                        "bias_diff",
                    ):
                        row[f"{comparison_name}_{metric}"] = float(arrays[metric][rank])
                    pred_shift = float(variants[
                        "analytic" if comparison_name.startswith("formula_") else "diagonal"
                    ][1][rank])
                    ref_key = "full" if comparison_name.endswith("_full") else "diagonal"
                    ref_shift = float(variants[ref_key][1][rank])
                    shift_diff = abs(pred_shift - ref_shift)
                    row[f"{comparison_name}_mean_shift_abs_error"] = shift_diff
                    row[f"{comparison_name}_mean_shift_symmetric_relative_error"] = (
                        2.0 * shift_diff / max(abs(pred_shift) + abs(ref_shift), 1e-30)
                    )
                per_rank.append(row)

            checkpoint_summary: dict[str, Any] = {
                "checkpoint_index": checkpoint,
                "sigma": sigma,
            }
            for prefix in range(1, args.top_k + 1):
                prefix_row: dict[str, Any] = {
                    "class_id": class_id,
                    "gamma": gamma,
                    "checkpoint_index": checkpoint,
                    "sigma": sigma,
                    "prefix_k": prefix,
                }
                for comparison_name, arrays in comparisons.items():
                    values = prefix_value(arrays, prefix)
                    for metric, value in values.items():
                        prefix_row[f"{comparison_name}_{metric}"] = value
                per_prefix.append(prefix_row)
                if prefix == args.top_k:
                    checkpoint_summary[f"top{args.top_k}"] = {
                        name: prefix_value(arrays, prefix) for name, arrays in comparisons.items()
                    }
            gamma_record["checkpoints"].append(checkpoint_summary)
        gamma_records.append(gamma_record)

    record = {
        "class_id": class_id,
        "elapsed_seconds": time.time() - started,
        "conditional_resolvent": {
            "rank": conditional_resolvent.rank,
            "correction_energy_capture": conditional_resolvent.correction_energy_capture,
            "tail_relative_frobenius": conditional_resolvent.tail_relative_frobenius,
            "top_gram_max_abs": conditional_resolvent.top_gram_max_abs,
        },
        "conditional_integrity": conditional.integrity,
        "projected_lambda_uc": lambda_uc,
        "gamma_summaries": gamma_records,
        "per_rank": per_rank,
        "per_prefix": per_prefix,
    }
    del conditional, conditional_mean, conditional_resolvent, top, delta
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return record


def load_class_records(output_dir: Path, classes: Iterable[int]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for class_id in classes:
        path = output_dir / "per_class" / f"class_{class_id}.json"
        if not path.is_file():
            raise FileNotFoundError(f"missing per-class result: {path}")
        records.append(json.loads(path.read_text()))
    return records


def grouped_values(
    rows: list[dict[str, Any]],
    metric: str,
    **filters: Any,
) -> np.ndarray:
    values = [
        float(row[metric])
        for row in rows
        if all(row[key] == value for key, value in filters.items())
    ]
    return np.asarray(values, dtype=np.float64)


def median_interval(values: np.ndarray) -> tuple[float, float, float]:
    if values.size == 0:
        return float("nan"), float("nan"), float("nan")
    return tuple(float(x) for x in np.quantile(values, [0.1, 0.5, 0.9]))


def plot_results(
    per_rank: list[dict[str, Any]],
    per_prefix: list[dict[str, Any]],
    args: argparse.Namespace,
    sigmas: np.ndarray,
) -> None:
    figure_dir = args.output_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    colors = plt.cm.viridis(np.linspace(0.1, 0.9, len(args.checkpoint_indices)))
    checkpoint_sigmas = [float(sigmas[i]) for i in args.checkpoint_indices]

    # Figure 1: total formula error for top-10 as sigma decreases.
    fig, axes = plt.subplots(1, len(args.gammas), figsize=(5 * len(args.gammas), 4), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, gamma in zip(axes, args.gammas):
        medians, lows, highs = [], [], []
        for sigma in checkpoint_sigmas:
            q10, med, q90 = median_interval(grouped_values(
                per_prefix,
                "formula_full_total_nrmse",
                gamma=gamma,
                sigma=sigma,
                prefix_k=args.top_k,
            ))
            lows.append(q10); medians.append(med); highs.append(q90)
        ax.plot(checkpoint_sigmas, medians, marker="o", label="median")
        ax.fill_between(checkpoint_sigmas, lows, highs, alpha=0.22, label="10--90% classes")
        ax.set_xscale("log"); ax.set_xlim(max(checkpoint_sigmas) * 1.03, min(checkpoint_sigmas) * 0.97)
        ax.set_title(rf"$\gamma={gamma:g}$"); ax.set_xlabel(r"$\sigma$ (trajectory direction $\rightarrow$)")
        ax.grid(alpha=0.25)
    axes[0].set_ylabel(f"top-{args.top_k} total NRMSE: analytic vs full")
    axes[0].legend(frameon=False)
    fig.tight_layout(); fig.savefig(figure_dir / "fig01_top10_total_nrmse.png", dpi=180); plt.close(fig)

    # Figure 2: individual-rank total error.
    fig, axes = plt.subplots(1, len(args.gammas), figsize=(5 * len(args.gammas), 4), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, gamma in zip(axes, args.gammas):
        for color, sigma in zip(colors, checkpoint_sigmas):
            medians = [
                median_interval(grouped_values(
                    per_rank,
                    "formula_full_total_nrmse",
                    gamma=gamma,
                    sigma=sigma,
                    rank=rank,
                ))[1]
                for rank in range(1, args.top_k + 1)
            ]
            ax.plot(range(1, args.top_k + 1), medians, marker="o", ms=3, color=color, label=f"{sigma:.3g}")
        ax.set_title(rf"$\gamma={gamma:g}$"); ax.set_xlabel("conditional eigenvector rank")
        ax.set_xticks(range(1, args.top_k + 1)); ax.grid(alpha=0.25)
    axes[0].set_ylabel("median per-rank total NRMSE")
    axes[-1].legend(title=r"$\sigma$", frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(figure_dir / "fig02_rankwise_total_nrmse.png", dpi=180); plt.close(fig)

    # Figure 3: error decomposition.
    fig, axes = plt.subplots(1, len(args.gammas), figsize=(5 * len(args.gammas), 4), sharey=True)
    axes = np.atleast_1d(axes)
    styles = {
        "formula_diagonal": ("continuous vs grid (discretisation)", "--"),
        "diagonal_full": ("diagonal vs full (CPC)", "-."),
        "formula_full": ("continuous vs full (total)", "-"),
    }
    for ax, gamma in zip(axes, args.gammas):
        for comparison, (label, linestyle) in styles.items():
            medians = [median_interval(grouped_values(
                per_prefix,
                f"{comparison}_total_nrmse",
                gamma=gamma,
                sigma=sigma,
                prefix_k=args.top_k,
            ))[1] for sigma in checkpoint_sigmas]
            ax.plot(checkpoint_sigmas, medians, marker="o", linestyle=linestyle, label=label)
        ax.set_xscale("log"); ax.set_xlim(max(checkpoint_sigmas) * 1.03, min(checkpoint_sigmas) * 0.97)
        ax.set_title(rf"$\gamma={gamma:g}$"); ax.set_xlabel(r"$\sigma$"); ax.grid(alpha=0.25)
    axes[0].set_ylabel(f"median top-{args.top_k} total NRMSE")
    axes[-1].legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(figure_dir / "fig03_error_decomposition.png", dpi=180); plt.close(fig)

    # Figure 4: particular mean-shift error.
    fig, axes = plt.subplots(1, len(args.gammas), figsize=(5 * len(args.gammas), 4), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, gamma in zip(axes, args.gammas):
        for comparison, label in (
            ("formula_full", "analytic vs full"),
            ("diagonal_full", "diagonal vs full"),
            ("formula_diagonal", "analytic vs diagonal"),
        ):
            medians = [median_interval(grouped_values(
                per_prefix,
                f"{comparison}_mean_shift_symmetric_relative_error",
                gamma=gamma,
                sigma=sigma,
                prefix_k=args.top_k,
            ))[1] for sigma in checkpoint_sigmas]
            ax.plot(checkpoint_sigmas, medians, marker="o", label=label)
        ax.set_xscale("log"); ax.set_xlim(max(checkpoint_sigmas) * 1.03, min(checkpoint_sigmas) * 0.97)
        ax.set_title(rf"$\gamma={gamma:g}$"); ax.set_xlabel(r"$\sigma$"); ax.grid(alpha=0.25)
    axes[0].set_ylabel("median symmetric relative mean-shift error")
    axes[-1].legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(figure_dir / "fig04_mean_shift_error.png", dpi=180); plt.close(fig)

    # Figure 5: rank/sigma heatmap of variance-ratio error.
    fig, axes = plt.subplots(1, len(args.gammas), figsize=(5 * len(args.gammas), 4.3), sharey=True)
    axes = np.atleast_1d(axes)
    matrices: list[np.ndarray] = []
    for gamma in args.gammas:
        matrix = np.array([
            [median_interval(grouped_values(
                per_rank,
                "formula_full_abs_log_variance_ratio_error",
                gamma=gamma,
                sigma=sigma,
                rank=rank,
            ))[1] for rank in range(1, args.top_k + 1)]
            for sigma in checkpoint_sigmas
        ])
        matrices.append(matrix)
    vmax = max(float(np.nanquantile(matrix, 0.95)) for matrix in matrices)
    for ax, gamma, matrix in zip(axes, args.gammas, matrices):
        image = ax.imshow(matrix, aspect="auto", cmap="magma", vmin=0, vmax=max(vmax, 1e-12))
        ax.set_title(rf"$\gamma={gamma:g}$"); ax.set_xlabel("conditional eigenvector rank")
        ax.set_xticks(range(args.top_k)); ax.set_xticklabels(range(1, args.top_k + 1))
        ax.set_yticks(range(len(checkpoint_sigmas))); ax.set_yticklabels([f"{s:.3g}" for s in checkpoint_sigmas])
    axes[0].set_ylabel(r"$\sigma$")
    fig.colorbar(image, ax=axes.tolist(), shrink=0.82, label="median |log variance-ratio error|")
    fig.subplots_adjust(left=0.07, right=0.91, bottom=0.13, top=0.9, wspace=0.2)
    fig.savefig(figure_dir / "fig05_variance_gain_error.png", dpi=180); plt.close(fig)


def build_summary(
    records: list[dict[str, Any]],
    per_rank: list[dict[str, Any]],
    per_prefix: list[dict[str, Any]],
    args: argparse.Namespace,
    sigmas: np.ndarray,
) -> dict[str, Any]:
    checkpoint_sigmas = [float(sigmas[i]) for i in args.checkpoint_indices]
    table: list[dict[str, Any]] = []
    for gamma in args.gammas:
        for sigma in checkpoint_sigmas:
            row: dict[str, Any] = {"gamma": gamma, "sigma": sigma}
            for comparison, _, _ in COMPARISONS:
                values = grouped_values(
                    per_prefix,
                    f"{comparison}_total_nrmse",
                    gamma=gamma,
                    sigma=sigma,
                    prefix_k=args.top_k,
                )
                q10, median, q90 = median_interval(values)
                row[f"{comparison}_total_nrmse_q10"] = q10
                row[f"{comparison}_total_nrmse_median"] = median
                row[f"{comparison}_total_nrmse_q90"] = q90
            mean_values = grouped_values(
                per_prefix,
                "formula_full_mean_shift_symmetric_relative_error",
                gamma=gamma,
                sigma=sigma,
                prefix_k=args.top_k,
            )
            row["formula_full_mean_shift_symmetric_relative_error_median"] = median_interval(mean_values)[1]
            var_values = grouped_values(
                per_rank,
                "formula_full_abs_log_variance_ratio_error",
                gamma=gamma,
                sigma=sigma,
            )
            row["formula_full_abs_log_variance_ratio_error_median_all_ranks_classes"] = median_interval(var_values)[1]
            table.append(row)
    conditional_capture = np.array([
        record["conditional_resolvent"]["correction_energy_capture"] for record in records
    ])
    conditional_rank = np.array([record["conditional_resolvent"]["rank"] for record in records])
    return {
        "scope": {
            "trained_model_used": False,
            "classes": len(records),
            "top_k": args.top_k,
            "gammas": args.gammas,
            "checkpoint_indices": args.checkpoint_indices,
            "checkpoint_sigmas": checkpoint_sigmas,
            "comparison_definitions": {
                "formula_full": "continuous analytic CPC formula vs same-grid full non-commuting Gaussian Heun",
                "diagonal_full": "same-grid CPC-diagonal Gaussian Heun vs same-grid full non-commuting Gaussian Heun",
                "formula_diagonal": "continuous analytic CPC formula vs same-grid CPC-diagonal Gaussian Heun",
            },
        },
        "resolvent_approximation": {
            "target": args.resolvent_energy,
            "max_rank": args.max_resolvent_rank,
            "conditional_capture_min": float(conditional_capture.min()),
            "conditional_capture_median": float(np.median(conditional_capture)),
            "conditional_rank_min": int(conditional_rank.min()),
            "conditional_rank_median": float(np.median(conditional_rank)),
            "conditional_rank_max": int(conditional_rank.max()),
        },
        "topk_table": table,
    }


def write_summary_markdown(summary: dict[str, Any], path: Path) -> None:
    scope = summary["scope"]
    lines = [
        "# Direct CPC trajectory validation",
        "",
        f"- Trained denoiser/model used: **{scope['trained_model_used']}**",
        f"- Classes: **{scope['classes']}**; top-k: **{scope['top_k']}**",
        "- Sigma checkpoints: " + ", ".join(f"{x:.6g}" for x in scope["checkpoint_sigmas"]),
        "- `formula_full`: continuous analytic formula vs full non-commuting Gaussian Heun.",
        "- `diagonal_full`: CPC assumption error on the identical discrete grid.",
        "- `formula_diagonal`: continuous-form vs 32-step discretisation error.",
        "",
        "## Top-k expected trajectory error",
        "",
        "All NRMSE values are exact expectations under x_T ~ N(0, sigma_T^2 I), not Monte Carlo estimates.",
        "",
        "| gamma | sigma | formula/full median | formula/full 90% | diagonal/full median | formula/diagonal median | mean-shift symmetric median |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary["topk_table"]:
        lines.append(
            f"| {row['gamma']:g} | {row['sigma']:.6g} | "
            f"{row['formula_full_total_nrmse_median']:.5f} | "
            f"{row['formula_full_total_nrmse_q90']:.5f} | "
            f"{row['diagonal_full_total_nrmse_median']:.5f} | "
            f"{row['formula_diagonal_total_nrmse_median']:.5f} | "
            f"{row['formula_full_mean_shift_symmetric_relative_error_median']:.5f} |"
        )
    approx = summary["resolvent_approximation"]
    lines += [
        "",
        "## Numerical reference quality",
        "",
        f"The full resolvent correction retained at least {approx['conditional_capture_min']:.8f} "
        f"of its squared Frobenius energy over conditional classes. The selected conditional rank "
        f"ranged from {approx['conditional_rank_min']} to {approx['conditional_rank_max']}.",
        "",
        "See `metric_definitions.md` for the equations and `figures/` for the five views.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def aggregate(args: argparse.Namespace, classes: list[int], sigmas: np.ndarray) -> None:
    records = load_class_records(args.output_dir, classes)
    per_rank = [row for record in records for row in record["per_rank"]]
    per_prefix = [row for record in records for row in record["per_prefix"]]
    write_csv(args.output_dir / "per_rank_metrics.csv", per_rank)
    write_csv(args.output_dir / "per_prefix_metrics.csv", per_prefix)
    summary = build_summary(records, per_rank, per_prefix, args, sigmas)
    atomic_json(args.output_dir / "summary.json", summary)
    write_summary_markdown(summary, args.output_dir / "summary.md")
    plot_results(per_rank, per_prefix, args, sigmas)


def main() -> None:
    args = parse_args()
    classes = select_classes(args)
    sigmas = edm_sigma_schedule(args.n_steps)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "per_class").mkdir(exist_ok=True)
    if args.aggregate_only:
        aggregate(args, classes, sigmas)
        print(f"Aggregated {len(classes)} classes into {args.output_dir}")
        return

    device = torch.device(args.device)
    dtype = torch.float32 if args.dtype == "float32" else torch.float64
    unconditional_path = args.stats_root / "uncond" / "covariance.pt"
    unconditional = load_svd(unconditional_path, device=device, dtype=dtype)
    unconditional_mean = load_mean(args.stats_root / "uncond" / "mean.pt", device, dtype)
    unconditional_norms = column_norms(unconditional.U)
    min_sigma = float(sigmas[args.checkpoint_indices[-1]])
    unconditional_resolvent = prepare_resolvent(
        unconditional.U,
        unconditional.S,
        min_sigma,
        args.resolvent_energy,
        args.max_resolvent_rank,
    )
    run_meta = {
        "started_unix": time.time(),
        "hostname": platform.node(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "dtype": args.dtype,
        "classes": classes,
        "gammas": args.gammas,
        "n_steps": args.n_steps,
        "checkpoint_indices": args.checkpoint_indices,
        "checkpoint_sigmas": sigmas[args.checkpoint_indices],
        "continuous_substeps": args.continuous_substeps,
        "trained_model_used": False,
        "source_hash": source_hash(),
        "git_revision": git_revision(),
        "unconditional_resolvent": {
            "rank": unconditional_resolvent.rank,
            "correction_energy_capture": unconditional_resolvent.correction_energy_capture,
            "tail_relative_frobenius": unconditional_resolvent.tail_relative_frobenius,
            "top_gram_max_abs": unconditional_resolvent.top_gram_max_abs,
        },
    }
    atomic_json(args.output_dir / "run_meta.json", run_meta)

    for position, class_id in enumerate(classes, start=1):
        output_path = args.output_dir / "per_class" / f"class_{class_id}.json"
        if output_path.exists() and not args.overwrite:
            print(f"[{position}/{len(classes)}] class {class_id}: existing result, skipped", flush=True)
            continue
        record = analyze_one_class(
            class_id,
            args,
            device,
            dtype,
            sigmas,
            unconditional,
            unconditional_mean,
            unconditional_norms,
            unconditional_resolvent,
        )
        atomic_json(output_path, record)
        print(
            f"[{position}/{len(classes)}] class {class_id}: {record['elapsed_seconds']:.2f}s, "
            f"resolvent rank={record['conditional_resolvent']['rank']}",
            flush=True,
        )

    aggregate(args, classes, sigmas)
    run_meta["finished_unix"] = time.time()
    run_meta["elapsed_seconds"] = run_meta["finished_unix"] - run_meta["started_unix"]
    atomic_json(args.output_dir / "run_meta.json", run_meta)
    print(f"Completed {len(classes)} classes; results: {args.output_dir}")


if __name__ == "__main__":
    main()

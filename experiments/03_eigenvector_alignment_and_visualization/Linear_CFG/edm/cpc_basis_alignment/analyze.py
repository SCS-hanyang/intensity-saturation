#!/usr/bin/env python3
"""Run the ImageNet-64 conditional/unconditional CPC alignment experiment.

All covariance caches are read-only.  Per-class checkpoints, aggregate tables,
figures, and a compact interpretation are written below ``--output-dir``.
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
import sys
import time
from pathlib import Path
from typing import Any, Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from cpc_metrics import (
    column_norms,
    directional_offdiag_from_overlap,
    load_svd,
    lowrank_commutator_from_overlap,
    rank_for_frobenius_energy,
    topk_alignment_metrics,
)


HERE = Path('/path/to/workspace/Linear_CFG/edm/cpc_basis_alignment/analyze.py').parent
DEFAULT_STATS_ROOT = Path("/path/to/outputs/Covariance_ImageNetGenerated")
DEFAULT_OUTPUT = HERE / "results"
CLASS_RE = re.compile(r"^class_(\d+)$")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description="Measure the common-principal-components approximation across cached ImageNet covariances.",
    )
    parser.add_argument("--stats-root", type=Path, default=DEFAULT_STATS_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", choices=("float32", "float64"), default="float32")
    parser.add_argument("--classes", type=int, nargs="*", default=None)
    parser.add_argument("--max-classes", type=int, default=None)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--expanded-k", type=int, default=50)
    parser.add_argument("--sigmas", type=float, nargs="+", default=[80.0, 20.0, 8.2816])
    parser.add_argument(
        "--fro-energy",
        type=float,
        default=0.99999,
        help="Squared-Frobenius spectral energy retained by global metrics.",
    )
    parser.add_argument("--max-global-rank", type=int, default=2048)
    parser.add_argument(
        "--cluster-gap",
        type=float,
        default=0.01,
        help="Adjacent relative eigengap below which vectors are treated as one non-identifiable cluster.",
    )
    parser.add_argument("--random-pairs", type=int, default=100)
    parser.add_argument("--bootstrap-draws", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=20260824)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--aggregate-only", action="store_true")
    parser.add_argument(
        "--skip-directional-full",
        action="store_true",
        help="Skip the two O(d^2 r) full-basis off-diagonal diagnostics (smoke tests only).",
    )
    args = parser.parse_args()
    if not args.stats_root.is_dir():
        parser.error(f"stats root does not exist: {args.stats_root}")
    if args.top_k <= 0 or args.expanded_k < args.top_k:
        parser.error("top-k must be positive and expanded-k must be >= top-k")
    if not 0 < args.fro_energy <= 1:
        parser.error("fro-energy must lie in (0,1]")
    if args.max_global_rank < args.top_k:
        parser.error("max-global-rank must be >= top-k")
    if args.max_classes is not None and args.max_classes <= 0:
        parser.error("max-classes must be positive")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("CUDA was requested but is unavailable")
    return args


def discover_classes(root: Path) -> list[int]:
    found: list[int] = []
    for child in root.iterdir():
        match = CLASS_RE.match(child.name)
        if not (match and child.is_dir()):
            continue
        if (child / "covariance.pt").is_file() and (child / "mean.pt").is_file():
            found.append(int(match.group(1)))
    return sorted(found)


def select_classes(args: argparse.Namespace) -> list[int]:
    available = discover_classes(args.stats_root)
    if args.classes:
        missing = sorted(set(args.classes) - set(available))
        if missing:
            raise FileNotFoundError(f"requested classes missing covariance caches: {missing}")
        chosen = sorted(set(args.classes))
    else:
        chosen = available
    if args.max_classes is not None:
        chosen = chosen[: args.max_classes]
    if not chosen:
        raise RuntimeError("no classes selected")
    return chosen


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
    temporary.write_text(json.dumps(jsonable(value), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def atomic_npz(path: Path, arrays: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    os.replace(temporary, path)


def file_record(path: Path) -> dict[str, Any]:
    stat = path.stat()
    return {"path": str(path.resolve()), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def source_hash() -> str:
    digest = hashlib.sha256()
    for path in (HERE / "analyze.py", HERE / "cpc_metrics.py", HERE / "selftest.py"):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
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


def extended_integrity(U: torch.Tensor, norms: torch.Tensor, seed: int) -> dict[str, float]:
    d = U.shape[1]
    sample_k = min(128, d)
    rng = np.random.default_rng(seed)
    random_indices = np.sort(rng.choice(d, size=sample_k, replace=False))
    indices = torch.as_tensor(random_indices, dtype=torch.long, device=U.device)
    X = U[:, indices] / norms[indices].unsqueeze(0)
    gram = X.T @ X
    eye = torch.eye(sample_k, device=U.device, dtype=gram.dtype)
    return {
        "column_norm_min": float(norms.min()),
        "column_norm_mean": float(norms.mean()),
        "column_norm_max": float(norms.max()),
        "random_normalized_gram_max_abs": float((gram - eye).abs().max()),
    }


def _directional_placeholder() -> dict[str, float | str]:
    return {
        "point": "not_computed",
        "lower": "not_computed",
        "upper": "not_computed",
        "tail_fro_ratio": "not_computed",
        "fro_capture": "not_computed",
        "parseval_mean": "not_computed",
        "parseval_min": "not_computed",
        "parseval_max": "not_computed",
    }


@torch.no_grad()
def analyze_one_class(
    class_id: int,
    args: argparse.Namespace,
    device: torch.device,
    dtype: torch.dtype,
    unconditional,
    unconditional_norms: torch.Tensor,
    unconditional_rank: int,
    unconditional_capture: float,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    started = time.time()
    class_path = args.stats_root / f"class_{class_id}" / "covariance.pt"
    conditional = load_svd(class_path, device=device, dtype=dtype)
    Uc, Sc = conditional.U, conditional.S
    Uu, Su = unconditional.U, unconditional.S
    if Uc.shape != Uu.shape:
        raise ValueError(f"class_{class_id}: conditional/unconditional dimensions differ")
    norms_c = column_norms(Uc)
    rank_c, capture_c = rank_for_frobenius_energy(Sc, args.fro_energy, args.max_global_rank)

    # Normalized overlaps use the cached eigenvector directions while correcting
    # the systematic sub-unit column norms documented for these files.
    M: torch.Tensor
    if args.skip_directional_full:
        M = (Uu[:, :unconditional_rank].T @ Uc[:, :rank_c])
        M = M / unconditional_norms[:unconditional_rank].unsqueeze(1)
        M = M / norms_c[:rank_c].unsqueeze(0)
        cond_in_uncond = _directional_placeholder()
        uncond_in_cond = _directional_placeholder()
        reciprocity = float("nan")
    else:
        W_c_in_u = Uu.T @ (Uc[:, :rank_c] / norms_c[:rank_c].unsqueeze(0))
        W_c_in_u = W_c_in_u / unconditional_norms.unsqueeze(1)
        cond_in_uncond = directional_offdiag_from_overlap(W_c_in_u, Sc, rank_c)
        M = W_c_in_u[:unconditional_rank, :rank_c].clone()
        del W_c_in_u

        W_u_in_c = Uc.T @ (
            Uu[:, :unconditional_rank] / unconditional_norms[:unconditional_rank].unsqueeze(0)
        )
        W_u_in_c = W_u_in_c / norms_c.unsqueeze(1)
        uncond_in_cond = directional_offdiag_from_overlap(W_u_in_c, Su, unconditional_rank)
        reciprocity = float((M - W_u_in_c[:rank_c, :unconditional_rank].T).abs().max())
        del W_u_in_c

    commutator = lowrank_commutator_from_overlap(
        M,
        Su,
        Sc,
        unconditional_rank,
        rank_c,
    )
    del M

    top, arrays = topk_alignment_metrics(
        U_c=Uc,
        S_c=Sc,
        U_uc=Uu,
        S_uc=Su,
        top_k=args.top_k,
        expanded_k=args.expanded_k,
        sigmas=args.sigmas,
        cluster_gap=args.cluster_gap,
    )

    metrics: dict[str, Any] = {
        "class_id": class_id,
        "dimension": Uc.shape[0],
        "covariance_file": file_record(class_path),
        "elapsed_seconds": time.time() - started,
        "conditional_integrity": {
            **conditional.integrity,
            **extended_integrity(Uc, norms_c, args.seed + class_id),
        },
        "unconditional_integrity": unconditional.integrity,
        "global": {
            "conditional_rank": rank_c,
            "conditional_fro_capture": capture_c,
            "unconditional_rank": unconditional_rank,
            "unconditional_fro_capture": unconditional_capture,
            "commutator": commutator,
            "conditional_in_unconditional_offdiag": cond_in_uncond,
            "unconditional_in_conditional_offdiag": uncond_in_cond,
            "overlap_reciprocity_max_abs": reciprocity,
        },
        "topk": top,
    }
    del Uc, Sc, norms_c, conditional
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return metrics, arrays


def flatten_class_row(record: dict[str, Any]) -> dict[str, Any]:
    g = record["global"]
    t = record["topk"]
    row: dict[str, Any] = {
        "class_id": record["class_id"],
        "elapsed_seconds": record["elapsed_seconds"],
        "commutator_point": g["commutator"]["point"],
        "commutator_lower": g["commutator"]["lower"],
        "commutator_upper": g["commutator"]["upper"],
        "conditional_rank": g["conditional_rank"],
        "conditional_fro_capture": g["conditional_fro_capture"],
        "unconditional_rank": g["unconditional_rank"],
        "unconditional_fro_capture": g["unconditional_fro_capture"],
        "conditional_in_unconditional_offdiag": g["conditional_in_unconditional_offdiag"]["point"],
        "conditional_in_unconditional_offdiag_lower": g["conditional_in_unconditional_offdiag"]["lower"],
        "conditional_in_unconditional_offdiag_upper": g["conditional_in_unconditional_offdiag"]["upper"],
        "unconditional_in_conditional_offdiag": g["unconditional_in_conditional_offdiag"]["point"],
        "unconditional_in_conditional_offdiag_lower": g["unconditional_in_conditional_offdiag"]["lower"],
        "unconditional_in_conditional_offdiag_upper": g["unconditional_in_conditional_offdiag"]["upper"],
        "top10_subspace_overlap": t["subspace_overlap"],
        "principal_angle_mean_deg": t["principal_angle_mean_deg"],
        "principal_angle_rms_deg": t["principal_angle_rms_deg"],
        "principal_angle_max_deg": t["principal_angle_max_deg"],
        "capture_uncond_top10_of_conditional": t["capture_uncond_topk_of_conditional"],
        "capture_conditional_top10_of_uncond": t["capture_conditional_topk_of_uncond"],
        "conditional_top_gram_max_abs": record["conditional_integrity"]["top_gram_max_abs"],
        "conditional_random_gram_max_abs": record["conditional_integrity"]["random_normalized_gram_max_abs"],
    }
    for sigma, values in t["operator"].items():
        for key, value in values.items():
            row[f"sigma_{sigma}_{key}"] = value
    return row


def rank_rows(record: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for direction, key in (
        ("conditional_in_unconditional", "individual_conditional"),
        ("unconditional_in_conditional", "individual_unconditional"),
    ):
        for item in record["topk"][key]:
            rows.append({"class_id": record["class_id"], "direction": direction, **item})
    return rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"cannot write empty table: {path}")
    fields = sorted({key for row in rows for key in row})
    preferred = [key for key in ("class_id", "direction", "rank") if key in fields]
    fields = preferred + [key for key in fields if key not in preferred]
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def numeric(values: Iterable[Any]) -> np.ndarray:
    out: list[float] = []
    for value in values:
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if np.isfinite(number):
            out.append(number)
    return np.asarray(out, dtype=np.float64)


def summarize_vector(values: Iterable[Any], bootstrap_draws: int, rng: np.random.Generator) -> dict[str, float]:
    x = numeric(values)
    if x.size == 0:
        return {key: float("nan") for key in ("n", "mean", "median", "q10", "q25", "q75", "q90", "min", "max", "median_ci_low", "median_ci_high")}
    if bootstrap_draws > 0:
        indices = rng.integers(0, x.size, size=(bootstrap_draws, x.size))
        medians = np.median(x[indices], axis=1)
        ci_low, ci_high = np.quantile(medians, [0.025, 0.975])
    else:
        ci_low = ci_high = np.nan
    return {
        "n": int(x.size),
        "mean": float(x.mean()),
        "median": float(np.median(x)),
        "q10": float(np.quantile(x, 0.10)),
        "q25": float(np.quantile(x, 0.25)),
        "q75": float(np.quantile(x, 0.75)),
        "q90": float(np.quantile(x, 0.90)),
        "min": float(x.min()),
        "max": float(x.max()),
        "median_ci_low": float(ci_low),
        "median_ci_high": float(ci_high),
    }


def operator_column(sigma: float) -> str:
    return f"sigma_{sigma:.6g}_c_in_u_diagonal_action_error"


def aggregate_summary(
    records: list[dict[str, Any]],
    class_rows: list[dict[str, Any]],
    rank_table: list[dict[str, Any]],
    args: argparse.Namespace,
    random_pair_overlap: np.ndarray,
) -> dict[str, Any]:
    rng = np.random.default_rng(args.seed + 991)
    metric_columns = [
        "commutator_point",
        "commutator_upper",
        "conditional_in_unconditional_offdiag",
        "unconditional_in_conditional_offdiag",
        "top10_subspace_overlap",
        "principal_angle_mean_deg",
        "principal_angle_max_deg",
        "capture_uncond_top10_of_conditional",
        "capture_conditional_top10_of_uncond",
    ] + [operator_column(sigma) for sigma in args.sigmas]
    metrics = {
        column: summarize_vector((row.get(column) for row in class_rows), args.bootstrap_draws, rng)
        for column in metric_columns
    }
    conditional_rank_rows = [row for row in rank_table if row["direction"] == "conditional_in_unconditional"]
    rank_summary: dict[str, Any] = {}
    for rank in range(1, args.top_k + 1):
        subset = [row for row in conditional_rank_rows if int(row["rank"]) == rank]
        rank_summary[str(rank)] = {
            key: summarize_vector((row[key] for row in subset), args.bootstrap_draws, rng)
            for key in ("same_rank_cosine", "best_other_cosine", "other_cluster_overlap", "eigenvector_leakage")
        }

    low_sigma = min(args.sigmas)
    op = metrics[operator_column(low_sigma)]
    if op["median"] <= 0.05 and op["q90"] <= 0.10:
        verdict = "operationally_tight_top10"
    elif op["median"] <= 0.10 and op["q90"] <= 0.20:
        verdict = "useful_but_approximate_top10"
    else:
        verdict = "not_tight_top10"

    return {
        "n_classes": len(records),
        "class_ids": [int(record["class_id"]) for record in records],
        "metrics": metrics,
        "conditional_rank_summary": rank_summary,
        "baselines": {
            "haar_expected_top10_overlap": args.top_k / records[0]["dimension"],
            "random_conditional_pair_top10_overlap": summarize_vector(
                random_pair_overlap, args.bootstrap_draws, rng
            ),
        },
        "decision": {
            "sigma": low_sigma,
            "rule": "tight if median diagonal-action error <=5% and class q90 <=10%; approximate if <=10% and <=20%",
            "verdict": verdict,
        },
    }


def load_arrays(output_dir: Path, class_id: int) -> dict[str, np.ndarray]:
    path = output_dir / "per_class" / f"class_{class_id}.npz"
    with np.load(path) as obj:
        return {key: obj[key] for key in obj.files}


def random_pair_baseline(
    records: list[dict[str, Any]],
    output_dir: Path,
    pair_count: int,
    seed: int,
) -> np.ndarray:
    bases = [load_arrays(output_dir, int(record["class_id"]))["conditional_topk_basis"] for record in records]
    if len(bases) < 2 or pair_count <= 0:
        return np.asarray([], dtype=np.float64)
    rng = np.random.default_rng(seed)
    scores = []
    for _ in range(pair_count):
        i, j = rng.choice(len(bases), size=2, replace=False)
        singular = np.linalg.svd(bases[i].T @ bases[j], compute_uv=False)
        scores.append(float(np.mean(np.square(np.clip(singular, 0, 1)))))
    return np.asarray(scores, dtype=np.float64)


def plot_global(rows: list[dict[str, Any]], output: Path) -> None:
    ids = np.asarray([int(row["class_id"]) for row in rows])
    comm = numeric(row["commutator_point"] for row in rows)
    lower = numeric(row["commutator_lower"] for row in rows)
    upper = numeric(row["commutator_upper"] for row in rows)
    order = np.argsort(comm)
    x = np.arange(len(order))
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    axes[0].plot(x, comm[order], color="black", lw=1.2, label="truncated estimate")
    axes[0].fill_between(x, lower[order], upper[order], color="tab:blue", alpha=0.25, label="spectral-tail interval")
    axes[0].set_xlabel("classes sorted by commutator")
    axes[0].set_ylabel("normalized commutator")
    axes[0].set_title("Full covariance CPC violation")
    axes[0].grid(alpha=0.25)
    axes[0].legend(fontsize=8)

    c_u = numeric(row["conditional_in_unconditional_offdiag"] for row in rows)
    u_c = numeric(row["unconditional_in_conditional_offdiag"] for row in rows)
    if c_u.size == len(rows) and u_c.size == len(rows):
        axes[1].scatter(c_u, u_c, s=20, alpha=0.75)
        lim = max(float(c_u.max()), float(u_c.max())) * 1.04
        axes[1].plot([0, lim], [0, lim], "k--", lw=0.8)
        for i in np.argsort(comm)[-3:]:
            axes[1].annotate(str(ids[i]), (c_u[i], u_c[i]), fontsize=7)
        axes[1].set_xlabel(r"offdiag($\Sigma_c$ in $U_{uc}$)")
        axes[1].set_ylabel(r"offdiag($\Sigma_{uc}$ in $U_c$)")
        axes[1].set_title("Directional full-basis residuals")
        axes[1].grid(alpha=0.25)
    else:
        axes[1].text(0.5, 0.5, "Directional metrics were skipped", ha="center", va="center")
        axes[1].set_axis_off()
    fig.tight_layout()
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_top10(records: list[dict[str, Any]], rows: list[dict[str, Any]], output: Path) -> None:
    overlap = numeric(row["top10_subspace_overlap"] for row in rows)
    cap_uc = numeric(row["capture_uncond_top10_of_conditional"] for row in rows)
    cap_c = numeric(row["capture_conditional_top10_of_uncond"] for row in rows)
    angles = np.stack([np.asarray(record["topk_arrays"]["principal_angles_deg"]) for record in records])
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    axes[0].hist(overlap, bins=18, color="tab:blue", alpha=0.8)
    axes[0].axvline(np.median(overlap), color="black", ls="--", label=f"median={np.median(overlap):.3f}")
    axes[0].set_xlabel(r"$A_{10}$")
    axes[0].set_ylabel("class count")
    axes[0].set_title("Top-10 subspace overlap")
    axes[0].legend(fontsize=8)
    q25, med, q75 = np.quantile(angles, [0.25, 0.5, 0.75], axis=0)
    x = np.arange(1, angles.shape[1] + 1)
    axes[1].plot(x, med, marker="o", color="tab:red")
    axes[1].fill_between(x, q25, q75, color="tab:red", alpha=0.2)
    axes[1].set_xlabel("principal-angle index")
    axes[1].set_ylabel("degrees")
    axes[1].set_title("Principal angles (median and IQR)")
    axes[1].grid(alpha=0.25)
    axes[2].scatter(cap_uc, cap_c, s=22, alpha=0.75)
    axes[2].axvline(1, color="black", lw=0.7)
    axes[2].axhline(1, color="black", lw=0.7)
    axes[2].set_xlabel("uncond top-10 captures cond")
    axes[2].set_ylabel("cond top-10 captures uncond")
    axes[2].set_title("Cross variance capture")
    axes[2].grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_individual(rank_table: list[dict[str, Any]], class_ids: list[int], top_k: int, output: Path) -> None:
    rows = [row for row in rank_table if row["direction"] == "conditional_in_unconditional"]
    ranks = np.arange(1, top_k + 1)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    for key, label, color in (
        ("same_rank_cosine", "same-rank", "tab:gray"),
        ("best_other_cosine", "best full-basis match", "tab:blue"),
        ("other_cluster_overlap", "matched cluster overlap", "tab:green"),
    ):
        values = np.asarray([[float(row[key]) for row in rows if int(row["rank"]) == rank] for rank in ranks])
        q10, med, q90 = np.quantile(values, [0.1, 0.5, 0.9], axis=1)
        axes[0].plot(ranks, med, marker="o", label=label, color=color)
        axes[0].fill_between(ranks, q10, q90, color=color, alpha=0.12)
    axes[0].set_ylim(0, 1.03)
    axes[0].set_xlabel("conditional PC rank")
    axes[0].set_ylabel("alignment")
    axes[0].set_title("Individual direction matching")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.25)

    leakage = np.asarray(
        [[float(row["eigenvector_leakage"]) for row in rows if int(row["rank"]) == rank] for rank in ranks]
    )
    q10, med, q90 = np.quantile(leakage, [0.1, 0.5, 0.9], axis=1)
    axes[1].plot(ranks, med, marker="o", color="tab:red")
    axes[1].fill_between(ranks, q10, q90, color="tab:red", alpha=0.2)
    axes[1].set_xlabel("conditional PC rank")
    axes[1].set_ylabel("bounded eigenvector leakage")
    axes[1].set_title("Is each conditional PC an uncond eigenvector?")
    axes[1].grid(alpha=0.25)

    matrix = np.empty((len(class_ids), top_k), dtype=np.float64)
    for ci, class_id in enumerate(class_ids):
        subset = sorted(
            (row for row in rows if int(row["class_id"]) == class_id),
            key=lambda row: int(row["rank"]),
        )
        matrix[ci] = [float(row["eigenvector_leakage"]) for row in subset]
    image = axes[2].imshow(matrix, aspect="auto", cmap="viridis", vmin=0, vmax=min(1, np.quantile(matrix, 0.98)))
    axes[2].set_xlabel("conditional PC rank")
    axes[2].set_ylabel("class (sorted ID)")
    axes[2].set_title("Class × rank leakage")
    axes[2].set_xticks(np.arange(top_k), np.arange(1, top_k + 1))
    fig.colorbar(image, ax=axes[2], fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_operator(rows: list[dict[str, Any]], sigmas: list[float], output: Path) -> None:
    values = [numeric(row[operator_column(sigma)] for row in rows) for sigma in sigmas]
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.boxplot(values, tick_labels=[f"{sigma:g}" for sigma in sigmas], showfliers=False)
    for i, x in enumerate(values, start=1):
        jitter = np.linspace(-0.08, 0.08, x.size)
        ax.scatter(np.full(x.size, i) + jitter, x, s=8, alpha=0.25)
    ax.axhline(0.05, color="tab:green", ls="--", lw=1, label="5%")
    ax.axhline(0.10, color="tab:red", ls="--", lw=1, label="10%")
    ax.set_xlabel(r"noise level $\sigma$")
    ax.set_ylabel("top-10 diagonal-action relative error")
    ax.set_title("Operational CPC error in the linear denoiser")
    ax.grid(alpha=0.25, axis="y")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_representatives(records: list[dict[str, Any]], output_dir: Path) -> None:
    scores = np.asarray([record["topk"]["subspace_overlap"] for record in records])
    order = np.argsort(scores)
    chosen = [order[0], order[len(order) // 2], order[-1]]
    labels = ["lowest", "median", "highest"]
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.8))
    for ax, idx, label in zip(axes, chosen, labels):
        record = records[int(idx)]
        matrix = record["topk_arrays"]["overlap_topk"]
        image = ax.imshow(matrix, cmap="magma", vmin=0, vmax=1)
        ax.set_title(f"{label}: class {record['class_id']}\n$A_{{10}}$={scores[idx]:.3f}")
        ax.set_xlabel("unconditional rank")
        ax.set_ylabel("conditional rank")
    fig.colorbar(image, ax=axes, fraction=0.025, pad=0.03)
    fig.savefig(output_dir, dpi=180, bbox_inches="tight")
    plt.close(fig)


def write_summary_markdown(path: Path, summary: dict[str, Any]) -> None:
    metrics = summary["metrics"]
    decision = summary["decision"]
    lines = [
        "# CPC basis alignment result summary",
        "",
        f"- Classes: {summary['n_classes']}",
        f"- Operational verdict: `{decision['verdict']}` at sigma={decision['sigma']:g}",
        "",
        "| Metric | Median | IQR | 10–90% |",
        "|---|---:|---:|---:|",
    ]
    labels = {
        "commutator_point": "Normalized commutator (truncated point)",
        "commutator_upper": "Normalized commutator (tail upper bound)",
        "conditional_in_unconditional_offdiag": "Conditional covariance offdiag in unconditional basis",
        "unconditional_in_conditional_offdiag": "Unconditional covariance offdiag in conditional basis",
        "top10_subspace_overlap": "Top-10 subspace overlap",
        "principal_angle_mean_deg": "Mean principal angle (deg)",
        "principal_angle_max_deg": "Maximum principal angle (deg)",
        "capture_uncond_top10_of_conditional": "Uncond top-10 capture of conditional",
        "capture_conditional_top10_of_uncond": "Cond top-10 capture of unconditional",
    }
    for key, label in labels.items():
        item = metrics[key]
        lines.append(
            f"| {label} | {item['median']:.5g} | {item['q25']:.5g}–{item['q75']:.5g} | "
            f"{item['q10']:.5g}–{item['q90']:.5g} |"
        )
    lines += ["", "## Noise-level operator error", "", "| sigma | Median | Class q90 |", "|---:|---:|---:|"]
    sigma_columns = sorted(
        (key for key in metrics if key.startswith("sigma_") and key.endswith("diagonal_action_error")),
        key=lambda key: -float(key.split("_")[1]),
    )
    for key in sigma_columns:
        sigma = key.split("_")[1]
        item = metrics[key]
        lines.append(f"| {sigma} | {item['median']:.5g} | {item['q90']:.5g} |")
    lines += [
        "",
        "The commutator is the primary degeneracy-invariant whole-covariance test. ",
        "Directional off-diagonal scores are saved as diagnostics and should be read with the stored-basis numerical floor.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def aggregate(output_dir: Path, args: argparse.Namespace, selected: list[int]) -> dict[str, Any]:
    records: list[dict[str, Any]] = []
    for class_id in selected:
        json_path = output_dir / "per_class" / f"class_{class_id}.json"
        npz_path = output_dir / "per_class" / f"class_{class_id}.npz"
        if not (json_path.is_file() and npz_path.is_file()):
            raise FileNotFoundError(f"missing per-class result for class_{class_id}")
        record = json.loads(json_path.read_text(encoding="utf-8"))
        record["topk_arrays"] = load_arrays(output_dir, class_id)
        records.append(record)
    records.sort(key=lambda record: int(record["class_id"]))

    class_rows = [flatten_class_row(record) for record in records]
    rank_table = [row for record in records for row in rank_rows(record)]
    write_csv(output_dir / "per_class_metrics.csv", class_rows)
    write_csv(output_dir / "per_rank_metrics.csv", rank_table)

    random_pairs = random_pair_baseline(records, output_dir, args.random_pairs, args.seed + 123)
    summary = aggregate_summary(records, class_rows, rank_table, args, random_pairs)
    atomic_json(output_dir / "summary.json", summary)
    write_summary_markdown(output_dir / "summary.md", summary)

    figures = output_dir / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    plot_global(class_rows, figures / "global_covariance_alignment.png")
    plot_top10(records, class_rows, figures / "top10_subspace_alignment.png")
    plot_individual(rank_table, [int(r["class_id"]) for r in records], args.top_k, figures / "top10_individual_alignment.png")
    plot_operator(class_rows, args.sigmas, figures / "operator_error_by_sigma.png")
    plot_representatives(records, figures / "representative_overlap_heatmaps.png")
    return summary


def run() -> None:
    args = parse_args()
    selected = select_classes(args)
    output_dir = args.output_dir.resolve()
    per_class_dir = output_dir / "per_class"
    output_dir.mkdir(parents=True, exist_ok=True)
    per_class_dir.mkdir(parents=True, exist_ok=True)

    if args.aggregate_only:
        summary = aggregate(output_dir, args, selected)
        print(json.dumps(summary["decision"], indent=2))
        return

    device = torch.device(args.device)
    dtype = torch.float32 if args.dtype == "float32" else torch.float64
    torch.set_float32_matmul_precision("high")
    if device.type == "cuda":
        torch.cuda.set_device(device)

    uncond_path = args.stats_root / "uncond" / "covariance.pt"
    if not uncond_path.is_file():
        raise FileNotFoundError(uncond_path)
    print(f"[load] unconditional covariance: {uncond_path}", flush=True)
    unconditional = load_svd(uncond_path, device=device, dtype=dtype)
    uncond_norms = column_norms(unconditional.U)
    rank_u, capture_u = rank_for_frobenius_energy(
        unconditional.S, args.fro_energy, args.max_global_rank
    )
    unconditional.integrity.update(extended_integrity(unconditional.U, uncond_norms, args.seed))
    print(
        f"[info] {len(selected)} classes, d={unconditional.U.shape[0]}, "
        f"uncond global rank={rank_u} (capture={capture_u:.7f})",
        flush=True,
    )

    run_meta = {
        "started_at_unix": time.time(),
        "command": sys.argv,
        "stats_root": str(args.stats_root.resolve()),
        "output_dir": str(output_dir),
        "classes": selected,
        "parameters": vars(args),
        "unconditional_file": file_record(uncond_path),
        "source_sha256": source_hash(),
        "git_revision": git_revision(),
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "unconditional_integrity": unconditional.integrity,
    }
    atomic_json(output_dir / "run_meta.json", run_meta)

    for position, class_id in enumerate(selected, start=1):
        json_path = per_class_dir / f"class_{class_id}.json"
        npz_path = per_class_dir / f"class_{class_id}.npz"
        if json_path.is_file() and npz_path.is_file() and not args.overwrite:
            print(f"[{position:03d}/{len(selected):03d}] class_{class_id}: resume skip", flush=True)
            continue
        print(f"[{position:03d}/{len(selected):03d}] class_{class_id}: start", flush=True)
        metrics, arrays = analyze_one_class(
            class_id,
            args,
            device,
            dtype,
            unconditional,
            uncond_norms,
            rank_u,
            capture_u,
        )
        atomic_json(json_path, metrics)
        atomic_npz(npz_path, arrays)
        print(
            f"[{position:03d}/{len(selected):03d}] class_{class_id}: "
            f"J={metrics['global']['commutator']['point']:.4f} "
            f"A10={metrics['topk']['subspace_overlap']:.4f} "
            f"time={metrics['elapsed_seconds']:.1f}s",
            flush=True,
        )

    summary = aggregate(output_dir, args, selected)
    run_meta["completed_at_unix"] = time.time()
    run_meta["elapsed_seconds"] = run_meta["completed_at_unix"] - run_meta["started_at_unix"]
    run_meta["decision"] = summary["decision"]
    atomic_json(output_dir / "run_meta.json", run_meta)
    print(f"[done] results: {output_dir}")
    print(json.dumps(summary["decision"], indent=2))


if __name__ == "__main__":
    run()


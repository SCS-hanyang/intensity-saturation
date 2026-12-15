"""Numerical kernels for conditional/unconditional covariance alignment.

The cached covariances are stored as full SVD tuples ``(U, S, Vh)``.  The
files were produced for symmetric PSD covariance matrices, so throughout this
module ``U`` is treated as the eigenvector matrix and ``S`` as the descending
eigenvalue spectrum.  The cache is float32 and the stored bases are only
approximately orthonormal; callers should report the integrity diagnostics
returned by :func:`load_svd` alongside alignment scores.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch


@dataclass
class SVDCache:
    U: torch.Tensor
    S: torch.Tensor
    integrity: dict[str, float]


def _torch_load(path: Path) -> Any:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:  # pragma: no cover - compatibility with older torch.
        return torch.load(path, map_location="cpu")


def load_svd(
    path: str | Path,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
    integrity_k: int = 10,
) -> SVDCache:
    """Load one cache, retain U/S, and measure inexpensive factor diagnostics."""
    path = Path(path)
    obj = _torch_load(path)
    if not (isinstance(obj, (tuple, list)) and len(obj) == 3):
        raise TypeError(f"{path}: expected an (U, S, Vh) tuple")
    U_cpu, S_cpu, Vh_cpu = obj
    if U_cpu.ndim != 2 or S_cpu.ndim != 1 or Vh_cpu.ndim != 2:
        raise ValueError(f"{path}: malformed SVD shapes")
    d, r = U_cpu.shape
    if d != r or S_cpu.numel() != d or Vh_cpu.shape != (d, d):
        raise ValueError(
            f"{path}: expected a full square decomposition, got "
            f"U={tuple(U_cpu.shape)}, S={tuple(S_cpu.shape)}, Vh={tuple(Vh_cpu.shape)}"
        )
    k = min(integrity_k, d)
    U_head = U_cpu[:, :k].double()
    gram = U_head.T @ U_head
    eye = torch.eye(k, dtype=torch.float64)
    integrity = {
        "dimension": float(d),
        "top_gram_max_abs": float((gram - eye).abs().max()),
        "top_uvh_max_abs": float((Vh_cpu[:k].double() - U_head.T).abs().max()),
        "top_column_norm_min": float(torch.linalg.vector_norm(U_head, dim=0).min()),
        "top_column_norm_max": float(torch.linalg.vector_norm(U_head, dim=0).max()),
        "negative_eigenvalue_count": float((S_cpu < 0).sum()),
    }
    # Vh duplicates U^T to cache precision and costs another ~0.6 GB at d=12288.
    del obj, Vh_cpu, U_head, gram, eye
    U = U_cpu.to(device=device, dtype=dtype, non_blocking=True).contiguous()
    S = S_cpu.to(device=device, dtype=dtype, non_blocking=True).contiguous()
    del U_cpu, S_cpu
    return SVDCache(U=U, S=S, integrity=integrity)


def column_norms(U: torch.Tensor) -> torch.Tensor:
    return torch.linalg.vector_norm(U, dim=0).clamp_min(torch.finfo(U.dtype).eps)


def normalized_columns(U: torch.Tensor, k: int | None = None) -> torch.Tensor:
    X = U if k is None else U[:, :k]
    return X / column_norms(X).unsqueeze(0)


def orthonormal_top(U: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Return individually normalised columns and their QR subspace basis."""
    V = normalized_columns(U, k)
    Q, _ = torch.linalg.qr(V, mode="reduced")
    return V, Q


def spectral_apply(U: torch.Tensor, weights: torch.Tensor, X: torch.Tensor) -> torch.Tensor:
    """Apply U diag(weights) U^T without materialising a dense covariance."""
    return U @ (weights.unsqueeze(1) * (U.T @ X))


def covariance_apply(U: torch.Tensor, S: torch.Tensor, X: torch.Tensor) -> torch.Tensor:
    return spectral_apply(U, S.clamp_min(0), X)


def rank_for_frobenius_energy(
    S: torch.Tensor,
    target: float,
    max_rank: int | None = None,
) -> tuple[int, float]:
    if not 0 < target <= 1:
        raise ValueError("target must lie in (0, 1]")
    e = S.detach().double().clamp_min(0).square().cpu()
    cumulative = torch.cumsum(e, dim=0)
    total = cumulative[-1].clamp_min(torch.finfo(torch.float64).tiny)
    rank = int(torch.searchsorted(cumulative / total, target).item()) + 1
    if max_rank is not None:
        rank = min(rank, max_rank)
    capture = float(cumulative[rank - 1] / total)
    return rank, capture


def directional_offdiag_from_overlap(
    overlap: torch.Tensor,
    target_spectrum: torch.Tensor,
    target_rank: int,
) -> dict[str, float]:
    """Approximate full-basis off-diagonal energy with an explicit tail bound.

    ``overlap`` has shape (d_anchor, target_rank) and contains dot products
    between unit-norm saved basis columns.  If the anchor were exactly
    orthonormal, ``overlap @ diag(S) @ overlap.T`` would be the truncated target
    covariance in the anchor coordinates.
    """
    s = target_spectrum.double().clamp_min(0)
    sr = s[:target_rank]
    full_norm = torch.linalg.vector_norm(s).clamp_min(torch.finfo(torch.float64).tiny)
    trunc_norm = torch.linalg.vector_norm(sr)
    tail_norm = torch.linalg.vector_norm(s[target_rank:])
    W = overlap.double()
    diagonal = W.square() @ sr
    offdiag_sq = (trunc_norm.square() - diagonal.square().sum()).clamp_min(0)
    point = torch.sqrt(offdiag_sq) / full_norm
    tail_ratio = tail_norm / full_norm
    parseval = W.square().sum(dim=0)
    return {
        "point": float(point),
        "lower": float((point - tail_ratio).clamp_min(0)),
        "upper": float((point + tail_ratio).clamp_max(1)),
        "tail_fro_ratio": float(tail_ratio),
        "fro_capture": float(trunc_norm.square() / full_norm.square()),
        "parseval_mean": float(parseval.mean()),
        "parseval_min": float(parseval.min()),
        "parseval_max": float(parseval.max()),
    }


def lowrank_commutator_from_overlap(
    overlap: torch.Tensor,
    spectrum_a: torch.Tensor,
    spectrum_b: torch.Tensor,
    rank_a: int,
    rank_b: int,
) -> dict[str, float]:
    """Normalized commutator of Frobenius-energy truncations plus tail bounds.

    For orthonormal eigenbases and M=U_a^T U_b,

        ||[A,B]||_F^2 = 2 (||AB||_F^2 - tr(ABAB)).

    Both terms are evaluated using only the rank_a x rank_b overlap.  The
    returned interval bounds the effect of omitted spectral tails under the
    cached-eigenbasis interpretation.
    """
    a_full = spectrum_a.double().clamp_min(0)
    b_full = spectrum_b.double().clamp_min(0)
    a = a_full[:rank_a]
    b = b_full[:rank_b]
    M = overlap[:rank_a, :rank_b].double()

    ab_fro_sq = (a.square().unsqueeze(1) * M.square() * b.square().unsqueeze(0)).sum()
    T = a.sqrt().unsqueeze(1) * M * b.sqrt().unsqueeze(0)
    gram = T @ T.T if rank_a <= rank_b else T.T @ T
    trace_abab = gram.square().sum()
    comm_sq = (2 * (ab_fro_sq - trace_abab)).clamp_min(0)
    comm_norm = torch.sqrt(comm_sq)

    norm_a = torch.linalg.vector_norm(a_full).clamp_min(torch.finfo(torch.float64).tiny)
    norm_b = torch.linalg.vector_norm(b_full).clamp_min(torch.finfo(torch.float64).tiny)
    denominator = math.sqrt(2.0) * norm_a * norm_b
    point = comm_norm / denominator

    tail_a = torch.linalg.vector_norm(a_full[rank_a:])
    tail_b = torch.linalg.vector_norm(b_full[rank_b:])
    max_b = b_full[0] if b_full.numel() else torch.tensor(0.0, dtype=torch.float64)
    max_ar = a[0] if a.numel() else torch.tensor(0.0, dtype=torch.float64)
    # [A,B]-[Ar,Br] = [At,B] + [Ar,Bt].
    tail_bound = 2 * (tail_a * max_b + max_ar * tail_b)
    radius = tail_bound / denominator
    return {
        "point": float(point),
        "lower": float((point - radius).clamp_min(0)),
        "upper": float((point + radius).clamp_max(1)),
        "tail_bound_normalized": float(radius),
        "rank_a": float(rank_a),
        "rank_b": float(rank_b),
        "fro_capture_a": float(1 - tail_a.square() / norm_a.square()),
        "fro_capture_b": float(1 - tail_b.square() / norm_b.square()),
    }


def adjacent_relative_gap(S: torch.Tensor, index: int) -> float:
    s = S.detach().double().clamp_min(0).cpu()
    n = s.numel()
    candidates: list[float] = []
    if index > 0:
        candidates.append(float((s[index - 1] - s[index]).abs() / s[index - 1].clamp_min(1e-30)))
    if index + 1 < n:
        candidates.append(float((s[index] - s[index + 1]).abs() / s[index].clamp_min(1e-30)))
    return min(candidates) if candidates else float("inf")


def eigenvalue_cluster(S: torch.Tensor, index: int, gap_threshold: float) -> tuple[int, int]:
    """Inclusive/exclusive cluster around index, joined across small relative gaps."""
    s = S.detach().double().clamp_min(0).cpu()
    lo = hi = index
    while lo > 0:
        gap = float((s[lo - 1] - s[lo]).abs() / s[lo - 1].clamp_min(1e-30))
        if gap >= gap_threshold:
            break
        lo -= 1
    while hi + 1 < s.numel():
        gap = float((s[hi] - s[hi + 1]).abs() / s[hi].clamp_min(1e-30))
        if gap >= gap_threshold:
            break
        hi += 1
    return lo, hi + 1


def _bounded_eigenvector_leakage(
    basis_vectors: torch.Tensor,
    operator_U: torch.Tensor,
    operator_S: torch.Tensor,
) -> torch.Tensor:
    Y = covariance_apply(operator_U, operator_S, basis_vectors)
    rayleigh = (basis_vectors * Y).sum(dim=0)
    residual = Y - basis_vectors * rayleigh.unsqueeze(0)
    return torch.linalg.vector_norm(residual, dim=0) / torch.linalg.vector_norm(Y, dim=0).clamp_min(1e-30)


def _operator_diagonal_error(
    anchor_Q: torch.Tensor,
    operator_U: torch.Tensor,
    operator_weights: torch.Tensor,
) -> dict[str, float]:
    Y = spectral_apply(operator_U, operator_weights, anchor_Q)
    block = anchor_Q.T @ Y
    diagonal = torch.diagonal(block)
    diagonal_action = anchor_Q * diagonal.unsqueeze(0)
    total = torch.linalg.vector_norm(Y).clamp_min(1e-30)
    internal = block - torch.diag(diagonal)
    outside = Y - anchor_Q @ block
    return {
        "diagonal_action_error": float(torch.linalg.vector_norm(Y - diagonal_action) / total),
        "within_subspace_offdiag_ratio": float(
            torch.linalg.vector_norm(internal) / torch.linalg.vector_norm(block).clamp_min(1e-30)
        ),
        "outside_subspace_leakage": float(torch.linalg.vector_norm(outside) / total),
    }


@torch.no_grad()
def topk_alignment_metrics(
    U_c: torch.Tensor,
    S_c: torch.Tensor,
    U_uc: torch.Tensor,
    S_uc: torch.Tensor,
    top_k: int,
    expanded_k: int,
    sigmas: Iterable[float],
    cluster_gap: float,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Compute subspace, per-vector, and sigma-dependent top-k diagnostics."""
    if top_k > min(U_c.shape[1], U_uc.shape[1]):
        raise ValueError("top_k exceeds covariance dimension")
    Vc, Qc = orthonormal_top(U_c, top_k)
    Vu, Qu = orthonormal_top(U_uc, top_k)
    overlap_q = Qc.T @ Qu
    singular = torch.linalg.svdvals(overlap_q).clamp(0, 1)
    angles = torch.rad2deg(torch.arccos(singular))
    subspace_overlap = singular.square().mean()

    same_rank_cosine = torch.diagonal(Vc.T @ Vu).abs().clamp_max(1)
    norms_u = column_norms(U_uc)
    norms_c = column_norms(U_c)
    c_to_all_u = (U_uc.T @ Vc).abs() / norms_u.unsqueeze(1)
    u_to_all_c = (U_c.T @ Vu).abs() / norms_c.unsqueeze(1)
    best_u_cos, best_u_idx = c_to_all_u.max(dim=0)
    best_c_cos, best_c_idx = u_to_all_c.max(dim=0)

    leakage_c_under_u = _bounded_eigenvector_leakage(Vc, U_uc, S_uc)
    leakage_u_under_c = _bounded_eigenvector_leakage(Vu, U_c, S_c)

    cluster_u_overlap: list[float] = []
    cluster_u_bounds: list[tuple[int, int]] = []
    cluster_c_overlap: list[float] = []
    cluster_c_bounds: list[tuple[int, int]] = []
    for i in range(top_k):
        ju = int(best_u_idx[i])
        lo, hi = eigenvalue_cluster(S_uc, ju, cluster_gap)
        cluster_u_bounds.append((lo, hi))
        cluster_u_overlap.append(float(c_to_all_u[lo:hi, i].square().sum().clamp_max(1)))
        jc = int(best_c_idx[i])
        lo, hi = eigenvalue_cluster(S_c, jc, cluster_gap)
        cluster_c_bounds.append((lo, hi))
        cluster_c_overlap.append(float(u_to_all_c[lo:hi, i].square().sum().clamp_max(1)))

    cov_c_on_qu = covariance_apply(U_c, S_c, Qu)
    cov_u_on_qc = covariance_apply(U_uc, S_uc, Qc)
    capture_u_to_c = (Qu * cov_c_on_qu).sum() / S_c[:top_k].double().sum().clamp_min(1e-30)
    capture_c_to_u = (Qc * cov_u_on_qc).sum() / S_uc[:top_k].double().sum().clamp_min(1e-30)

    operator: dict[str, dict[str, float]] = {}
    for sigma in sigmas:
        sigma = float(sigma)
        wu = S_uc.clamp_min(0) / (S_uc.clamp_min(0) + sigma * sigma)
        wc = S_c.clamp_min(0) / (S_c.clamp_min(0) + sigma * sigma)
        operator[f"{sigma:.6g}"] = {
            **{f"c_in_u_{k}": v for k, v in _operator_diagonal_error(Qc, U_uc, wu).items()},
            **{f"u_in_c_{k}": v for k, v in _operator_diagonal_error(Qu, U_c, wc).items()},
        }

    individual_c: list[dict[str, Any]] = []
    individual_u: list[dict[str, Any]] = []
    for i in range(top_k):
        ju = int(best_u_idx[i])
        lo, hi = cluster_u_bounds[i]
        individual_c.append(
            {
                "rank": i + 1,
                "eigenvalue": float(S_c[i]),
                "same_rank_cosine": float(same_rank_cosine[i]),
                "best_other_rank": ju + 1,
                "best_other_cosine": float(best_u_cos[i].clamp_max(1)),
                "other_cluster_start": lo + 1,
                "other_cluster_end": hi,
                "other_cluster_overlap": cluster_u_overlap[i],
                "self_relative_eigengap": adjacent_relative_gap(S_c, i),
                "matched_other_relative_eigengap": adjacent_relative_gap(S_uc, ju),
                "eigenvector_leakage": float(leakage_c_under_u[i]),
            }
        )
        jc = int(best_c_idx[i])
        lo, hi = cluster_c_bounds[i]
        individual_u.append(
            {
                "rank": i + 1,
                "eigenvalue": float(S_uc[i]),
                "same_rank_cosine": float(same_rank_cosine[i]),
                "best_other_rank": jc + 1,
                "best_other_cosine": float(best_c_cos[i].clamp_max(1)),
                "other_cluster_start": lo + 1,
                "other_cluster_end": hi,
                "other_cluster_overlap": cluster_c_overlap[i],
                "self_relative_eigengap": adjacent_relative_gap(S_uc, i),
                "matched_other_relative_eigengap": adjacent_relative_gap(S_c, jc),
                "eigenvector_leakage": float(leakage_u_under_c[i]),
            }
        )

    expanded = min(expanded_k, U_uc.shape[1])
    Vu_expanded = normalized_columns(U_uc, expanded)
    arrays = {
        "overlap_topk": overlap_q.abs().detach().cpu().numpy(),
        "overlap_cond_topk_uncond_expanded": (Vc.T @ Vu_expanded).abs().detach().cpu().numpy(),
        "principal_angles_deg": angles.detach().cpu().numpy(),
        "conditional_topk_basis": Qc.detach().cpu().numpy().astype(np.float32),
    }
    metrics: dict[str, Any] = {
        "subspace_overlap": float(subspace_overlap),
        "principal_angle_mean_deg": float(angles.mean()),
        "principal_angle_rms_deg": float(torch.sqrt(angles.square().mean())),
        "principal_angle_max_deg": float(angles.max()),
        "capture_uncond_topk_of_conditional": float(capture_u_to_c),
        "capture_conditional_topk_of_uncond": float(capture_c_to_u),
        "operator": operator,
        "individual_conditional": individual_c,
        "individual_unconditional": individual_u,
    }
    return metrics, arrays


def exact_commutator_score(A: torch.Tensor, B: torch.Tensor) -> float:
    comm = A @ B - B @ A
    denom = math.sqrt(2.0) * torch.linalg.vector_norm(A) * torch.linalg.vector_norm(B)
    return float(torch.linalg.vector_norm(comm) / denom.clamp_min(1e-30))


#!/usr/bin/env python3
"""Streaming, convergence-checked top-k latent statistics.

This deliberately never forms the d x d covariance.  IncrementalPCA keeps a
small oversampled sketch, while the exact streaming mean is retained separately.
The saved ``basis_0-4.pt`` is the interface used by the cubic sampler.
"""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
import torch
from sklearn.decomposition import IncrementalPCA


def _json_default(value):
    """Convert NumPy scalar values to types supported by the stdlib JSON encoder."""
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _subspace_angle_deg(a: np.ndarray, b: np.ndarray) -> float:
    singular = np.linalg.svd(a @ b.T, compute_uv=False)
    return math.degrees(math.acos(float(np.clip(singular.min(), -1.0, 1.0))))


def _mean_outer_basis(mean: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Top-k eigensystem of mu mu^T (rank one), with deterministic null vectors."""
    d = mean.numel()
    q = torch.zeros(d, k, dtype=torch.float64)
    norm = mean.double().norm()
    if norm > 0:
        q[:, 0] = mean.double() / norm
    else:
        q[0, 0] = 1
    # Modified Gram-Schmidt on coordinate vectors supplies a reproducible basis
    # for the null eigenspace. Those zero-eigenvalue vectors are not unique.
    col = 1
    for axis in range(d):
        if col == k:
            break
        v = torch.zeros(d, dtype=torch.float64)
        v[axis] = 1
        v -= q[:, :col] @ (q[:, :col].T @ v)
        vnorm = v.norm()
        if vnorm > 1e-10:
            q[:, col] = v / vnorm
            col += 1
    values = torch.zeros(k, dtype=torch.float64)
    values[0] = norm.square()
    return q.float(), values.float()


def estimate_topk(
    sample_batches: Callable[[int, int], Iterable[torch.Tensor]],
    out_dir: str | Path,
    *,
    flat_dim: int = 4 * 64 * 64,
    top_k: int = 5,
    sketch_rank: int = 20,
    batch_size: int = 16,
    min_samples: int = 4096,
    max_samples: int = 20000,
    check_every: int = 2048,
    mean_rel_tol: float = 0.01,
    eig_rel_tol: float = 0.03,
    angle_tol_deg: float = 5.0,
    stable_checks: int = 2,
) -> dict:
    """Consume unconditional final latents until their leading geometry stabilizes."""
    if not (top_k <= sketch_rank <= batch_size):
        raise ValueError("require top_k <= sketch_rank <= batch_size")
    if check_every % batch_size:
        raise ValueError("check_every must be divisible by batch_size")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ipca = IncrementalPCA(n_components=sketch_rank, batch_size=batch_size)
    sum_x = torch.zeros(flat_dim, dtype=torch.float64)
    previous = None
    consecutive = 0
    history: list[dict] = []
    seen = 0
    started = time.time()

    for batch in sample_batches(max_samples, batch_size):
        x = batch.detach().reshape(batch.shape[0], -1).float().cpu()
        if x.shape[1] != flat_dim:
            raise ValueError(f"latent dimension {x.shape[1]} != {flat_dim}")
        ipca.partial_fit(x.numpy())
        sum_x += x.double().sum(0)
        seen += x.shape[0]
        if seen < min_samples or seen % check_every:
            continue

        mean = (sum_x / seen).numpy()
        vecs = ipca.components_[:top_k].copy()
        vals = ipca.explained_variance_[:top_k].copy()
        check = {"samples": seen, "seconds": round(time.time() - started, 1)}
        if previous is not None:
            mean_delta = np.linalg.norm(mean - previous[0]) / max(
                np.linalg.norm(previous[0]), 1e-12
            )
            eig_delta = np.max(
                np.abs(vals - previous[2]) / np.maximum(np.abs(previous[2]), 1e-12)
            )
            angle = _subspace_angle_deg(vecs, previous[1])
            stable = bool(
                mean_delta <= mean_rel_tol
                and eig_delta <= eig_rel_tol
                and angle <= angle_tol_deg
            )
            consecutive = consecutive + 1 if stable else 0
            check.update(
                mean_relative_change=float(mean_delta),
                max_eigenvalue_relative_change=float(eig_delta),
                max_principal_angle_deg=float(angle),
                stable=stable,
                consecutive_stable_checks=consecutive,
            )
        history.append(check)
        print(json.dumps(check, default=_json_default), flush=True)
        previous = (mean, vecs, vals)
        if consecutive >= stable_checks:
            break

    if seen < min_samples:
        raise RuntimeError(f"only {seen} samples produced; need at least {min_samples}")
    mean = (sum_x / seen).float()
    cov_u = torch.from_numpy(ipca.components_[:top_k].T.copy()).float()
    cov_s = torch.from_numpy(ipca.explained_variance_[:top_k].copy()).float()
    outer_u, outer_s = _mean_outer_basis(mean, top_k)

    source = {
        "n_samples": seen,
        "flat_dim": flat_dim,
        "top_k": top_k,
        "sketch_rank": sketch_rank,
        "algorithm": "IncrementalPCA with exact streaming mean; no dense covariance",
        "converged": consecutive >= stable_checks,
        "stopping_rule": {
            "min_samples": min_samples,
            "max_samples": max_samples,
            "check_every": check_every,
            "mean_relative_change_lte": mean_rel_tol,
            "eigenvalue_relative_change_lte": eig_rel_tol,
            "principal_angle_deg_lte": angle_tol_deg,
            "required_consecutive_checks": stable_checks,
        },
        "history": history,
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    torch.save(mean, out_dir / "mean.pt")
    torch.save(
        {"U": cov_u, "eigenvalues": cov_s, "mean": mean, **source},
        out_dir / "covariance_top5.pt",
    )
    torch.save(
        {
            "U": outer_u,
            "eigenvalues": outer_s,
            "mean": mean,
            "rank": int(mean.norm() > 0),
            "note": "mu mu^T is rank one; eigenvectors 1..4 span a non-unique nullspace",
            **source,
        },
        out_dir / "mean_outer_top5.pt",
    )
    torch.save(
        {
            "U": cov_u,
            "mean": mean,
            "eigenvalues": cov_s,
            "shrink_pcs": "0-4",
            "selected": list(range(top_k)),
            "flat_dim": flat_dim,
            "img_channels": 4,
            "img_resolution": int(math.sqrt(flat_dim // 4)),
            "source_statistics": source,
        },
        out_dir / "basis_0-4.pt",
    )
    (out_dir / "convergence.json").write_text(
        json.dumps(source, indent=2, default=_json_default) + "\n"
    )
    return source

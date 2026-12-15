#!/usr/bin/env python3
"""Exact top-k covariance eigenvectors of generated latents via the N x N Gram matrix.

Also runs a split-half convergence check (first half vs second half vs all) reporting
principal angles between the top-k subspaces and per-vector cosines, and measures how
much of each eigenvector lies in the per-channel spatially-constant ("brightness/DC")
subspace of the latent space.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch


def load_rows(shard_dir: Path, limit: int | None = None) -> torch.Tensor:
    paths = sorted(shard_dir.glob("latents_*.pt"))
    chunks, shape, n = [], None, 0
    for p in paths:
        v = torch.load(p, map_location="cpu", weights_only=True)
        shape = tuple(v.shape[1:])
        chunks.append(v.reshape(v.shape[0], -1))
        n += v.shape[0]
        if limit and n >= limit:
            break
    x = torch.cat(chunks, 0)
    return (x[:limit] if limit else x), shape


@torch.no_grad()
def top_eig(x: torch.Tensor, k: int, device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return mean, U (d x k), eigenvalues (k), and the full Gram spectrum (N)."""
    n = x.shape[0]
    xd = x.to(device=device, dtype=torch.float32)
    mean = xd.mean(0, dtype=torch.float64).float()
    xc = xd - mean
    gram = torch.zeros((n, n), device=device, dtype=torch.float64)
    step = 512
    for i in range(0, n, step):
        gram[i:i+step] = (xc[i:i+step].double() @ xc.T.double())
    gram /= n - 1
    evals, evecs = torch.linalg.eigh(gram)
    order = torch.argsort(evals, descending=True)
    evals, evecs = evals[order].clamp_min(0), evecs[:, order]
    top_vals = evals[:k]
    u = (xc.T.double() @ evecs[:, :k]) / torch.sqrt(top_vals * (n - 1))
    u = u / u.norm(dim=0, keepdim=True)
    return mean.cpu(), u.float().cpu(), top_vals.float().cpu(), evals.float().cpu()


def principal_angles(a: torch.Tensor, b: torch.Tensor) -> list[float]:
    cos = torch.linalg.svdvals(a.double().T @ b.double()).clamp(0, 1)
    return torch.rad2deg(torch.acos(cos)).tolist()


def dc_energy(u: torch.Tensor, shape: tuple[int, ...]) -> list[float]:
    """Fraction of each eigenvector's squared norm in the per-channel constant subspace."""
    c, h, w = shape
    uu = u.T.reshape(-1, c, h * w)
    return (uu.mean(-1).square().sum(-1) * (h * w)).tolist()  # ||P_dc u||^2 with P_dc rank-c projector


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--latent_root", default="/path/to/outputs/latent_eigvec_tmp_20260917")
    p.add_argument("--outdir", default="/path/to/workspace/latent_eigenvectors_multimodel_20260917/results")
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--limit", type=int, default=None)
    args = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    shard_dir = Path(args.latent_root) / args.model
    x, shape = load_rows(shard_dir, args.limit)
    n, d = x.shape
    print(f"[{args.model}] loaded {n} latents of shape {shape} (d={d})", flush=True)
    out = Path(args.outdir) / args.model
    out.mkdir(parents=True, exist_ok=True)

    mean, u, vals, spectrum = top_eig(x, args.k + 5, device)
    half = n // 2
    _, ua, va, _ = top_eig(x[:half], args.k, device)
    _, ub, vb, _ = top_eig(x[half:2 * half], args.k, device)
    k = args.k
    per_vec_cos_ab = (ua.T @ ub).diagonal().abs().tolist()
    per_vec_cos_a_full = (ua.T @ u[:, :k]).diagonal().abs().tolist()
    trace = float(x.double().var(0, unbiased=True).sum())
    report = dict(
        model=args.model, num_samples=n, latent_shape=list(shape), flat_dim=d,
        eigenvalues_top=vals.tolist(), total_variance=trace,
        explained_fraction_top=(vals[:k] / trace).tolist(),
        noise_floor_estimate_d_over_n=trace / d * d / n,  # avg per-dim var * d/N
        relative_eigengap_k_kp1=float((vals[k - 1] - vals[k]) / vals[k - 1]),
        split_half=dict(
            n_half=half,
            principal_angles_deg_A_vs_B=principal_angles(ua, ub),
            principal_angles_deg_A_vs_full=principal_angles(ua, u[:, :k]),
            per_vector_abs_cos_A_vs_B=per_vec_cos_ab,
            per_vector_abs_cos_A_vs_full=per_vec_cos_a_full,
            eigenvalues_A=va.tolist(), eigenvalues_B=vb.tolist(),
        ),
        dc_energy_fraction_top=dc_energy(u[:, :k], shape),
        mean_dc_energy_fraction=float(dc_energy(mean[:, None] / mean.norm(), shape)[0]),
        per_channel_mean=mean.reshape(shape).mean((1, 2)).tolist(),
        per_channel_std=x.reshape(n, *shape).std((0, 2, 3)).tolist(),
    )
    torch.save(dict(U=u[:, :k].contiguous(), mean=mean, eigenvalues=vals[:k].contiguous(), selected=list(range(k)),
                    latent_shape=list(shape), num_samples=n, model=args.model), out / f"basis_0-{k-1}.pt")
    torch.save(spectrum, out / "gram_spectrum.pt")
    (out / "eigen_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()

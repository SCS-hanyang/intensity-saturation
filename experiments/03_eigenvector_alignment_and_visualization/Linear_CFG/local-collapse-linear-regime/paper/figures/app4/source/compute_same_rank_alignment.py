#!/usr/bin/env python3
"""Same-rank alignment of the leading conditional and unconditional eigenvectors.

For each class and rank i = 1..K the absolute cosine between the i-th conditional
eigenvector and the i-th unconditional eigenvector,

    s_i = | u_{c,i}^T u_{uc,i} | / (||u_{c,i}|| ||u_{uc,i}||),

as in ``edm/cpc_basis_alignment/cpc_metrics.py`` (``same_rank_cosine``), extended
from the top 10 to the top K = 50 ranks.  The cached SVD columns are normalised
individually because the stored bases are not perfectly orthonormal.

Inputs: ``<stats-root>/uncond/covariance.pt`` and ``<stats-root>/class_<id>/covariance.pt``
(float32 ``(U, S, Vh)`` tuples of dimension 12288).  The class list defaults to the
100 classes of ``edm/cpc_basis_alignment/results/run_meta.json``.

Output: ``data/same_rank_alignment_top50.npz`` with ``classes`` (C,), ``ranks`` (K,),
``same_rank_cosine`` (C, K), ``lambda_c`` (C, K), ``lambda_uc`` (K,), and
``data/same_rank_alignment_top50.csv`` in long form.
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import torch

SOURCE = Path('/path/to/workspace/Linear_CFG/local-collapse-linear-regime/paper/figures/app4/source/compute_same_rank_alignment.py').parent
DEFAULT_STATS_ROOT = Path("/path/to/outputs/Covariance_ImageNetGenerated")
DEFAULT_RUN_META = SOURCE.parents[4] / "edm" / "cpc_basis_alignment" / "results" / "run_meta.json"
DIMENSION = 3 * 64 * 64


def load_top_columns(path: Path, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the first k SVD columns, individually normalised (float64), and the top-k spectrum."""
    payload = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    U = torch.as_tensor(payload[0])
    S = torch.as_tensor(payload[1]).reshape(-1)
    if tuple(U.shape) != (DIMENSION, DIMENSION) or S.numel() != DIMENSION:
        raise ValueError(f"unexpected SVD shape in {path}")
    X = U[:, :k].to(torch.float64).clone()
    lam = S[:k].to(torch.float64).clone()
    if bool(torch.any(lam[1:] > lam[:-1] + 1e-9 * lam.abs().max())):
        raise ValueError(f"stored spectrum is not descending in {path}")
    norms = torch.linalg.vector_norm(X, dim=0)
    if float(norms.min()) < 0.5 or float(norms.max()) > 1.5:
        raise ValueError(f"column norms of {path} are far from one: {norms.min():.3f}..{norms.max():.3f}")
    X /= norms.unsqueeze(0)
    del payload, U, S
    gc.collect()
    return X, lam


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--stats-root", type=Path, default=DEFAULT_STATS_ROOT)
    parser.add_argument("--run-meta", type=Path, default=DEFAULT_RUN_META)
    parser.add_argument("--classes", type=int, nargs="+")
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--output", type=Path, default=SOURCE / "data")
    args = parser.parse_args()

    if args.classes is None:
        with args.run_meta.open() as handle:
            classes = [int(c) for c in json.load(handle)["classes"]]
    else:
        classes = sorted(set(args.classes))
    k = args.top_k
    started = time.perf_counter()
    Vu, lam_uc = load_top_columns(args.stats_root / "uncond" / "covariance.pt", k)
    print(f"[setup] unconditional top-{k} loaded in {time.perf_counter() - started:.1f}s", flush=True)

    cosine = np.empty((len(classes), k))
    lam_c = np.empty((len(classes), k))
    for row, class_id in enumerate(classes):
        Vc, lam = load_top_columns(args.stats_root / f"class_{class_id}" / "covariance.pt", k)
        cosine[row] = torch.diagonal(Vc.T @ Vu).abs().clamp_max(1).numpy()
        lam_c[row] = lam.numpy()
        print(f"[class {class_id:03d}] rank1={cosine[row, 0]:.3f} rank10={cosine[row, 9]:.3f} rank50={cosine[row, -1]:.3f} "
              f"elapsed={time.perf_counter() - started:.1f}s", flush=True)
        del Vc

    args.output.mkdir(parents=True, exist_ok=True)
    stem = args.output / f"same_rank_alignment_top{k}"
    np.savez(stem.with_suffix(".npz"), classes=np.asarray(classes), ranks=np.arange(1, k + 1),
             same_rank_cosine=cosine, lambda_c=lam_c, lambda_uc=lam_uc.numpy())
    with stem.with_suffix(".csv").open("w") as handle:
        handle.write("class_id,rank,same_rank_cosine,lambda_c,lambda_uc\n")
        for row, class_id in enumerate(classes):
            for i in range(k):
                handle.write(f"{class_id},{i + 1},{cosine[row, i]:.8f},{lam_c[row, i]:.6f},{float(lam_uc[i]):.6f}\n")
    print(f"[done] {len(classes)} classes x {k} ranks -> {stem}.npz/.csv", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

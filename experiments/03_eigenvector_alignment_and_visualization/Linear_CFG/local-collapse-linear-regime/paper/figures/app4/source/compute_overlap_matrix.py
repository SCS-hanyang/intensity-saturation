#!/usr/bin/env python3
"""Top-50 x top-50 absolute-cosine matrix between conditional and unconditional
eigenvectors, per class, for the 50 classes of the NRMSE figure.

    M_c[i, j] = |u_{c,i}^T u_{uc,j}|,  i, j = 1..50  (columns normalised individually)

Output: ``data/overlap_matrix_top50.npz`` with ``classes`` (C,), ``ranks`` (K,),
``overlap`` (C, K, K) and ``overlap_mean`` (K, K).
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import torch

SOURCE = Path('/path/to/workspace/Linear_CFG/local-collapse-linear-regime/paper/figures/app4/source/compute_overlap_matrix.py').parent
DEFAULT_STATS_ROOT = Path("/path/to/outputs/Covariance_ImageNetGenerated")
DEFAULT_CLASS_LIST = SOURCE / "data" / "analysis_config.json"
DIMENSION = 3 * 64 * 64


def load_top(path: Path, k: int) -> torch.Tensor:
    payload = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    U = torch.as_tensor(payload[0])
    if tuple(U.shape) != (DIMENSION, DIMENSION):
        raise ValueError(f"unexpected SVD shape in {path}")
    X = U[:, :k].to(torch.float64).clone()
    X /= torch.linalg.vector_norm(X, dim=0).unsqueeze(0)
    del payload, U
    gc.collect()
    return X


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--stats-root", type=Path, default=DEFAULT_STATS_ROOT)
    parser.add_argument("--class-list", type=Path, default=DEFAULT_CLASS_LIST)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--output", type=Path, default=SOURCE / "data")
    args = parser.parse_args()
    with args.class_list.open() as handle:
        classes = [int(c) for c in json.load(handle)["classes"]]
    if len(classes) != 50:
        raise ValueError(f"expected the 50-class set, got {len(classes)}")
    k = args.top_k
    started = time.perf_counter()
    Vu = load_top(args.stats_root / "uncond" / "covariance.pt", k)
    overlap = np.empty((len(classes), k, k))
    for row, class_id in enumerate(classes):
        Vc = load_top(args.stats_root / f"class_{class_id}" / "covariance.pt", k)
        overlap[row] = (Vc.T @ Vu).abs().clamp_max(1).numpy()
        print(f"[class {class_id:03d}] diag(1..3)={np.round(np.diagonal(overlap[row])[:3], 3).tolist()} elapsed={time.perf_counter() - started:.1f}s", flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    np.savez(args.output / f"overlap_matrix_top{k}.npz", classes=np.asarray(classes), ranks=np.arange(1, k + 1),
             overlap=overlap, overlap_mean=overlap.mean(0))
    print("[done]", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

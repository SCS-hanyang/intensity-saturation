#!/usr/bin/env python3
"""Best-matching unconditional eigenvector of each leading conditional eigenvector.

For each of the 50 classes with cfg samples at w = 1, 2, 2.5, 3 (the class set of
``data/analysis_config.json``) and each conditional rank i = 1..K, the unconditional
eigenvector with the largest absolute cosine over the *full* unconditional basis,

    j*(i) = argmax_j |u_{c,i}^T u_{uc,j}|,   j = 1..12288,

is recorded together with that cosine and the same-rank cosine |u_{c,i}^T u_{uc,i}|.
The question is whether j*(i) = i.  Columns are normalised individually, as in
``edm/cpc_basis_alignment/cpc_metrics.py`` (``best_other_cosine`` / ``best_other_rank``).

Output: ``data/best_match_rank_top50.npz`` with ``classes`` (C,), ``ranks`` (K,),
``best_rank`` (C, K, 1-based), ``best_cosine`` (C, K), ``same_rank_cosine`` (C, K),
``lambda_c`` (C, K), ``lambda_uc_at_best`` (C, K), and a long-form CSV.
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import torch

SOURCE = Path('/path/to/workspace/Linear_CFG/local-collapse-linear-regime/paper/figures/app4/source/compute_best_match_rank.py').parent
DEFAULT_STATS_ROOT = Path("/path/to/outputs/Covariance_ImageNetGenerated")
DEFAULT_CLASS_LIST = SOURCE / "data" / "analysis_config.json"
DIMENSION = 3 * 64 * 64


def load_normalised(path: Path, k: int | None, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    payload = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    U = torch.as_tensor(payload[0])
    S = torch.as_tensor(payload[1]).reshape(-1)
    if tuple(U.shape) != (DIMENSION, DIMENSION) or S.numel() != DIMENSION:
        raise ValueError(f"unexpected SVD shape in {path}")
    X = (U if k is None else U[:, :k]).to(device=device, dtype=torch.float32).clone()
    lam = (S if k is None else S[:k]).to(torch.float64).clone()
    if bool(torch.any(lam[1:] > lam[:-1] + 1e-9 * lam.abs().max())):
        raise ValueError(f"stored spectrum is not descending in {path}")
    norms = torch.linalg.vector_norm(X, dim=0)
    if float(norms.min()) < 0.5 or float(norms.max()) > 1.5:
        raise ValueError(f"column norms of {path} are far from one")
    X /= norms.unsqueeze(0)
    del payload, U, S
    gc.collect()
    return X, lam


@torch.inference_mode()
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--stats-root", type=Path, default=DEFAULT_STATS_ROOT)
    parser.add_argument("--class-list", type=Path, default=DEFAULT_CLASS_LIST)
    parser.add_argument("--classes", type=int, nargs="+")
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--output", type=Path, default=SOURCE / "data")
    args = parser.parse_args()

    if args.classes is None:
        with args.class_list.open() as handle:
            classes = [int(c) for c in json.load(handle)["classes"]]
    else:
        classes = sorted(set(args.classes))
    if len(classes) != 50:
        raise ValueError(f"expected the 50-class set, got {len(classes)} classes")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else torch.device(args.device)
    k = args.top_k
    started = time.perf_counter()
    Vu, lam_uc = load_normalised(args.stats_root / "uncond" / "covariance.pt", None, device)
    print(f"[setup] full unconditional basis on {device} in {time.perf_counter() - started:.1f}s", flush=True)

    C = len(classes)
    best_rank = np.empty((C, k), dtype=np.int64)
    best_cos = np.empty((C, k))
    same_cos = np.empty((C, k))
    lam_c = np.empty((C, k))
    lam_uc_best = np.empty((C, k))
    for row, class_id in enumerate(classes):
        Vc, lam = load_normalised(args.stats_root / f"class_{class_id}" / "covariance.pt", k, device)
        cos = (Vu.T @ Vc).abs().clamp_max(1)                      # (12288, k)
        val, idx = cos.max(dim=0)
        best_rank[row] = idx.cpu().numpy() + 1
        best_cos[row] = val.double().cpu().numpy()
        same_cos[row] = torch.diagonal(cos[:k]).double().cpu().numpy()
        lam_c[row] = lam.numpy()
        lam_uc_best[row] = lam_uc[idx.cpu()].numpy()
        same = int((best_rank[row] == np.arange(1, k + 1)).sum())
        print(f"[class {class_id:03d}] same-rank best match for {same}/{k} ranks; "
              f"best ranks 1-5: {best_rank[row, :5].tolist()} elapsed={time.perf_counter() - started:.1f}s", flush=True)
        del Vc, cos

    args.output.mkdir(parents=True, exist_ok=True)
    stem = args.output / f"best_match_rank_top{k}"
    np.savez(stem.with_suffix(".npz"), classes=np.asarray(classes), ranks=np.arange(1, k + 1), best_rank=best_rank,
             best_cosine=best_cos, same_rank_cosine=same_cos, lambda_c=lam_c, lambda_uc_at_best=lam_uc_best,
             unconditional_basis_size=np.asarray(DIMENSION))
    with stem.with_suffix(".csv").open("w") as handle:
        handle.write("class_id,rank,best_uncond_rank,is_same_rank,best_cosine,same_rank_cosine,lambda_c,lambda_uc_at_best\n")
        for row, class_id in enumerate(classes):
            for i in range(k):
                handle.write(f"{class_id},{i + 1},{best_rank[row, i]},{int(best_rank[row, i] == i + 1)},"
                             f"{best_cos[row, i]:.8f},{same_cos[row, i]:.8f},{lam_c[row, i]:.6f},{lam_uc_best[row, i]:.6f}\n")
    print(f"[done] {C} classes x {k} ranks -> {stem}.npz/.csv", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

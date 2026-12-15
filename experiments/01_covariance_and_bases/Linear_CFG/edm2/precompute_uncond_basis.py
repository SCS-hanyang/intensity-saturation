#!/usr/bin/env python3
"""Extract the top uncond PC basis once, so generation never reloads the 2 GiB SVD.

``edm2-img512-s-uncond/covariance.pt`` stores the covariance as an SVD tuple
``(U, S, Vh)`` over the EDM2-normalized latent space (d = 4 * 64 * 64 = 16384).
It was produced by ``compute_class_stats_edm2.py`` from 50,000 unconditional
samples of ``edm2-img512-s-uncond-2147483-0.070.pkl``, which is why the basis is
tied to that checkpoint.

``analyze_black_bg_real_edm2.load_svd_basis`` promotes U to float64 before
slicing, so one load costs roughly 4 GB of host memory.  Eight concurrent
generation processes doing that is pure waste when the intervention only needs a
handful of columns: ``0-4`` is 5 x 16384 float32, about 330 KB.

Run once, from /path/to/workspace/Linear_CFG/edm2:

    python precompute_uncond_basis.py
    python precompute_uncond_basis.py --shrink_pcs 0-9 --out edm2-img512-s-uncond/basis_0-9.pt
"""

import argparse
import json
import os
import sys

import torch

import analyze_black_bg_real_edm2 as base


def parse_args():
    parser = argparse.ArgumentParser(
        description="Cache the selected uncond PC columns and the latent mean.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--cov_dir",
        default="edm2-img512-s-uncond",
        help="directory holding covariance.pt and mean.pt",
    )
    parser.add_argument(
        "--shrink_pcs",
        default="0-4",
        help="eigenvector index spec, parsed by base.parse_eig_spec",
    )
    parser.add_argument("--img_channels", type=int, default=4)
    parser.add_argument("--img_resolution", type=int, default=64)
    parser.add_argument(
        "--out",
        default=None,
        help="output file; defaults to <cov_dir>/basis_<spec>.pt",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="keep this on cpu; the intermediate float64 U does not need a GPU",
    )
    return parser.parse_args()


def source_info(path: str) -> dict:
    return {
        "path": os.path.abspath(path),
        "bytes": os.path.getsize(path),
        "mtime": os.path.getmtime(path),
    }


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    flat_dim = args.img_channels * args.img_resolution**2

    selected = base.parse_eig_spec(args.shrink_pcs, flat_dim)
    if not selected:
        print(f'error: --shrink_pcs "{args.shrink_pcs}" is empty', file=sys.stderr)
        sys.exit(2)
    n_columns = max(selected) + 1

    cov_path = base._resolve_file(args.cov_dir, "cov")
    mean_path = base._resolve_file(args.cov_dir, "mean")

    U_columns, eigenvalues = base.load_svd_basis(
        args.cov_dir, n_columns, device, name="uncond_cov"
    )
    U_selected = U_columns[:, selected].contiguous()
    mean = base.load_mean(args.cov_dir, device, flat_dim, name="uncond_mean")

    # Orthonormality of exactly the columns the sampler will use. The intervention
    # x <- x + (k-1) U U^T (x - mu) is a contraction along the span only when the
    # columns are orthonormal, so this is worth asserting rather than assuming.
    gram = U_selected.T.to(torch.float64) @ U_selected.to(torch.float64)
    ortho_err = float(
        (gram - torch.eye(len(selected), dtype=torch.float64)).abs().max().item()
    )
    if ortho_err > 1e-3:
        print(
            f"error: selected columns are not orthonormal (max |UtU - I| = "
            f"{ortho_err:.3e}); the contraction would not be a projection",
            file=sys.stderr,
        )
        sys.exit(1)

    out_path = args.out or os.path.join(
        args.cov_dir, f"basis_{args.shrink_pcs}.pt"
    )
    payload = {
        "U": U_selected.to(torch.float32).cpu(),
        "mean": mean.to(torch.float32).cpu(),
        "eigenvalues": eigenvalues[selected].to(torch.float32).cpu(),
        "shrink_pcs": args.shrink_pcs,
        "selected": list(selected),
        "flat_dim": flat_dim,
        "img_channels": args.img_channels,
        "img_resolution": args.img_resolution,
        "ortho_err": ortho_err,
        "source_covariance": source_info(cov_path),
        "source_mean": source_info(mean_path),
        "note": (
            "uncond PC basis for the per-step top eigenvector contraction; "
            "computed from edm2-img512-s-uncond-2147483-0.070 samples by "
            "compute_class_stats_edm2.py, so it is tied to that checkpoint"
        ),
    }
    torch.save(payload, out_path)

    summary = {
        "out": os.path.abspath(out_path),
        "bytes": os.path.getsize(out_path),
        "flat_dim": flat_dim,
        "selected": list(selected),
        "n_selected": len(selected),
        "ortho_err": ortho_err,
        "eigenvalues": [round(float(v), 6) for v in payload["eigenvalues"]],
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

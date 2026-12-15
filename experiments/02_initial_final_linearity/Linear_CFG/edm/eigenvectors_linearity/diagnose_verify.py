#!/usr/bin/env python3
"""Diagnose the seed-reproduction check: is the residual float32 noise or a wrong seed?

Reproduces samples for seeds 0..n-1, then reports the discrepancy against the
stored samples both for the matched pairing and for a deliberately shifted one.
The shifted pairing gives the scale a genuine mismatch would produce.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

SCRIPT_DIR = Path('/path/to/workspace/Linear_CFG/edm/eigenvectors_linearity/diagnose_verify.py').parent
sys.path.insert(0, str(SCRIPT_DIR))

import analyze_eigen_linearity as A


@torch.no_grad()
def main() -> int:
    n = 8
    class_idx = 0
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    paths = A.class_paths(class_idx)
    config = A.load_class_config(paths)
    num_steps = int(config["num_steps"])
    t_steps = A.build_sigma_schedule(
        num_steps, float(config["sigma_min"]), float(config["sigma_max"]), float(config["rho"])
    ).to(device)

    print("tf32 matmul:", torch.backends.cuda.matmul.allow_tf32, flush=True)
    print("tf32 cudnn :", torch.backends.cudnn.allow_tf32, flush=True)
    print("device     :", torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu", flush=True)

    net = A.load_cond_model(A.COND_MODEL_PATH, device)
    labels = torch.zeros(n, int(net.label_dim), device=device, dtype=torch.float32)
    labels[:, class_idx] = 1.0

    latents = A.make_latents(n).to(torch.float64).to(device).reshape(n, *A.IMAGE_SHAPE)
    x = latents * t_steps[0]
    for i in range(num_steps):
        t_cur, t_next = t_steps[i], t_steps[i + 1]
        denoised = net(x.to(torch.float32), t_cur, labels).to(torch.float64)
        d_cur = (x - denoised) / t_cur
        x_next = x + (t_next - t_cur) * d_cur
        if i < num_steps - 1:
            d2 = net(x_next.to(torch.float32), t_next, labels).to(torch.float64)
            x_next = x + (t_next - t_cur) * 0.5 * (d_cur + (x_next - d2) / t_next)
        x = x_next
    produced = x.cpu().numpy()

    stored = np.asarray(np.load(paths["final"], mmap_mode="r")[: n + 1], dtype=np.float64)

    def report(tag: str, a: np.ndarray, b: np.ndarray) -> None:
        diff = np.abs(a - b)
        rel = np.linalg.norm(a - b) / np.linalg.norm(b)
        per_sample = [
            float(np.linalg.norm(a[i] - b[i]) / np.linalg.norm(b[i])) for i in range(a.shape[0])
        ]
        print(
            f"{tag:22s} rel_l2={rel:.3e}  max={diff.max():.3e}  mean={diff.mean():.3e}  "
            f"p99.99={np.percentile(diff, 99.99):.3e}  "
            f"frac>1e-2={float((diff > 1e-2).mean()):.2e}",
            flush=True,
        )
        print(f"{'':22s} per-sample rel_l2: " + " ".join(f"{v:.2e}" for v in per_sample), flush=True)

    report("matched seeds", produced, stored[:n])
    report("shifted by one seed", produced[: n - 1], stored[1:n])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

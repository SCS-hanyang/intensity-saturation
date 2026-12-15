#!/usr/bin/env python3
"""Predict saturated regions of unguided EDM samples from the initial noise.

For class c with mean mu_c and covariance eigenpairs (lambda_i, u_i), the linear
denoiser turns the probability-flow ODE into independent scalar equations along
the eigenvectors. The coefficient of the final image along u_i is therefore the
initial coefficient times a gain that depends only on lambda_i and the noise
schedule:

    x_0 = mu_c + sum_i g_i * u_i^T (x_T - mu_c) u_i,        x_T = sigma_max * eps.

No network is evaluated. A pixel is called saturated when all three RGB values
are above 0.95 or all three are below -0.95 on the [-1, 1] scale.

Usage
-----
    # every example shipped in examples/examples.npz
    python predict.py --stats /path/to/EDM_ImageNet64_statistics --examples examples/examples.npz --out outputs

    # any class with published statistics and any seed (prediction only)
    python predict.py --stats /path/to/EDM_ImageNet64_statistics --class_idx 429 --seed 4073 --out outputs
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

IMAGE_SHAPE = (3, 64, 64)
NUM_STEPS = 32
SIGMA_MIN = 0.002
SIGMA_MAX = 80.0
RHO = 7.0
THRESHOLD = 0.95


def sigma_schedule(num_steps: int = NUM_STEPS) -> torch.Tensor:
    """EDM noise levels sigma_0 = sigma_max > ... > sigma_{N-1} = sigma_min, followed by 0."""
    step = torch.arange(num_steps, dtype=torch.float64)
    sigma = (SIGMA_MAX ** (1 / RHO) + step / (num_steps - 1) * (SIGMA_MIN ** (1 / RHO) - SIGMA_MAX ** (1 / RHO))) ** RHO
    return torch.cat((sigma, torch.zeros(1, dtype=torch.float64)))


def heun_gain(eigenvalues: torch.Tensor, num_steps: int = NUM_STEPS) -> torch.Tensor:
    """Gain of each eigenvector coefficient under the deterministic 2nd-order Heun sampler.

    With the linear denoiser, dx/dsigma = sigma / (lambda + sigma^2) * x along each
    eigenvector, so one sampler step multiplies the coefficient by a scalar.
    """
    sigma = sigma_schedule(num_steps)
    lam = eigenvalues.to(torch.float64)
    gain = torch.ones_like(lam)
    for i in range(num_steps):
        cur, nxt = sigma[i], sigma[i + 1]
        d_cur = cur / (lam + cur.square()) * gain
        new = gain + (nxt - cur) * d_cur
        if i < num_steps - 1:
            d_nxt = nxt / (lam + nxt.square()) * new
            new = gain + (nxt - cur) * 0.5 * (d_cur + d_nxt)
        gain = new
    return gain


def exact_gain(eigenvalues: torch.Tensor) -> torch.Tensor:
    """Gain of the exact ODE solution from sigma_max to 0: sqrt(lambda / (lambda + sigma_max^2))."""
    lam = eigenvalues.to(torch.float64).clamp_min(0)
    return torch.sqrt(lam / (lam + SIGMA_MAX**2))


def initial_noise(seed: int) -> torch.Tensor:
    """Standard Gaussian noise of one sample; the same convention as the stored EDM samples."""
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    return torch.randn(IMAGE_SHAPE, generator=generator).reshape(-1)


def saturation_mask(image: np.ndarray) -> np.ndarray:
    """Boolean (64, 64) mask from a (3, 64, 64) image on the [-1, 1] scale."""
    return np.all(image > THRESHOLD, axis=0) | np.all(image < -THRESHOLD, axis=0)


class ClassStatistics:
    """Mean and covariance eigendecomposition of one class (see statistics/README.md)."""

    def __init__(self, root: str | Path, class_idx: int, device: str = "cpu"):
        folder = Path(root) / f"class_{class_idx:03d}"
        if not folder.is_dir():
            raise FileNotFoundError(f"no statistics for class {class_idx} under {root}")
        self.mean = torch.from_numpy(np.load(folder / "mean.npy")).to(device)
        self.eigenvalues = torch.from_numpy(np.load(folder / "eigenvalues.npy"))
        self.eigenvectors = torch.from_numpy(np.load(folder / "eigenvectors.npy")).to(device)

    @torch.inference_mode()
    def predict(self, seeds, sampler: str = "heun") -> np.ndarray:
        """Linear prediction of the final images, shape (len(seeds), 3, 64, 64)."""
        gain = (heun_gain if sampler == "heun" else exact_gain)(self.eigenvalues).to(self.mean)
        x_T = torch.stack([initial_noise(seed) for seed in seeds]).to(self.mean) * SIGMA_MAX
        coeff = (x_T - self.mean) @ self.eigenvectors
        x_0 = (coeff * gain) @ self.eigenvectors.T + self.mean
        return x_0.reshape(-1, *IMAGE_SHAPE).cpu().numpy()


def to_uint8(image: np.ndarray) -> np.ndarray:
    return (np.clip(np.moveaxis((image + 1) / 2, 0, -1), 0, 1) * 255).round().astype(np.uint8)


def overlay(image: np.ndarray, mask: np.ndarray, alpha: float = 0.62) -> np.ndarray:
    rgb = to_uint8(image).astype(np.float32)
    red = np.array([214, 39, 40], dtype=np.float32)
    rgb[mask] = (1 - alpha) * rgb[mask] + alpha * red
    return rgb.round().astype(np.uint8)


def save_panel(path: Path, panels, scale: int = 4) -> None:
    from PIL import Image

    tiles = [np.kron(p, np.ones((scale, scale, 1), dtype=np.uint8)) for p in panels]
    gap = np.full((tiles[0].shape[0], scale, 3), 255, dtype=np.uint8)
    row = tiles[0]
    for tile in tiles[1:]:
        row = np.concatenate([row, gap, tile], axis=1)
    Image.fromarray(row).save(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stats", required=True, help="folder with class_XXX/{mean,eigenvalues,eigenvectors}.npy")
    parser.add_argument("--examples", help="npz with class_idx, seed and sample arrays (examples/examples.npz)")
    parser.add_argument("--class_idx", type=int)
    parser.add_argument("--seed", type=int, nargs="+")
    parser.add_argument("--sampler", choices=("heun", "exact"), default="heun",
                        help="'heun' matches the 32-step sampler used for the stored samples; 'exact' is the closed form")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", default="outputs")
    args = parser.parse_args()

    if args.examples:
        data = np.load(args.examples)
        jobs = list(zip(data["class_idx"].tolist(), data["seed"].tolist(), data["sample"].astype(np.float32)))
    elif args.class_idx is not None and args.seed:
        jobs = [(args.class_idx, seed, None) for seed in args.seed]
    else:
        parser.error("give --examples, or --class_idx together with --seed")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    report = []
    for class_idx in sorted({job[0] for job in jobs}):
        stats = ClassStatistics(args.stats, class_idx, args.device)
        mine = [job for job in jobs if job[0] == class_idx]
        predictions = stats.predict([job[1] for job in mine], args.sampler)
        del stats
        for (_, seed, sample), prediction in zip(mine, predictions):
            predicted = saturation_mask(prediction)
            row = {"class_idx": class_idx, "seed": seed, "predicted_area": float(predicted.mean())}
            stem = out / f"class_{class_idx:03d}_seed_{seed:04d}"
            if sample is None:
                save_panel(stem.with_suffix(".png"), [to_uint8(prediction), overlay(prediction, predicted)])
            else:
                observed = saturation_mask(sample)
                both = int((observed & predicted).sum())
                row.update(observed_area=float(observed.mean()),
                           precision=both / max(int(predicted.sum()), 1), recall=both / max(int(observed.sum()), 1))
                save_panel(stem.with_suffix(".png"), [to_uint8(sample), overlay(sample, predicted)])
            report.append(row)
            print(json.dumps(row), flush=True)
    (out / "report.json").write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Measure how well the linear-Gaussian denoiser predicts the leading PCA
coefficients of EDM ImageNet-64 conditional samples.

Inputs come from ``/path/to/outputs/Covariance_ImageNetGenerated/class_<idx>/``:

    covariance.pt              SVD tuple (U, S, Vh) of the class covariance
    mean.pt                    class mean mu_c
    cfg_samples/config.json    sampler settings and the seed range
    cfg_samples/cfg/w1/final.npy   raw unclipped conditional samples (w = 1)

``xt_sigma_low.npy`` is deliberately unused: the sigma at which it was stored
was chosen by hand and is not a measured linear-regime boundary.  Every
quantity below is anchored at the initial noise instead.

The samples were produced by ``_old/generate_cfg_linear_data.py`` with

    g = torch.Generator(device='cpu').manual_seed(seed)
    latents = torch.randn((3, 64, 64), generator=g).to(torch.float64)
    x_T = latents * t_steps[0]

and a deterministic 32-step EDM Heun sampler (no churn).  Sample n uses seed n,
independently of the class, so the latents are shared across classes.

Two measurements
----------------
M1  Analytic linear sample vs. real sample.
    The linear-Gaussian denoiser

        D_L(x, sigma) = mu + U diag(lam_i / (lam_i + sigma^2)) U^T (x - mu)

    is diagonal in U, so running the *same* Heun sampler on it decouples into
    independent scalar recursions, one per eigenmode.  This is exact, not an
    approximation of the full-state solve, and it reuses the sampler grid so
    that discretisation error cancels against the real trajectory.  Linearity
    collapses the whole trajectory into one gain per mode,

        a_hat_i[n] = g_i * ( sigma_T * u_i^T eps[n] - u_i^T mu ),

    which is compared against the measured a_i[n] = u_i^T (x_gen[n] - mu).

M2  Initial alignment vs. final coefficient.
    Regress a_i[n] on the alignment q_i[n] = u_i^T eps[n] and report R^2, the
    fitted slope against the predicted g_i * sigma_T, and the extra variance a
    cubic fit explains over the linear one.

M1 asks whether the proportionality constant is the one the Gaussian model
predicts.  M2 asks whether the relation is proportional at all.

Outputs go under ``results/`` next to this file.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import pickle
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

SCRIPT_DIR = Path('/path/to/workspace/Linear_CFG/edm/linearity_analysis/results_paper/scripts/source_snapshot/analyze_eigen_linearity.py').parent
EDM_ROOT = SCRIPT_DIR.parent
if str(EDM_ROOT) not in sys.path:
    sys.path.insert(0, str(EDM_ROOT))

DATA_ROOT = Path("/path/to/outputs/Covariance_ImageNetGenerated")
COND_MODEL_PATH = EDM_ROOT / "pretrained" / "edm-imagenet-64x64-cond-adm.pkl"

IMAGE_SHAPE = (3, 64, 64)
DIM = int(np.prod(IMAGE_SHAPE))
WEIGHT_DIR = "w1"

# Sampler settings recorded in cfg_samples/config.json.  They are re-read from
# each class config and cross-checked, never trusted from here alone.
DEFAULT_NUM_STEPS = 32
DEFAULT_SIGMA_MIN = 0.002
DEFAULT_SIGMA_MAX = 80.0
DEFAULT_RHO = 7.0

N_QUANTILE_BINS = 20
CUBIC_DEGREE = 3


# ---------------------------------------------------------------------------
# sampler schedule and the per-mode linear Heun gain
# ---------------------------------------------------------------------------


def build_sigma_schedule(
    num_steps: int,
    sigma_min: float,
    sigma_max: float,
    rho: float,
) -> torch.Tensor:
    """Karras et al. (2022) eq. 5 grid with a trailing zero, length num_steps+1.

    ``EDMPrecond.round_sigma`` is the identity, so the generation script's
    rounding step is a no-op here.  ``check_schedule`` verifies that against the
    sigma value the generator recorded.
    """
    step_idx = torch.arange(num_steps, dtype=torch.float64)
    t_steps = (
        sigma_max ** (1.0 / rho)
        + step_idx / (num_steps - 1) * (sigma_min ** (1.0 / rho) - sigma_max ** (1.0 / rho))
    ) ** rho
    return torch.cat([t_steps, torch.zeros_like(t_steps[:1])])


def check_schedule(t_steps: torch.Tensor, config: Dict) -> None:
    """Confirm the reconstructed grid against the generator's own record."""
    k_low = int(config["k_low_step_index"])
    recorded = float(config["sigma_low_actual"])
    got = float(t_steps[k_low])
    if abs(got - recorded) > 1e-9 * max(1.0, abs(recorded)):
        raise ValueError(
            f"schedule mismatch: t_steps[{k_low}]={got!r} but config records {recorded!r}"
        )


def linear_heun_gain(lam: torch.Tensor, t_steps: torch.Tensor, num_steps: int) -> torch.Tensor:
    """Multiplicative gain of the linear-Gaussian denoiser per eigenmode.

    Mirrors ``heun_steps`` in the generation script.  In the eigenbasis the
    drift is (x - D_L)/sigma -> sigma / (lam + sigma^2) * b, so each mode
    evolves on its own and the trajectory is a product of scalars.  Feeding the
    recursion a unit initial coefficient returns that product.
    """
    b = torch.ones_like(lam)
    for i in range(num_steps):
        t_cur = t_steps[i]
        t_next = t_steps[i + 1]
        d_cur = (t_cur / (lam + t_cur**2)) * b
        b_next = b + (t_next - t_cur) * d_cur
        if i < num_steps - 1:
            d_prime = (t_next / (lam + t_next**2)) * b_next
            b_next = b + (t_next - t_cur) * 0.5 * (d_cur + d_prime)
        b = b_next
    return b


def exact_ode_gain(lam: torch.Tensor, sigma_t: float) -> torch.Tensor:
    """Closed-form probability-flow solution, for comparison against the Heun gain."""
    return torch.sqrt(lam / (lam + sigma_t**2))


# ---------------------------------------------------------------------------
# initial noise
# ---------------------------------------------------------------------------


def make_latents(n_samples: int, seed_offset: int = 0) -> torch.Tensor:
    """Reproduce the generator's per-sample initial noise, flattened to (N, DIM).

    ``torch.randn`` is drawn in the default dtype (float32) and only then cast,
    exactly as in ``make_latents_from_seeds``, so the values are bit-identical.
    """
    out = torch.empty((n_samples, DIM), dtype=torch.float32)
    for i in range(n_samples):
        gen = torch.Generator(device="cpu").manual_seed(int(seed_offset + i))
        out[i] = torch.randn(IMAGE_SHAPE, generator=gen).reshape(-1)
    return out


# ---------------------------------------------------------------------------
# class inputs
# ---------------------------------------------------------------------------


def class_paths(class_idx: int) -> Dict[str, Path]:
    class_dir = DATA_ROOT / f"class_{class_idx}"
    sample_dir = class_dir / "cfg_samples" / "cfg" / WEIGHT_DIR
    return {
        "dir": class_dir,
        "covariance": class_dir / "covariance.pt",
        "mean": class_dir / "mean.pt",
        "config": class_dir / "cfg_samples" / "config.json",
        "final": sample_dir / "final.npy",
        "meta": sample_dir / "meta.json",
    }


def discover_classes() -> List[int]:
    """Classes that carry both the Gaussian statistics and the w=1 samples."""
    found: List[int] = []
    for entry in sorted(DATA_ROOT.glob("class_*")):
        if not entry.is_dir():
            continue
        try:
            idx = int(entry.name.split("_", 1)[1])
        except (IndexError, ValueError):
            continue
        paths = class_paths(idx)
        if all(paths[key].is_file() for key in ("covariance", "mean", "config", "final")):
            found.append(idx)
    return sorted(found)


def load_class_config(paths: Dict[str, Path]) -> Dict:
    with paths["config"].open("r") as handle:
        return json.load(handle)


def load_top_basis(
    paths: Dict[str, Path],
    top_k: int,
    cache_path: Optional[Path],
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Return (U_top [DIM, top_k] float32, lam_top [top_k] float64, ortho_error).

    ``covariance.pt`` stores the full SVD of the class covariance, so no
    eigendecomposition is needed.  The leading columns are cached because the
    stored file is 1.2 GB and only 50 columns of it are ever used.
    """
    if cache_path is not None and cache_path.is_file():
        cached = np.load(cache_path)
        if int(cached["u_top"].shape[1]) >= top_k:
            return (
                np.ascontiguousarray(cached["u_top"][:, :top_k]),
                np.ascontiguousarray(cached["lam_top"][:top_k]),
                float(cached["ortho_error"]),
            )

    obj = torch.load(paths["covariance"], map_location="cpu", weights_only=False)
    if not isinstance(obj, (tuple, list)) or len(obj) < 2:
        raise TypeError(f"{paths['covariance']} must contain an SVD tuple (U, S, Vh)")
    u_full = obj[0]
    spectrum = obj[1].reshape(-1)
    if not torch.is_tensor(u_full) or u_full.ndim != 2 or tuple(u_full.shape) != (DIM, DIM):
        raise ValueError(f"stored U has shape {tuple(u_full.shape)}, expected {(DIM, DIM)}")
    if spectrum.numel() != DIM:
        raise ValueError(f"stored spectrum has {spectrum.numel()} entries, expected {DIM}")

    spectrum = spectrum.to(torch.float64)
    scale = max(float(spectrum.abs().max()), 1.0)
    if float((spectrum[1:] - spectrum[:-1]).max()) > 1e-9 * scale:
        order = torch.argsort(spectrum, descending=True)[:top_k]
    else:
        order = torch.arange(top_k)
    u_top = u_full[:, order].to(torch.float32).clone()
    lam_top = spectrum[order].clone()

    gram = u_top.T.to(torch.float64) @ u_top.to(torch.float64)
    ortho_error = float((gram - torch.eye(top_k, dtype=torch.float64)).abs().max())
    if ortho_error > 2e-2:
        raise ValueError(f"top-{top_k} basis is not orthonormal: error {ortho_error:.3e}")

    del obj, u_full, spectrum, gram
    gc.collect()

    u_np = u_top.numpy()
    lam_np = lam_top.numpy()
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            cache_path,
            u_top=u_np,
            lam_top=lam_np,
            ortho_error=np.asarray(ortho_error, dtype=np.float64),
        )
    return u_np, lam_np, ortho_error


def load_mean(paths: Dict[str, Path]) -> np.ndarray:
    obj = torch.load(paths["mean"], map_location="cpu", weights_only=False)
    if isinstance(obj, dict):
        for key in ("mean", "mu", "mean_cond", "mean_good_cond"):
            if key in obj:
                obj = obj[key]
                break
    mean = torch.as_tensor(obj).reshape(-1).to(torch.float32)
    if mean.numel() != DIM:
        raise ValueError(f"mean has {mean.numel()} entries, expected {DIM}")
    return mean.numpy()


# ---------------------------------------------------------------------------
# projections
# ---------------------------------------------------------------------------


def project_samples(
    final_path: Path,
    u_top: torch.Tensor,
    mu: torch.Tensor,
    n_samples: int,
    batch_size: int,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    """Project centred samples onto the top basis.

    Returns the coefficients (N, K) and the empirical sample mean (DIM,), the
    latter only as a check that ``mean.pt`` describes this sample set.
    """
    array = np.load(final_path, mmap_mode="r")
    if array.ndim != 4 or tuple(array.shape[1:]) != IMAGE_SHAPE:
        raise ValueError(f"{final_path} has shape {array.shape}, expected (N, 3, 64, 64)")
    n_samples = min(n_samples, int(array.shape[0]))

    top_k = int(u_top.shape[1])
    coeffs = np.empty((n_samples, top_k), dtype=np.float64)
    running_sum = torch.zeros(DIM, dtype=torch.float64, device=device)

    for start in range(0, n_samples, batch_size):
        stop = min(start + batch_size, n_samples)
        block = torch.from_numpy(np.asarray(array[start:stop], dtype=np.float32))
        block = block.to(device).reshape(stop - start, DIM)
        running_sum += block.sum(dim=0, dtype=torch.float64)
        coeffs[start:stop] = ((block - mu) @ u_top).to(torch.float64).cpu().numpy()
        del block

    empirical_mean = (running_sum / n_samples).to(torch.float32).cpu().numpy()
    return coeffs, empirical_mean


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------


def _rms(values: np.ndarray) -> np.ndarray:
    return np.sqrt(np.mean(values**2, axis=0))


def _ols(x: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Column-wise least squares of y on x with an intercept."""
    x_mean = x.mean(axis=0)
    y_mean = y.mean(axis=0)
    xc = x - x_mean
    yc = y - y_mean
    sxx = np.mean(xc**2, axis=0)
    sxy = np.mean(xc * yc, axis=0)
    syy = np.mean(yc**2, axis=0)
    slope = sxy / np.where(sxx > 0, sxx, np.nan)
    intercept = y_mean - slope * x_mean
    corr = sxy / np.sqrt(np.where(sxx * syy > 0, sxx * syy, np.nan))
    return slope, intercept, corr


def _cubic_gain(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Extra R^2 a cubic polynomial in x explains over the linear fit."""
    top_k = x.shape[1]
    gain = np.empty(top_k, dtype=np.float64)
    for k in range(top_k):
        xk = x[:, k]
        yk = y[:, k]
        scale = xk.std()
        if not np.isfinite(scale) or scale <= 0:
            gain[k] = np.nan
            continue
        xs = xk / scale
        design = np.stack([np.ones_like(xs), xs, xs**2, xs**3], axis=1)
        total = np.sum((yk - yk.mean()) ** 2)
        if total <= 0:
            gain[k] = np.nan
            continue
        coef_cubic, *_ = np.linalg.lstsq(design, yk, rcond=None)
        r2_cubic = 1.0 - np.sum((yk - design @ coef_cubic) ** 2) / total
        coef_lin, *_ = np.linalg.lstsq(design[:, :2], yk, rcond=None)
        r2_lin = 1.0 - np.sum((yk - design[:, :2] @ coef_lin) ** 2) / total
        gain[k] = r2_cubic - r2_lin
    return gain


def _quantile_bins(
    x: np.ndarray,
    y: np.ndarray,
    y_pred: np.ndarray,
    n_bins: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Conditional means of y and y_pred over quantile bins of x, per rank."""
    n_samples, top_k = x.shape
    centres = np.full((top_k, n_bins), np.nan)
    means = np.full((top_k, n_bins), np.nan)
    preds = np.full((top_k, n_bins), np.nan)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    for k in range(top_k):
        cuts = np.quantile(x[:, k], edges)
        cuts[0] -= 1e-12
        idx = np.clip(np.searchsorted(cuts, x[:, k], side="left") - 1, 0, n_bins - 1)
        for b in range(n_bins):
            sel = idx == b
            if not np.any(sel):
                continue
            centres[k, b] = x[sel, k].mean()
            means[k, b] = y[sel, k].mean()
            preds[k, b] = y_pred[sel, k].mean()
    return centres, means, preds


def compute_metrics(
    alignment: np.ndarray,
    coeff_gen: np.ndarray,
    coeff_pred: np.ndarray,
    lam: np.ndarray,
    gain_heun: np.ndarray,
    gain_ode: np.ndarray,
    mu_proj: np.ndarray,
    sigma_t: float,
) -> Dict[str, np.ndarray]:
    """Rank-wise metrics for both measurements."""
    residual = coeff_pred - coeff_gen
    rms_gen = _rms(coeff_gen)
    rms_pred = _rms(coeff_pred)

    # M1: does the Gaussian gain reproduce the observed coefficient scale?
    ratio = rms_gen / rms_pred
    nrmse = _rms(residual) / rms_gen
    mad_ratio = np.mean(np.abs(coeff_gen), axis=0) / np.mean(np.abs(coeff_pred), axis=0)
    slope_pred, intercept_pred, corr_pred = _ols(coeff_pred, coeff_gen)

    # M2: is the final coefficient a linear function of the initial alignment?
    slope_q, intercept_q, corr_q = _ols(alignment, coeff_gen)

    return {
        "rank": np.arange(1, lam.size + 1, dtype=np.int64),
        "lambda": lam,
        "gain_heun": gain_heun,
        "gain_ode": gain_ode,
        "gain_rel_diff": gain_heun / gain_ode - 1.0,
        "mu_proj": mu_proj,
        # magnitudes
        "rms_gen": rms_gen,
        "rms_pred": rms_pred,
        "rms_gen_over_sqrt_lambda": rms_gen / np.sqrt(lam),
        "magnitude_ratio": ratio,
        "magnitude_rel_diff": ratio - 1.0,
        "magnitude_abs_diff": rms_gen - rms_pred,
        "mad_ratio": mad_ratio,
        # paired agreement
        "nrmse": nrmse,
        "bias": residual.mean(axis=0),
        "bias_over_rms_gen": residual.mean(axis=0) / rms_gen,
        "slope_pred_to_gen": slope_pred,
        "intercept_pred_to_gen": intercept_pred,
        "r2_pred_to_gen": corr_pred**2,
        # alignment regression
        "mean_gen": coeff_gen.mean(axis=0),
        "mean_pred": coeff_pred.mean(axis=0),
        "slope_q": slope_q,
        "slope_q_predicted": gain_heun * sigma_t,
        "slope_q_rel_diff": slope_q / (gain_heun * sigma_t) - 1.0,
        "intercept_q": intercept_q,
        "intercept_q_predicted": -gain_heun * mu_proj,
        "r2_q": corr_q**2,
        "delta_r2_cubic": _cubic_gain(alignment, coeff_gen),
    }


# ---------------------------------------------------------------------------
# per-class driver
# ---------------------------------------------------------------------------


def analyze_class(
    class_idx: int,
    latents: torch.Tensor,
    args: argparse.Namespace,
    results_root: Path,
    device: torch.device,
) -> Dict:
    paths = class_paths(class_idx)
    config = load_class_config(paths)
    num_steps = int(config.get("num_steps", DEFAULT_NUM_STEPS))
    sigma_min = float(config.get("sigma_min", DEFAULT_SIGMA_MIN))
    sigma_max = float(config.get("sigma_max", DEFAULT_SIGMA_MAX))
    rho = float(config.get("rho", DEFAULT_RHO))
    seed_offset = int(config.get("seed_offset", 0))
    if seed_offset != 0:
        raise ValueError(f"class {class_idx} uses seed_offset={seed_offset}; latents are cached for 0")

    t_steps = build_sigma_schedule(num_steps, sigma_min, sigma_max, rho)
    check_schedule(t_steps, config)
    sigma_t = float(t_steps[0])

    cache_path = results_root / "basis_cache" / f"class_{class_idx:03d}.npz"
    u_np, lam_np, ortho_error = load_top_basis(paths, args.top_k, cache_path)
    mu_np = load_mean(paths)

    u_top = torch.from_numpy(u_np).to(device)
    mu = torch.from_numpy(mu_np).to(device)

    n_samples = min(args.max_samples, int(latents.shape[0]))
    coeff_gen, empirical_mean = project_samples(
        paths["final"], u_top, mu, n_samples, args.batch_size, device
    )

    alignment = (latents[:n_samples] @ u_top).to(torch.float64).cpu().numpy()
    mu_proj = (mu @ u_top).to(torch.float64).cpu().numpy()

    lam = torch.from_numpy(lam_np)
    gain_heun = linear_heun_gain(lam, t_steps, num_steps).numpy()
    gain_ode = exact_ode_gain(lam, sigma_t).numpy()

    coeff_pred = gain_heun * (sigma_t * alignment - mu_proj)

    metrics = compute_metrics(
        alignment, coeff_gen, coeff_pred, lam_np, gain_heun, gain_ode, mu_proj, sigma_t
    )
    centres, bin_gen, bin_pred = _quantile_bins(
        alignment, coeff_gen, coeff_pred, N_QUANTILE_BINS
    )

    mean_rel_diff = float(
        np.linalg.norm(empirical_mean - mu_np) / max(np.linalg.norm(mu_np), 1e-12)
    )

    per_class_dir = results_root / "per_class"
    per_class_dir.mkdir(parents=True, exist_ok=True)
    np.savez(
        per_class_dir / f"class_{class_idx:03d}_metrics.npz",
        class_idx=np.asarray(class_idx),
        n_samples=np.asarray(n_samples),
        sigma_t=np.asarray(sigma_t),
        bin_centres=centres,
        bin_gen=bin_gen,
        bin_pred=bin_pred,
        **metrics,
    )
    if args.save_coeffs:
        np.savez(
            per_class_dir / f"class_{class_idx:03d}_coeffs.npz",
            alignment=alignment.astype(np.float32),
            coeff_gen=coeff_gen.astype(np.float32),
            coeff_pred=coeff_pred.astype(np.float32),
        )

    def band(name: str, upto: int) -> float:
        return float(np.mean(metrics[name][:upto]))

    summary = {
        "class_idx": class_idx,
        "n_samples": n_samples,
        "top_k": args.top_k,
        "sigma_t": sigma_t,
        "num_steps": num_steps,
        "ortho_error": ortho_error,
        "mean_rel_diff": mean_rel_diff,
        "lambda_top1": float(lam_np[0]),
        "lambda_topk": float(lam_np[-1]),
        "source": str(paths["final"]),
    }
    for upto in (1, 3, 5, 10, args.top_k):
        tag = f"top{upto}"
        summary[f"magnitude_ratio_{tag}"] = band("magnitude_ratio", upto)
        summary[f"nrmse_{tag}"] = band("nrmse", upto)
        summary[f"r2_q_{tag}"] = band("r2_q", upto)
        summary[f"slope_q_rel_diff_{tag}"] = band("slope_q_rel_diff", upto)
        summary[f"delta_r2_cubic_{tag}"] = band("delta_r2_cubic", upto)

    with (per_class_dir / f"class_{class_idx:03d}_summary.json").open("w") as handle:
        json.dump(summary, handle, indent=2)

    del u_top, mu
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return summary


# ---------------------------------------------------------------------------
# seed reproduction check
# ---------------------------------------------------------------------------


def load_cond_model(path: Path, device: torch.device):
    with path.open("rb") as handle:
        payload = pickle.load(handle)
    if isinstance(payload, dict):
        for key in ("ema", "net", "model"):
            if key in payload:
                payload = payload[key]
                break
        else:
            raise KeyError(f"{path} contains none of ema/net/model")
    return payload.to(device).eval().requires_grad_(False)


@torch.no_grad()
def verify_seeds(class_idx: int, n_check: int, device: torch.device, results_root: Path) -> Dict:
    """Regenerate a few samples from their seeds and compare against final.npy.

    Everything downstream assumes the recovered initial noise is the noise that
    produced the stored samples.  This reruns the real conditional model on that
    noise and measures the discrepancy.  The stored samples are float16, so the
    floor is the quantisation step, not zero.
    """
    paths = class_paths(class_idx)
    config = load_class_config(paths)
    num_steps = int(config["num_steps"])
    t_steps = build_sigma_schedule(
        num_steps, float(config["sigma_min"]), float(config["sigma_max"]), float(config["rho"])
    )
    check_schedule(t_steps, config)
    t_steps = t_steps.to(device)

    net = load_cond_model(COND_MODEL_PATH, device)
    label_dim = int(getattr(net, "label_dim", 0))
    labels = torch.zeros(n_check, label_dim, device=device, dtype=torch.float32)
    labels[:, class_idx] = 1.0

    latents = make_latents(n_check).to(torch.float64).to(device).reshape(n_check, *IMAGE_SHAPE)
    x = latents * t_steps[0]
    for i in range(num_steps):
        t_cur = t_steps[i]
        t_next = t_steps[i + 1]
        denoised = net(x.to(torch.float32), t_cur, labels).to(torch.float64)
        d_cur = (x - denoised) / t_cur
        x_next = x + (t_next - t_cur) * d_cur
        if i < num_steps - 1:
            denoised2 = net(x_next.to(torch.float32), t_next, labels).to(torch.float64)
            d_prime = (x_next - denoised2) / t_next
            x_next = x + (t_next - t_cur) * 0.5 * (d_cur + d_prime)
        x = x_next

    stored = np.asarray(np.load(paths["final"], mmap_mode="r")[:n_check], dtype=np.float64)
    produced = x.cpu().numpy()
    diff = np.abs(produced - stored)
    rel_l2 = float(np.linalg.norm(produced - stored) / max(np.linalg.norm(stored), 1e-12))
    per_sample = [
        float(np.linalg.norm(produced[i] - stored[i]) / max(np.linalg.norm(stored[i]), 1e-12))
        for i in range(n_check)
    ]
    float16_eps = float(np.spacing(np.float16(1.0)))

    # The test is whether these samples came from these seeds, not whether the
    # arithmetic is bit-reproducible.  Rerunning 63 float32 network evaluations
    # on a different GPU moves individual pixels by ~1e-2 while leaving the
    # image itself intact, so the per-pixel maximum is reported but not judged.
    # Pairing a sample against a neighbouring seed instead gives a relative L2
    # of order 1, three orders of magnitude above the matched case.
    report = {
        "class_idx": class_idx,
        "n_checked": n_check,
        "relative_l2": rel_l2,
        "relative_l2_per_sample_max": float(max(per_sample)),
        "mean_abs_diff": float(diff.mean()),
        "max_abs_diff": float(diff.max()),
        "fraction_above_1e-2": float((diff > 1e-2).mean()),
        "float16_eps_at_1": float16_eps,
        "criterion": "relative_l2 < 1e-2 per sample and mean_abs_diff below the float16 step",
        "passed": bool(max(per_sample) < 1e-2 and diff.mean() < float16_eps),
    }
    results_root.mkdir(parents=True, exist_ok=True)
    with (results_root / "verify_seeds.json").open("w") as handle:
        json.dump(report, handle, indent=2)
    return report


# ---------------------------------------------------------------------------
# entry point
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description=__doc__.split("\n")[0],
    )
    parser.add_argument("--results-root", type=Path, default=SCRIPT_DIR / "results")
    parser.add_argument("--classes", type=int, nargs="+", default=None)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--max-samples", type=int, default=10000)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--save-coeffs", action="store_true", default=True)
    parser.add_argument("--no-save-coeffs", dest="save_coeffs", action="store_false")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--verify-seeds",
        action="store_true",
        help="regenerate a few samples from their seeds and exit",
    )
    parser.add_argument("--verify-class", type=int, default=0)
    parser.add_argument("--verify-count", type=int, default=8)
    return parser.parse_args()


def resolve_device(choice: str) -> torch.device:
    if choice == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(choice)


def main() -> int:
    args = parse_args()
    device = resolve_device(args.device)
    results_root = args.results_root.resolve()
    results_root.mkdir(parents=True, exist_ok=True)
    print(f"[setup] device={device} results={results_root}", flush=True)

    if args.verify_seeds:
        report = verify_seeds(args.verify_class, args.verify_count, device, results_root)
        print(json.dumps(report, indent=2), flush=True)
        if not report["passed"]:
            print("[verify] seed reproduction FAILED; do not trust downstream results", flush=True)
            return 1
        print("[verify] seed reproduction confirmed", flush=True)
        return 0

    classes = args.classes if args.classes is not None else discover_classes()
    if args.num_shards > 1:
        classes = classes[args.shard_id :: args.num_shards]
    print(f"[setup] {len(classes)} classes in this shard: {classes}", flush=True)
    if not classes:
        return 0

    print(f"[setup] reproducing {args.max_samples} latents from seeds", flush=True)
    started = time.time()
    latents = make_latents(args.max_samples).to(device)
    print(f"[setup] latents ready in {time.time() - started:.1f}s", flush=True)

    for class_idx in classes:
        summary_path = results_root / "per_class" / f"class_{class_idx:03d}_summary.json"
        if summary_path.is_file() and not args.overwrite:
            print(f"[class {class_idx}] already done, skipping", flush=True)
            continue
        started = time.time()
        summary = analyze_class(class_idx, latents, args, results_root, device)
        print(
            f"[class {class_idx}] {time.time() - started:.1f}s "
            f"ratio_top5={summary['magnitude_ratio_top5']:.4f} "
            f"nrmse_top5={summary['nrmse_top5']:.4f} "
            f"r2_top5={summary['r2_q_top5']:.4f} "
            f"mean_rel_diff={summary['mean_rel_diff']:.4f}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""SD-1.5 regulation benchmark: 7 guidance methods x {base, ours} on COCO-50k.

All guidance operators act on the clean (x0) latent prediction, as in the EDM2-S
benchmark (07_regulation_benchmark); for CFG this is identical to epsilon-space CFG.
Hyperparameters fixed on 2026-12-09:

| method   | setting                                              | source                              |
|----------|------------------------------------------------------|-------------------------------------|
| cfg      | w=7.5                                                | SD1.5 convention; CFG++/rescale papers |
| apg      | w=7.5, eta=0, r=7.5, beta=-0.75, momentum per step   | APG paper, SD2.1 row (same VAE)     |
| cfgpp    | lambda=0.6 (matched to w=7.5), renoise with eps_u    | CFG++ paper Table 1, SD v1.5 DDIM-50 |
| interval | w=7.5 for sigma in (0.28, 5.42], else w=1            | interval paper, SD-XL (same betas)  |
| fdg      | w_low=3, w_high=7.5, 2-level Laplacian pyramid       | FDG paper, SD2.1 row, w_high=w      |
| rescale  | w=7.5, phi=0.7, per-sample std (correction=1)        | CFG-rescale paper                   |
| epcfg    | w=7.5, robust squared energy, percentiles 45-55      | EP-CFG paper                        |
| ours     | top-5 uncond PCs, z_max=2.0, step 0 excluded         | 07 Table 2                          |
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any, Sequence

import torch

_FDG_DEPS = Path(__file__).resolve().parents[2] / "FDG" / "deps"  # pinned kornia 0.8.1
if _FDG_DEPS.is_dir() and str(_FDG_DEPS) not in sys.path:
    sys.path.insert(0, str(_FDG_DEPS))

WORK = torch.float64
CFG_WEIGHT = 7.5
INTERVAL_SIGMA = (0.28, 5.42)
Z_MAX = 2.0

METHODS: dict[str, dict[str, Any]] = {
    "cfg": {"kind": "cfg", "weight": CFG_WEIGHT},
    "apg": {"kind": "apg", "weight": CFG_WEIGHT, "eta": 0.0, "radius": 7.5, "beta": -0.75},
    "cfgpp": {"kind": "cfgpp", "lambda": 0.6},
    "interval": {"kind": "interval", "weight": CFG_WEIGHT, "sigma_lo": INTERVAL_SIGMA[0], "sigma_hi": INTERVAL_SIGMA[1]},
    "fdg": {"kind": "fdg", "w_low": 3.0, "w_high": CFG_WEIGHT},
    "rescale": {"kind": "rescale", "weight": CFG_WEIGHT, "phi": 0.7},
    "epcfg": {"kind": "epcfg", "weight": CFG_WEIGHT, "low": 45.0, "high": 55.0},
}
METHOD_ORDER = ("cfg", "apg", "cfgpp", "interval", "fdg", "rescale", "epcfg")
RUNS = [f"{name}__{variant}" for name in METHOD_ORDER for variant in ("base", "ours")]


def per_sample(x: torch.Tensor) -> list[int]:
    return [-1] + [1] * (x.ndim - 1)


class Guidance:
    """Combine conditional/unconditional x0 predictions; one call per DDIM step."""

    def __init__(self, spec: dict[str, Any]):
        self.spec = dict(spec)
        self.kind = spec["kind"]
        self.momentum: torch.Tensor | None = None
        self.calls = 0
        self.rescaled = 0
        self.fallbacks = 0
        self.diff_norm_sum = 0.0
        self.diff_norm_count = 0
        if self.kind == "fdg":
            import kornia  # noqa: F401  (fail early if the pinned copy is missing)

    def reset(self) -> None:
        self.momentum = None

    def needs_uncond(self, active: bool) -> bool:
        return not (self.kind == "interval" and not active)

    @torch.no_grad()
    def __call__(self, c: torch.Tensor, u: torch.Tensor | None, active: bool = True) -> torch.Tensor:
        self.calls += 1
        c = c.to(WORK)
        if self.kind == "interval" and not active:
            return c
        u = u.to(WORK)
        s = self.spec
        if self.kind in ("cfg", "interval"):
            return u + s["weight"] * (c - u)
        if self.kind == "cfgpp":
            return u + s["lambda"] * (c - u)
        if self.kind == "apg":
            diff = c - u
            norms = diff.flatten(1).norm(dim=1)
            self.diff_norm_sum += float(norms.sum())
            self.diff_norm_count += norms.numel()
            self.momentum = diff if self.momentum is None else diff + s["beta"] * self.momentum
            m = self.momentum
            norm = m.flatten(1).norm(dim=1)
            scale = torch.clamp(s["radius"] / norm.clamp_min(1e-30), max=1.0)
            self.rescaled += int((scale < 1).sum())
            m_bar = m * scale.reshape(per_sample(m))
            fc = c.flatten(1)
            coef = (m_bar.flatten(1) * fc).sum(1) / (fc * fc).sum(1).clamp_min(torch.finfo(WORK).tiny)
            m_par = coef.reshape(per_sample(c)) * c
            return c + (s["weight"] - 1.0) * ((m_bar - m_par) + s["eta"] * m_par)
        if self.kind == "fdg":
            from kornia.geometry.transform import build_laplacian_pyramid, pyrup

            pc = build_laplacian_pyramid(c.float(), 2, border_type="reflect", align_corners=False)
            pu = build_laplacian_pyramid(u.float(), 2, border_type="reflect", align_corners=False)
            bands = [cb + (w - 1.0) * (cb - ub) for cb, ub, w in zip(pc, pu, [s["w_high"], s["w_low"]])]
            return (pyrup(bands[1], border_type="reflect", align_corners=False) + bands[0]).to(WORK)
        guided = u + s["weight"] * (c - u)
        if self.kind == "rescale":
            std_c = c.std((1, 2, 3), keepdim=True, correction=1)
            std_g = guided.std((1, 2, 3), keepdim=True, correction=1)
            valid = std_g > 1e-12
            self.fallbacks += int((~valid).sum())
            ratio = torch.where(valid, std_c / std_g.clamp_min(1e-12), torch.ones_like(std_g))
            return guided * ((1 - s["phi"]) + s["phi"] * ratio)
        if self.kind == "epcfg":
            square = torch.cat([c, guided]).float().flatten(1).square()
            q = torch.tensor([s["low"] / 100, s["high"] / 100], device=c.device)
            bounds = torch.quantile(square, q, dim=1, interpolation="linear")
            mask = (square >= bounds[0, :, None]) & (square <= bounds[1, :, None])
            energy_c, energy_g = (square * mask).sum(1, dtype=WORK).chunk(2)
            valid = energy_g > 1e-12
            self.fallbacks += int((~valid).sum())
            ratio = torch.where(valid, (energy_c / energy_g.clamp_min(1e-12)).sqrt(), torch.ones_like(energy_g))
            return guided * ratio.reshape(per_sample(guided))
        raise ValueError(self.kind)

    def stats(self) -> dict[str, Any]:
        out = {"calls": self.calls}
        if self.kind == "apg":
            out.update(rescaled_samples=self.rescaled,
                       mean_diff_norm=self.diff_norm_sum / max(self.diff_norm_count, 1))
        if self.kind in ("rescale", "epcfg"):
            out["zero_denominator_fallbacks"] = self.fallbacks
        return out


class DDIMSchedule:
    """DDIM (eta=0) coefficients for the SD-1.5 leading 50-step schedule."""

    def __init__(self, scheduler, num_steps: int, device: torch.device):
        scheduler.set_timesteps(num_steps, device="cpu")
        self.timesteps = scheduler.timesteps.clone()
        ac = scheduler.alphas_cumprod.to(WORK)
        final = ac[0] if not scheduler.config.set_alpha_to_one else torch.tensor(1.0, dtype=WORK)
        step = scheduler.config.num_train_timesteps // num_steps
        prev = [ac[t - step] if t - step >= 0 else final for t in self.timesteps.tolist()]
        self.ab = ac[self.timesteps].to(device)
        self.ab_prev = torch.stack(prev).to(device)
        self.sigma = ((1 - self.ab) / self.ab).sqrt()

    def __len__(self) -> int:
        return len(self.timesteps)

    def interval_steps(self, lo: float, hi: float) -> list[int]:
        return [i for i, s in enumerate(self.sigma.tolist()) if lo < s <= hi]


class CubicDamping:
    """Cubic PC damping in x_sigma = x_t / sqrt(alpha_bar_t), on a given set of entering steps.

    Same operator as ``sd21.common.CubicPCDamping`` (07 PROTOCOL.md), but the active steps
    are an argument so interval runs renormalize the weights over the interval only.
    """

    def __init__(self, basis_path: str, z_max: float, schedule: DDIMSchedule, active_steps: Sequence[int], device):
        payload = torch.load(basis_path, map_location="cpu", weights_only=False)
        self.U = payload["U"].to(device, WORK).contiguous()
        self.mean = payload["mean"].to(device, WORK).reshape(-1)
        self.eigenvalues = payload["eigenvalues"].to(device, WORK).reshape(-1)
        self.active_steps = list(active_steps)
        sigma = schedule.sigma[self.active_steps].reshape(-1, 1)
        scale_sq = self.eigenvalues.reshape(1, -1) + sigma.square()
        omega = sigma.square() / scale_sq.square()
        normalizer = (omega * scale_sq[-1:] / scale_sq).sum(0, keepdim=True)
        self.scale_sq = scale_sq
        self.weights = omega / normalizer
        self.two_alpha_w = 2.0 * (1.0 / (2.0 * z_max**2)) * self.weights
        self.row = {step: i for i, step in enumerate(self.active_steps)}
        self.sqrt_ab = schedule.ab.sqrt()
        self.z_max = z_max
        self.reference_sigma = float(sigma[-1, 0])
        self.source_metadata = payload.get("source_metadata", {})
        self.gain_sum = torch.zeros_like(self.eigenvalues)
        self.applications = 0

    @torch.no_grad()
    def __call__(self, x: torch.Tensor, step: int) -> torch.Tensor:
        row = self.row.get(step)
        if row is None:
            return x
        dtype, shape = x.dtype, x.shape
        flat = (x.to(WORK) / self.sqrt_ab[step]).reshape(shape[0], -1)
        coords = (flat - self.mean) @ self.U
        gain = torch.rsqrt(1.0 + self.two_alpha_w[row] * coords.square() / self.scale_sq[row])
        flat = flat + ((gain - 1.0) * coords) @ self.U.T
        self.gain_sum += gain.sum(0)
        self.applications += gain.shape[0]
        return (flat.reshape(shape) * self.sqrt_ab[step]).to(dtype)

    def config(self) -> dict[str, Any]:
        return {
            "coordinate_system": "x_sigma = x_t / sqrt(alpha_bar_t), sigma^2 = (1 - alpha_bar)/alpha_bar",
            "z_max": self.z_max, "alpha": 1.0 / (2.0 * self.z_max**2), "pcs": [0, 1, 2, 3, 4],
            "active_steps": self.active_steps, "reference_sigma": self.reference_sigma,
            "weights": self.weights.cpu().tolist(), "eigenvalues": self.eigenvalues.cpu().tolist(),
            "basis_sample_count": self.source_metadata.get("sample_count"),
        }

    def stats(self) -> dict[str, Any]:
        return {"applications": self.applications,
                "mean_gain_per_pc": (self.gain_sum / max(self.applications, 1)).cpu().tolist()}


def unet_eps(pipe, x: torch.Tensor, t, embeds: torch.Tensor) -> torch.Tensor:
    inp = x.to(pipe.unet.dtype).contiguous(memory_format=torch.channels_last)
    return pipe.unet(inp, t, encoder_hidden_states=embeds, return_dict=False)[0].to(torch.float32)


@torch.no_grad()
def sample(pipe, schedule: DDIMSchedule, guidance: Guidance, damping: CubicDamping | None,
           noise: torch.Tensor, cond: torch.Tensor, uncond: torch.Tensor, active: set[int]) -> torch.Tensor:
    """DDIM eta=0 in x0 form; returns final latents (float32)."""
    x = noise.to(torch.float32)
    guidance.reset()
    batch = x.shape[0]
    both = torch.cat([uncond.expand(batch, -1, -1), cond])
    for i, t in enumerate(schedule.timesteps.tolist()):
        if damping is not None:
            x = damping(x, i)
        ab, ab_prev = schedule.ab[i], schedule.ab_prev[i]
        is_active = i in active
        if guidance.needs_uncond(is_active):
            eps_u, eps_c = unet_eps(pipe, torch.cat([x, x]), t, both).chunk(2)
        else:
            eps_u, eps_c = None, unet_eps(pipe, x, t, cond)
        xw = x.to(WORK)
        to_x0 = lambda e: (xw - (1 - ab).sqrt() * e.to(WORK)) / ab.sqrt()  # noqa: E731
        x0 = guidance(to_x0(eps_c), None if eps_u is None else to_x0(eps_u), is_active)
        if guidance.kind == "cfgpp":
            eps = eps_u.to(WORK)
        else:
            eps = (xw - ab.sqrt() * x0) / (1 - ab).sqrt()
        x = (ab_prev.sqrt() * x0 + (1 - ab_prev).sqrt() * eps).to(torch.float32)
    return x


def finite(value: float) -> bool:
    return math.isfinite(value)

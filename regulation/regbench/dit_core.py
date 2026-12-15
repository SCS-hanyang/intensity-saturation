#!/usr/bin/env python3
"""DiT-XL/2 latent sampler with CFG/APG and covariance-PC cubic damping."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Sequence

import torch
from diffusers import DDIMScheduler, DiTPipeline

from .guidance import build_guidance


def load_pipeline(model_dir: str, device: torch.device, dtype=torch.float16):
    pipe = DiTPipeline.from_pretrained(
        model_dir, torch_dtype=dtype, local_files_only=True
    )
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    pipe.transformer.to(device).eval().requires_grad_(False)
    pipe.vae.to(device).eval().requires_grad_(False)
    return pipe


def seeded_noise(seeds: Sequence[int], shape: Sequence[int], device, dtype):
    return torch.stack(
        [
            torch.randn(
                tuple(shape), generator=torch.Generator().manual_seed(int(seed))
            )
            for seed in seeds
        ]
    ).to(device=device, dtype=dtype)


class CubicDamping:
    """Cubic PC flow in y_t=x_t/sqrt(alpha_bar)=x_0+sigma_t epsilon coordinates."""

    def __init__(self, basis_path: str, z_max: float, sigmas: torch.Tensor, device):
        payload = torch.load(basis_path, map_location="cpu")
        self.u = payload["U"].to(device, torch.float64)
        self.mean = payload["mean"].reshape(-1).to(device, torch.float64)
        self.eigenvalues = payload["eigenvalues"].to(device, torch.float64)
        self.z_max = float(z_max)
        self.alpha = 1 / (2 * self.z_max**2)
        self.sigmas = sigmas.double().to(device)
        # Initial noise (position 0) is never changed. Normalize the remaining
        # profile so cumulative dose has the same z_max interpretation as EDM2.
        scale_sq = self.eigenvalues[None] + self.sigmas[1:, None].square()
        omega = self.sigmas[1:, None].square() / scale_sq.square()
        reference_scale_sq = scale_sq[-1]
        self.weights = omega / (omega * reference_scale_sq / scale_sq).sum(
            0, keepdim=True
        )
        self.scale_sq = scale_sq
        self.two_alpha_w = 2 * self.alpha * self.weights

    @torch.inference_mode()
    def __call__(self, x_t: torch.Tensor, position: int, alpha_bar: torch.Tensor):
        if position == 0:
            return x_t
        root_alpha = alpha_bar.double().sqrt()
        y = (x_t.double() / root_alpha).reshape(x_t.shape[0], -1)
        coords = (y - self.mean[None]) @ self.u
        row = position - 1
        z_sq = coords.square() / self.scale_sq[row][None]
        gain = torch.rsqrt(1 + self.two_alpha_w[row][None] * z_sq)
        y += ((gain - 1) * coords) @ self.u.T
        return (y.reshape_as(x_t) * root_alpha).to(x_t.dtype)

    def config(self):
        return {
            "kind": "cubic_pc_damping",
            "coordinate_system": "x_t/sqrt(alpha_bar)=x0+sigma*epsilon",
            "z_max": self.z_max,
            "alpha": self.alpha,
            "basis_eigenvalues": self.eigenvalues.cpu().tolist(),
            "initial_noise_modified": False,
        }


@torch.inference_mode()
def sample_latents(
    pipe,
    seeds: Sequence[int],
    class_labels: Sequence[int] | None,
    *,
    num_steps: int,
    guidance_kind: str | None = None,
    guidance_weight: float = 4.0,
    apg_eta: float = 0.0,
    apg_radius: float = 2.5,
    apg_beta: float = -0.75,
    cubic: CubicDamping | None = None,
):
    device = pipe.transformer.device
    dtype = pipe.transformer.dtype
    batch = len(seeds)
    size = pipe.transformer.config.sample_size
    channels = pipe.transformer.config.in_channels
    x = seeded_noise(seeds, (channels, size, size), device, dtype)
    pipe.scheduler.set_timesteps(num_steps, device=device)
    timesteps = pipe.scheduler.timesteps
    alphas = pipe.scheduler.alphas_cumprod.to(device)
    guidance = None
    if guidance_kind is not None:
        guidance = build_guidance(
            guidance_kind,
            guidance_weight,
            eta=apg_eta,
            radius=apg_radius,
            beta=apg_beta,
            momentum_per="eval",
        )
        guidance.reset()
        labels = torch.as_tensor(class_labels, device=device, dtype=torch.long)
        null = torch.full_like(labels, 1000)
    else:
        null = torch.full((batch,), 1000, device=device, dtype=torch.long)

    for position, timestep in enumerate(timesteps):
        alpha_bar = alphas[int(timestep)]
        if cubic is not None:
            x = cubic(x, position, alpha_bar)
        model_input = pipe.scheduler.scale_model_input(x, timestep)
        t = timestep.expand(batch)
        if guidance is None:
            output = pipe.transformer(model_input, timestep=t, class_labels=null).sample
            epsilon = output[:, :channels]
        else:
            both_x = torch.cat((model_input, model_input))
            both_t = torch.cat((t, t))
            both_y = torch.cat((labels, null))
            output = pipe.transformer(
                both_x, timestep=both_t, class_labels=both_y
            ).sample
            cond, uncond = output[:, :channels].chunk(2)
            epsilon = guidance(cond, uncond).to(dtype)
        x = pipe.scheduler.step(epsilon, timestep, x, eta=0.0).prev_sample
    return x


def effective_sigmas(pipe, num_steps: int, device):
    pipe.scheduler.set_timesteps(num_steps, device=device)
    alpha = pipe.scheduler.alphas_cumprod.to(device)[pipe.scheduler.timesteps.long()]
    return ((1 - alpha) / alpha).sqrt()


@torch.inference_mode()
def decode(pipe, latents: torch.Tensor, batch_size: int = 4):
    images = []
    for start in range(0, len(latents), batch_size):
        x = latents[start : start + batch_size] / pipe.vae.config.scaling_factor
        y = pipe.vae.decode(x.to(pipe.vae.dtype)).sample
        images.append((y / 2 + 0.5).clamp(0, 1).float().cpu())
    return torch.cat(images)

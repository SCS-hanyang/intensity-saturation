#!/usr/bin/env python3
"""Stable Diffusion 3.5 Medium with CFG, with and without the regulation step.

Self-contained version of the generation code used for the SD 3.5 Medium
experiment in the paper (CFG weight 4.5, 40 steps, 1024x1024, r = 5,
z_max = 1.5). For every prompt it writes two images that start from the same
initial noise: ``<name>_cfg.png`` and ``<name>_cfg_ours.png``.

Examples
--------
Regenerate the ten pairs shown in the paper::

    python generate.py --examples examples.json --out outputs

A single prompt::

    python generate.py --prompt "A person looking at a train going by." --seed 5134 --out outputs

The model is gated on Hugging Face. Accept its license on the model page and
log in (``huggingface-cli login``) before the first run.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch

MODEL_ID = "stabilityai/stable-diffusion-3.5-medium"
MAX_SEQUENCE_LENGTH = 256
HERE = Path(__file__).resolve().parent
DEFAULT_BASIS = HERE / "assets" / "sd35_medium_uncond_basis_r5.pt"


class Regulation:
    """Magnitude-dependent damping along leading covariance eigenvectors.

    SD 3.5 is a rectified-flow model with state ``x_t = (1 - t) x_0 + t eps``.
    The correction is computed in the variance-exploding coordinate
    ``y = x_t / (1 - t) = x_0 + sigma eps`` with ``sigma = t / (1 - t)`` and the
    result is multiplied by ``(1 - t)`` again. Along eigenvector ``u_k`` with
    eigenvalue ``lambda_k`` the coefficient ``a = u_k^T (y - mean)`` becomes

        a <- a / sqrt(1 + w_k(sigma) * a^2 / ((lambda_k + sigma^2) * z_max^2)).

    The first step (t = 1, sigma infinite) is left unchanged.
    """

    def __init__(self, basis_path, z_max: float, scheduler, device, rank: int | None = None):
        payload = torch.load(basis_path, map_location="cpu", weights_only=True)
        U, mean, eigenvalues = payload["U"], payload["mean"], payload["eigenvalues"]
        if rank is not None:
            U, eigenvalues = U[:, :rank], eigenvalues[:rank]
        if z_max <= 0:
            raise ValueError("z_max must be positive")
        self.U = U.to(device=device, dtype=torch.float64).contiguous()
        self.mean = mean.to(device=device, dtype=torch.float64).reshape(1, -1)
        lam = eigenvalues.to(device=device, dtype=torch.float64).reshape(1, -1)

        t = scheduler.sigmas[: len(scheduler.timesteps)].to(device=device, dtype=torch.float64)
        self.one_minus_t = (1.0 - t).clamp_min(0.0)
        tiny = torch.finfo(torch.float64).tiny
        sigma = torch.where(self.one_minus_t > 0, t / self.one_minus_t.clamp_min(tiny), torch.full_like(t, math.inf))
        active = [i for i in range(1, len(sigma)) if math.isfinite(float(sigma[i]))]
        if not active:
            raise ValueError("the schedule has no step where the regulation can be applied")
        sigma_active = sigma[active].reshape(-1, 1)
        self.scale_sq = lam + sigma_active.square()                 # s_{i,k}^2 = lambda_k + sigma_i^2
        omega = sigma_active.square() / self.scale_sq.square()      # sigma_i^2 / (lambda_k + sigma_i^2)^2
        normalizer = (omega * self.scale_sq[-1:, :] / self.scale_sq).sum(dim=0, keepdim=True)
        self.weights = omega / normalizer                           # w_{i,k}
        self.row = {step: row for row, step in enumerate(active)}
        self.inv_z_max_sq = 1.0 / float(z_max) ** 2

    @torch.no_grad()
    def __call__(self, latents: torch.Tensor, step_index: int) -> torch.Tensor:
        row = self.row.get(int(step_index))
        if row is None:
            return latents
        shape, dtype = latents.shape, latents.dtype
        one_minus_t = self.one_minus_t[step_index]
        flat = (latents.to(torch.float64) / one_minus_t).reshape(shape[0], -1)
        coeff = (flat - self.mean) @ self.U
        z_sq = coeff.square() / self.scale_sq[row].reshape(1, -1)
        gain = torch.rsqrt(1.0 + self.weights[row].reshape(1, -1) * z_sq * self.inv_z_max_sq)
        flat = flat + ((gain - 1.0) * coeff) @ self.U.T
        return (flat.reshape(shape) * one_minus_t).to(dtype)


def load_pipeline(model_id: str, device: torch.device, dtype: torch.dtype):
    from diffusers import StableDiffusion3Pipeline

    pipe = StableDiffusion3Pipeline.from_pretrained(model_id, torch_dtype=dtype)
    pipe.set_progress_bar_config(disable=True)
    if pipe.scheduler.config.get("use_dynamic_shifting", False):
        raise ValueError("this code assumes a fixed-shift FlowMatchEuler schedule")
    return pipe.to(device)


@torch.no_grad()
def sample(pipe, prompts, seeds, weight, regulation, device, dtype, num_steps, resolution):
    """CFG sampling; ``regulation`` is applied to the state at the start of each step."""
    from diffusers.utils.torch_utils import randn_tensor

    cond, uncond, pooled, uncond_pooled = pipe.encode_prompt(
        prompt=list(prompts), prompt_2=None, prompt_3=None, device=device,
        num_images_per_prompt=1, do_classifier_free_guidance=True,
        negative_prompt=[""] * len(prompts), max_sequence_length=MAX_SEQUENCE_LENGTH,
    )
    embeds = torch.cat([uncond, cond])
    pooled = torch.cat([uncond_pooled, pooled])

    size = resolution // pipe.vae_scale_factor
    shape = (len(seeds), int(pipe.transformer.config.in_channels), size, size)
    generators = [torch.Generator(device="cpu").manual_seed(int(seed)) for seed in seeds]
    latents = randn_tensor(shape, generator=generators, device=device, dtype=dtype)

    pipe.scheduler.set_timesteps(num_steps, device=device)
    for step_index, timestep in enumerate(pipe.scheduler.timesteps):
        if regulation is not None:
            latents = regulation(latents, step_index)
        model_input = torch.cat([latents, latents])
        prediction = pipe.transformer(
            hidden_states=model_input, timestep=timestep.expand(model_input.shape[0]),
            encoder_hidden_states=embeds, pooled_projections=pooled,
            joint_attention_kwargs=None, return_dict=False,
        )[0]
        d_uncond, d_cond = prediction.to(torch.float64).chunk(2)
        guided = (d_uncond + weight * (d_cond - d_uncond)).to(latents.dtype)
        latents = pipe.scheduler.step(guided, timestep, latents, return_dict=False)[0]
    return latents


@torch.no_grad()
def decode(pipe, latents):
    scaled = latents.to(pipe.vae.dtype) / float(pipe.vae.config.scaling_factor) + float(pipe.vae.config.shift_factor)
    return pipe.image_processor.postprocess(pipe.vae.decode(scaled, return_dict=False)[0], output_type="pil")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--examples", help="JSON file with an 'examples' list of {index, seed, prompt}")
    source.add_argument("--prompt", help="a single prompt")
    parser.add_argument("--seed", type=int, default=0, help="initial-noise seed for --prompt")
    parser.add_argument("--out", default="outputs")
    parser.add_argument("--basis", default=str(DEFAULT_BASIS))
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument("--guidance_weight", type=float, default=4.5)
    parser.add_argument("--z_max", type=float, default=1.5)
    parser.add_argument("--rank", type=int, default=5, help="number of leading eigenvectors (at most 5 with the supplied basis)")
    parser.add_argument("--num_steps", type=int, default=40)
    parser.add_argument("--resolution", type=int, default=1024)
    parser.add_argument("--dtype", choices=("float16", "bfloat16", "float32"), default="bfloat16")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--skip_baseline", action="store_true", help="only write the regulated image")
    args = parser.parse_args()

    if args.examples:
        items = [(f"{e['index']:05d}", e["prompt"], e["seed"]) for e in json.loads(Path(args.examples).read_text())["examples"]]
    else:
        items = [(f"seed{args.seed}", args.prompt, args.seed)]

    device = torch.device(args.device)
    dtype = getattr(torch, args.dtype)
    pipe = load_pipeline(args.model, device, dtype)
    pipe.scheduler.set_timesteps(args.num_steps, device=device)
    regulation = Regulation(args.basis, args.z_max, pipe.scheduler, device, rank=args.rank)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    for name, prompt, seed in items:
        variants = [("cfg_ours", regulation)] if args.skip_baseline else [("cfg", None), ("cfg_ours", regulation)]
        for suffix, reg in variants:
            latents = sample(pipe, [prompt], [seed], args.guidance_weight, reg, device, dtype, args.num_steps, args.resolution)
            decode(pipe, latents)[0].save(out / f"{name}_{suffix}.png")
        print(f"{name}: {prompt}", flush=True)


if __name__ == "__main__":
    main()

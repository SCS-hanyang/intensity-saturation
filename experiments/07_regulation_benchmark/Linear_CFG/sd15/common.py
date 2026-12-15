#!/usr/bin/env python3
"""Shared Stable Diffusion 1.5 machinery for the regulation benchmark.

Fixed protocol (decided 2026-12-09):
* model: stable-diffusion-v1-5/stable-diffusion-v1-5 (local HF cache), 512x512
* sampler: DDIM, 50 steps, eta=0, leading spacing, steps_offset=1 (SD1.5 config)
* safety checker disabled (it replaces flagged images with black frames, which
  would contaminate ECA)
* scheduler state in float32, UNet in float16
* initial noise: one CPU generator per sample, seed = sample index
"""

from __future__ import annotations

import os
from typing import Sequence

import torch

# stable-diffusion-v1-5 commit 451f4fe, loaded by local path (offline hub lookup by repo id
# fails on the nodes). node2 has it under the runwayml name, the main server under both;
# the UNet safetensors hashes are identical (19da7aaa...).
_SNAPSHOT = "snapshots/451f4fe16113bff5a5d2269ed5ad43b0592e9a14"
_MODEL_CANDIDATES = (
    f"/path/to/datasets/huggingface/hub/models--runwayml--stable-diffusion-v1-5/{_SNAPSHOT}",
    f"/path/to/datasets/huggingface/hub/models--stable-diffusion-v1-5--stable-diffusion-v1-5/{_SNAPSHOT}",
)
MODEL_ID = next((path for path in _MODEL_CANDIDATES if os.path.isdir(path)), _MODEL_CANDIDATES[0])
DEFAULT_NUM_STEPS = 50
DEFAULT_RESOLUTION = 512
STATE_DTYPE = torch.float32


def torch_dtype(name: str) -> torch.dtype:
    values = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}
    try:
        return values[name]
    except KeyError as error:
        raise ValueError(f"unsupported dtype {name!r}; choose from {sorted(values)}") from error


def enable_fast_math() -> None:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True


def load_pipeline(model_id: str, device: torch.device, dtype: torch.dtype):
    from diffusers import DDIMScheduler, StableDiffusionPipeline

    pipe = StableDiffusionPipeline.from_pretrained(
        model_id,
        torch_dtype=dtype,
        safety_checker=None,
        feature_extractor=None,
        requires_safety_checker=False,
    )
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    config = pipe.scheduler.config
    expected = {
        "prediction_type": "epsilon",
        "timestep_spacing": "leading",
        "steps_offset": 1,
        "set_alpha_to_one": False,
        "clip_sample": False,
        "beta_schedule": "scaled_linear",
    }
    wrong = {key: config.get(key) for key, value in expected.items() if config.get(key) != value}
    if wrong:
        raise ValueError(f"unexpected DDIM scheduler config: {wrong}")
    if pipe.safety_checker is not None:
        raise RuntimeError("safety checker must be disabled")
    pipe.set_progress_bar_config(disable=True)
    pipe.to(device)
    pipe.unet.to(memory_format=torch.channels_last)
    pipe.unet.eval()
    pipe.vae.eval()
    pipe.text_encoder.eval()
    return pipe


def latent_shape(pipe, resolution: int) -> tuple[int, int, int]:
    factor = 2 ** (len(pipe.vae.config.block_out_channels) - 1)
    return (pipe.unet.config.in_channels, resolution // factor, resolution // factor)


def seeded_noise(seeds: Sequence[int], shape: Sequence[int]) -> torch.Tensor:
    rows = []
    for seed in seeds:
        generator = torch.Generator(device="cpu").manual_seed(int(seed))
        rows.append(torch.randn(tuple(shape), generator=generator, dtype=torch.float32))
    return torch.stack(rows)


@torch.no_grad()
def encode_empty_prompt(pipe, device: torch.device) -> torch.Tensor:
    embeds = pipe.encode_prompt(
        prompt=[""], device=device, num_images_per_prompt=1, do_classifier_free_guidance=False
    )[0]
    return embeds


@torch.no_grad()
def sample_unconditional_latents(
    pipe,
    seeds: Sequence[int],
    empty_embeds: torch.Tensor,
    *,
    num_steps: int,
    resolution: int,
) -> torch.Tensor:
    """Empty-prompt sampling without guidance (guidance_scale=1, one UNet call per step)."""
    device = empty_embeds.device
    unet_dtype = pipe.unet.dtype
    shape = latent_shape(pipe, resolution)
    pipe.scheduler.set_timesteps(num_steps, device=device)
    latents = seeded_noise(seeds, shape).to(device=device, dtype=STATE_DTYPE)
    latents = latents * pipe.scheduler.init_noise_sigma
    embeds = empty_embeds.expand(len(seeds), -1, -1)
    for timestep in pipe.scheduler.timesteps:
        model_input = pipe.scheduler.scale_model_input(latents, timestep)
        model_input = model_input.to(unet_dtype).contiguous(memory_format=torch.channels_last)
        eps = pipe.unet(model_input, timestep, encoder_hidden_states=embeds, return_dict=False)[0]
        latents = pipe.scheduler.step(eps.to(STATE_DTYPE), timestep, latents, eta=0.0, return_dict=False)[0]
    return latents

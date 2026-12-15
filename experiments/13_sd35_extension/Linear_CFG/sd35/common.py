#!/usr/bin/env python3
"""Shared SD-3.5-medium generation machinery for the cubic z_max sweep.

Differences from ``sd21.common``:

* the model is a rectified-flow transformer sampled with
  ``FlowMatchEulerDiscreteScheduler`` (x_t = (1 - t) x_0 + t eps), so the cubic
  operator works in the variance-exploding coordinate
  ``x_sigma = x_t / (1 - t)`` with ``sigma_t = t / (1 - t)``;
* prompts are encoded by CLIP-L, CLIP-G and T5-XXL and the transformer takes
  pooled projections in addition to the token sequence;
* the initial noise follows ``diffusers.utils.torch_utils.randn_tensor`` with one
  CPU generator per sample (seed = prompt index), the same convention the
  unconditional latent shards were produced with.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import PIL.Image
import torch

from edm2.apg_guidance import build_guidance


MODEL_ID = "stabilityai/stable-diffusion-3.5-medium"
DEFAULT_RESOLUTION = 1024
DEFAULT_NUM_STEPS = 40
DEFAULT_GUIDANCE_WEIGHT = 4.5
MAX_SEQUENCE_LENGTH = 256

METHODS = (
    {"name": "cfg", "guidance": "cfg", "z_max": None},
    {"name": "cfg_cubic_z15", "guidance": "cfg", "z_max": 1.5},
    {"name": "cfg_cubic_z2", "guidance": "cfg", "z_max": 2.0},
    {"name": "cfg_cubic_z25", "guidance": "cfg", "z_max": 2.5},
)


def method_spec(index: int) -> dict[str, Any]:
    if not 0 <= index < len(METHODS):
        raise ValueError(f"method index must be in [0, {len(METHODS) - 1}], got {index}")
    return dict(METHODS[index])


@dataclass(frozen=True)
class PromptRecord:
    index: int
    prompt: str
    seed: int
    relative_path: str
    style: str | None = None
    style_index: int | None = None
    image_id: int | None = None
    annotation_id: int | None = None

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "PromptRecord":
        fields = cls.__dataclass_fields__
        return cls(**{key: value.get(key) for key in fields})


def read_jsonl(path: str | os.PathLike[str]) -> list[PromptRecord]:
    records = []
    with open(path, encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                records.append(PromptRecord.from_dict(json.loads(line)))
            except (TypeError, ValueError) as error:
                raise ValueError(f"invalid record at {path}:{line_number}: {error}") from error
    for expected, record in enumerate(records):
        if record.index != expected:
            raise ValueError(
                f"prompt indices must be contiguous: row {expected} has index {record.index}"
            )
    return records


def image_path(split_root: str | os.PathLike[str], record: PromptRecord) -> Path:
    return Path(split_root) / record.relative_path


def torch_dtype(name: str) -> torch.dtype:
    values = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    try:
        return values[name]
    except KeyError as error:
        raise ValueError(f"unsupported dtype {name!r}; choose from {sorted(values)}") from error


def load_pipeline(model_id: str, device: torch.device, dtype: torch.dtype, *, keep_text_encoders: bool = True):
    """Assemble ``StableDiffusion3Pipeline`` from its components.

    The local Hugging Face cache of SD3.5-medium has no ``model_index.json``, so the
    pipeline is built component by component (same as
    ``latent_eigenvectors_multimodel_20260917/generate.py``).
    """
    try:
        from diffusers import (
            AutoencoderKL,
            FlowMatchEulerDiscreteScheduler,
            SD3Transformer2DModel,
            StableDiffusion3Pipeline,
        )
        from transformers import (
            CLIPTextModelWithProjection,
            CLIPTokenizer,
            T5EncoderModel,
            T5TokenizerFast,
        )
    except ImportError as error:
        raise RuntimeError("install diffusers and transformers before generation") from error

    pipe = StableDiffusion3Pipeline(
        transformer=SD3Transformer2DModel.from_pretrained(model_id, subfolder="transformer", torch_dtype=dtype),
        scheduler=FlowMatchEulerDiscreteScheduler.from_pretrained(model_id, subfolder="scheduler"),
        vae=AutoencoderKL.from_pretrained(model_id, subfolder="vae", torch_dtype=dtype),
        text_encoder=CLIPTextModelWithProjection.from_pretrained(model_id, subfolder="text_encoder", torch_dtype=dtype),
        tokenizer=CLIPTokenizer.from_pretrained(model_id, subfolder="tokenizer"),
        text_encoder_2=CLIPTextModelWithProjection.from_pretrained(model_id, subfolder="text_encoder_2", torch_dtype=dtype),
        tokenizer_2=CLIPTokenizer.from_pretrained(model_id, subfolder="tokenizer_2"),
        text_encoder_3=T5EncoderModel.from_pretrained(model_id, subfolder="text_encoder_3", torch_dtype=dtype),
        tokenizer_3=T5TokenizerFast.from_pretrained(model_id, subfolder="tokenizer_3"),
    )
    pipe.set_progress_bar_config(disable=True)
    if pipe.scheduler.config.get("use_dynamic_shifting", False):
        raise ValueError("this experiment assumes a fixed-shift FlowMatchEuler schedule")
    pipe.transformer.to(device).eval()
    pipe.vae.to(device).eval()
    if keep_text_encoders:
        for name in ("text_encoder", "text_encoder_2", "text_encoder_3"):
            getattr(pipe, name).to(device).eval()
    return pipe


def drop_text_encoders(pipe) -> None:
    """Free the three text encoders after the prompt embeddings have been computed."""
    for name in ("text_encoder", "text_encoder_2", "text_encoder_3"):
        module = getattr(pipe, name)
        if module is not None:
            module.to("cpu")
        setattr(pipe, name, None)
    torch.cuda.empty_cache()


def latent_shape(pipe, resolution: int) -> tuple[int, int, int]:
    size = resolution // pipe.vae_scale_factor
    return (int(pipe.transformer.config.in_channels), size, size)


def flow_sigmas(scheduler, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(sigma_ve, one_minus_t)`` for the scheduler's concrete step list.

    ``scheduler.sigmas`` holds the flow-matching time t of each step (plus a trailing
    zero). With x_t = (1 - t) x_0 + t eps, the variance-exploding state
    x_t / (1 - t) = x_0 + sigma eps has sigma = t / (1 - t). The first step has
    t = 1 (sigma infinite) and is never an active damping step.
    """
    t = scheduler.sigmas[: len(scheduler.timesteps)].to(device=device, dtype=torch.float64)
    one_minus_t = (1.0 - t).clamp_min(0.0)
    sigma = torch.where(one_minus_t > 0, t / one_minus_t.clamp_min(torch.finfo(torch.float64).tiny), torch.full_like(t, math.inf))
    return sigma, one_minus_t


class CubicPCDamping:
    """Cubic PC damping in the rectified-flow variance-exploding coordinate.

    The gain rule is the one in ``method_cubic_pc_damping.md``:

        c <- c / sqrt(1 + 2 alpha w_k(sigma) c^2 / (lambda_k + sigma^2))

    computed on ``x_sigma = x_t / (1 - t)`` with ``sigma = t / (1 - t)``, then mapped
    back to the scheduler state by multiplying with ``(1 - t)``.
    """

    def __init__(
        self,
        basis_path: str,
        z_max: float,
        scheduler,
        device: torch.device,
        *,
        exclude_first_step: bool = True,
        expected_model: str | None = None,
        expected_num_steps: int | None = None,
    ) -> None:
        payload = torch.load(basis_path, map_location="cpu", weights_only=False)
        required = {"U", "mean", "eigenvalues", "selected"}
        missing = required.difference(payload)
        if missing:
            raise KeyError(f"basis file is missing keys: {sorted(missing)}")
        if z_max <= 0:
            raise ValueError("z_max must be positive")

        self.U = payload["U"].to(device=device, dtype=torch.float64).contiguous()
        self.mean = payload["mean"].to(device=device, dtype=torch.float64).reshape(-1)
        self.eigenvalues = payload["eigenvalues"].to(device=device, dtype=torch.float64).reshape(-1)
        if self.U.shape[0] != self.mean.numel():
            raise ValueError("basis U and mean dimensions differ")
        if self.U.shape[1] != self.eigenvalues.numel():
            raise ValueError("basis U and eigenvalue counts differ")

        sigma, one_minus_t = flow_sigmas(scheduler, device)
        first = 1 if exclude_first_step else 0
        self.active_steps = [step for step in range(first, len(sigma)) if math.isfinite(float(sigma[step]))]
        if not self.active_steps:
            raise ValueError("cubic damping needs at least one active scheduler step")
        active_sigma = sigma[self.active_steps].reshape(-1, 1)
        scale_sq = self.eigenvalues.reshape(1, -1) + active_sigma.square()
        omega = active_sigma.square() / scale_sq.square()
        reference_scale_sq = scale_sq[-1:, :]
        normalizer = (omega * reference_scale_sq / scale_sq).sum(dim=0, keepdim=True)
        if torch.any(normalizer <= 0):
            raise ValueError("the scheduler produced a zero cubic-weight normalizer")

        self.sigma = sigma
        self.one_minus_t = one_minus_t
        self.scale_sq = scale_sq
        self.weights = omega / normalizer
        self.step_to_row = {step: row for row, step in enumerate(self.active_steps)}
        self.z_max = float(z_max)
        self.alpha = 1.0 / (2.0 * self.z_max**2)
        self.two_alpha_w = 2.0 * self.alpha * self.weights
        self.selected = [int(value) for value in payload["selected"]]
        self.basis_path = str(Path(basis_path).resolve())
        self.source_metadata = payload.get("source_metadata")
        if self.source_metadata is not None:
            source_model = self.source_metadata.get("model")
            source_steps = self.source_metadata.get("num_steps")
            if expected_model is not None and source_model != expected_model:
                raise ValueError(
                    f"basis model {source_model!r} differs from generation model {expected_model!r}"
                )
            if expected_num_steps is not None and source_steps != expected_num_steps:
                raise ValueError(
                    f"basis sampling steps {source_steps} differ from generation steps {expected_num_steps}"
                )
        self.reference_sigma = float(active_sigma[-1, 0])
        self._applications = 0
        self._gain_sum = torch.zeros_like(self.eigenvalues)
        self._low_gain = torch.zeros_like(self.eigenvalues)
        self._max_abs_z = torch.zeros_like(self.eigenvalues)
        self._per_step_gain_sum = torch.zeros((len(self.active_steps), self.eigenvalues.numel()), device=device, dtype=torch.float64)
        self._per_step_count = torch.zeros(len(self.active_steps), device=device, dtype=torch.float64)

    @torch.no_grad()
    def __call__(self, latents: torch.Tensor, step_index: int) -> torch.Tensor:
        row = self.step_to_row.get(int(step_index))
        if row is None:
            return latents
        original_dtype = latents.dtype
        shape = latents.shape
        one_minus_t = self.one_minus_t[step_index]
        sigma_state = latents.to(torch.float64) / one_minus_t
        flat = sigma_state.reshape(shape[0], -1)
        if flat.shape[1] != self.U.shape[0]:
            raise ValueError(f"latent dimension {flat.shape[1]} does not match basis {self.U.shape[0]}")
        coords = (flat - self.mean.reshape(1, -1)) @ self.U
        z_sq = coords.square() / self.scale_sq[row].reshape(1, -1)
        gain = torch.rsqrt(1.0 + self.two_alpha_w[row].reshape(1, -1) * z_sq)
        flat = flat + ((gain - 1.0) * coords) @ self.U.T

        self._applications += int(gain.shape[0])
        self._gain_sum += gain.sum(dim=0)
        self._low_gain += (gain < 0.9).sum(dim=0)
        self._max_abs_z = torch.maximum(self._max_abs_z, z_sq.amax(dim=0).sqrt())
        self._per_step_gain_sum[row] += gain.sum(dim=0)
        self._per_step_count[row] += gain.shape[0]
        return (flat.reshape(shape) * one_minus_t).to(original_dtype)

    def config(self) -> dict[str, Any]:
        return {
            "kind": "per_step_uncond_pc_cubic_damping",
            "coordinate_system": "x_sigma = x_t / (1 - t), sigma = t / (1 - t) (rectified flow)",
            "z_max": self.z_max,
            "alpha": self.alpha,
            "W": 1.0,
            "selected": self.selected,
            "basis_path": self.basis_path,
            "basis_source_metadata": self.source_metadata,
            "reference_sigma": self.reference_sigma,
            "active_steps": self.active_steps,
            "flow_t": [float(1.0 - value) for value in self.one_minus_t.cpu()],
            "sigma_ve": [float(value) if math.isfinite(float(value)) else "inf" for value in self.sigma.cpu()],
            "eigenvalues": [float(value) for value in self.eigenvalues.cpu()],
            "weights": self.weights.cpu().tolist(),
            "formula": "c <- c / sqrt(1 + 2 alpha w_k(sigma) c^2 / (lambda_k + sigma^2))",
        }

    def stats(self) -> dict[str, Any]:
        if self._applications == 0:
            return {"applications": 0}
        per_step = self._per_step_gain_sum / self._per_step_count.clamp_min(1.0).reshape(-1, 1)
        return {
            "applications": self._applications,
            "mean_gain_per_pc": (self._gain_sum / self._applications).cpu().tolist(),
            "fraction_gain_below_0.9_per_pc": (self._low_gain / self._applications).cpu().tolist(),
            "max_abs_z_per_pc": self._max_abs_z.cpu().tolist(),
            "mean_gain_per_active_step_per_pc": per_step.cpu().tolist(),
        }


def seeded_latents(
    seeds: Sequence[int],
    shape: Sequence[int],
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Initial noise exactly as ``StableDiffusion3Pipeline.prepare_latents`` draws it.

    ``randn_tensor`` with a list of CPU generators samples each row separately in the
    requested dtype. ``FlowMatchEulerDiscreteScheduler.init_noise_sigma`` is 1.
    """
    from diffusers.utils.torch_utils import randn_tensor

    generators = [torch.Generator(device="cpu").manual_seed(int(seed)) for seed in seeds]
    full_shape = (len(seeds), *tuple(shape))
    return randn_tensor(full_shape, generator=generators, device=device, dtype=dtype)


@torch.no_grad()
def encode_prompt_pair(pipe, prompts: Sequence[str], device: torch.device):
    """Return ``(embeds, pooled)`` with the empty-prompt branch stacked first."""
    prompt_embeds, negative_embeds, pooled, negative_pooled = pipe.encode_prompt(
        prompt=list(prompts),
        prompt_2=None,
        prompt_3=None,
        device=device,
        num_images_per_prompt=1,
        do_classifier_free_guidance=True,
        negative_prompt=[""] * len(prompts),
        max_sequence_length=MAX_SEQUENCE_LENGTH,
    )
    embeds = torch.cat([negative_embeds, prompt_embeds], dim=0)
    pooled = torch.cat([negative_pooled, pooled], dim=0)
    return embeds, pooled


@torch.no_grad()
def sample_latents(
    pipe,
    prompts: Sequence[str],
    seeds: Sequence[int],
    guidance,
    damping: CubicPCDamping | None,
    device: torch.device,
    dtype: torch.dtype,
    *,
    num_steps: int,
    resolution: int,
) -> torch.Tensor:
    """Classifier-free-guided sampling with optional per-step cubic damping.

    Reproduces the ``StableDiffusion3Pipeline.__call__`` denoising loop (no skip-layer
    guidance) so ``guidance = CFGGuidance(w)`` and ``damping = None`` match the stock
    pipeline output, and the cubic operator is inserted at the start of every outer
    step as in ``sd21.common.sample_latents``.
    """
    if len(prompts) != len(seeds):
        raise ValueError("prompt and seed counts differ")
    embeds, pooled = encode_prompt_pair(pipe, prompts, device)
    latents = seeded_latents(seeds, latent_shape(pipe, resolution), device, dtype)
    pipe.scheduler.set_timesteps(num_steps, device=device)
    if damping is not None and len(pipe.scheduler.timesteps) != len(damping.one_minus_t):
        raise ValueError("damping schedule length differs from the scheduler step count")
    guidance.reset()

    for step_index, timestep in enumerate(pipe.scheduler.timesteps):
        if damping is not None:
            latents = damping(latents, step_index)
        model_input = torch.cat([latents, latents])
        timestep_batch = timestep.expand(model_input.shape[0])
        prediction = pipe.transformer(
            hidden_states=model_input,
            timestep=timestep_batch,
            encoder_hidden_states=embeds,
            pooled_projections=pooled,
            joint_attention_kwargs=None,
            return_dict=False,
        )[0]
        uncond, cond = prediction.chunk(2)
        guided = guidance(cond, uncond).to(dtype=latents.dtype)
        latents = pipe.scheduler.step(guided, timestep, latents, return_dict=False)[0]
    return latents


@torch.no_grad()
def encode_empty_prompt(pipe, device: torch.device):
    prompt_embeds, _, pooled, _ = pipe.encode_prompt(
        prompt="",
        prompt_2=None,
        prompt_3=None,
        device=device,
        num_images_per_prompt=1,
        do_classifier_free_guidance=False,
        max_sequence_length=MAX_SEQUENCE_LENGTH,
    )
    return prompt_embeds, pooled


@torch.no_grad()
def sample_unconditional_latents(
    pipe,
    seeds: Sequence[int],
    empty_embeds: torch.Tensor,
    empty_pooled: torch.Tensor,
    *,
    num_steps: int,
    resolution: int,
) -> torch.Tensor:
    """Empty-prompt latents through the stock pipeline (guidance_scale=1, no CFG).

    This is the exact call used for the first 4,096 shards in
    ``latent_eigenvectors_multimodel_20260917/generate.py`` so later shards extend the
    same seed prefix under the same convention.
    """
    n = len(seeds)
    generators = [torch.Generator(device="cpu").manual_seed(int(seed)) for seed in seeds]
    latents = pipe(
        prompt_embeds=empty_embeds.expand(n, -1, -1),
        pooled_prompt_embeds=empty_pooled.expand(n, -1),
        height=resolution,
        width=resolution,
        num_inference_steps=num_steps,
        guidance_scale=1.0,
        generator=generators,
        output_type="latent",
    ).images
    return latents


@torch.no_grad()
def decode_latents(pipe, latents: torch.Tensor) -> list[PIL.Image.Image]:
    scaled = latents.to(dtype=pipe.vae.dtype) / float(pipe.vae.config.scaling_factor)
    scaled = scaled + float(pipe.vae.config.shift_factor)
    decoded = pipe.vae.decode(scaled, return_dict=False)[0]
    return pipe.image_processor.postprocess(decoded, output_type="pil")


def save_images(
    images: Iterable[PIL.Image.Image],
    records: Sequence[PromptRecord],
    split_root: str | os.PathLike[str],
) -> None:
    images = list(images)
    if len(images) != len(records):
        raise ValueError("image and record counts differ")
    for image, record in zip(images, records):
        path = image_path(split_root, record)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        if path.suffix.lower() in {".jpg", ".jpeg"}:
            image.save(tmp, format="JPEG", quality=95, subsampling=0)
        else:
            image.save(tmp, format="PNG")
        tmp.replace(path)


def build_guidance_operator(spec: dict[str, Any], weight: float):
    return build_guidance(spec["guidance"], weight=weight)


def json_ready(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, torch.dtype):
        return str(value).removeprefix("torch.")
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {key: json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [json_ready(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value

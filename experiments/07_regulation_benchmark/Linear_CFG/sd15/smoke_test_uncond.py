#!/usr/bin/env python3
"""GPU smoke test for the unconditional SD-1.5 sampler.

1. Manual loop vs stock ``StableDiffusionPipeline`` (empty prompt, guidance_scale=1,
   DDIM 50, output_type="latent") from the same initial noise. The stock pipeline keeps
   the state in float16, ours in float32, so agreement is checked with a tolerance.
2. Batch independence: the same seeds in a batch of 8 and inside a batch of 64.
3. Throughput at the production forward batch.
"""

from __future__ import annotations

import argparse
import json
import time

import torch

from .common import (
    DEFAULT_NUM_STEPS,
    DEFAULT_RESOLUTION,
    MODEL_ID,
    enable_fast_math,
    encode_empty_prompt,
    latent_shape,
    load_pipeline,
    sample_unconditional_latents,
    seeded_noise,
)


def rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.float() - b.float()).norm() / b.float().norm())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--timing_batches", type=int, default=3)
    args = parser.parse_args()

    enable_fast_math()
    device = torch.device("cuda")
    pipe = load_pipeline(args.model, device, torch.float16)
    empty = encode_empty_prompt(pipe, device)
    kwargs = dict(num_steps=DEFAULT_NUM_STEPS, resolution=DEFAULT_RESOLUTION)
    report = {"gpu": torch.cuda.get_device_name(device), "safety_checker": pipe.safety_checker}

    seeds = list(range(8))
    ours = sample_unconditional_latents(pipe, seeds, empty, **kwargs)
    noise = seeded_noise(seeds, latent_shape(pipe, DEFAULT_RESOLUTION)).to(device, torch.float16)
    stock = pipe(
        prompt=[""] * len(seeds), guidance_scale=1.0, num_inference_steps=DEFAULT_NUM_STEPS,
        eta=0.0, latents=noise, output_type="latent",
    ).images
    report["manual_vs_stock_rel_l2"] = rel(ours, stock)

    big = sample_unconditional_latents(pipe, list(range(args.batch)), empty, **kwargs)
    report["batch8_vs_batch64_rel_l2"] = rel(ours, big[:8])
    report["latent_std"] = float(big.std())

    torch.cuda.synchronize()
    started = time.time()
    for index in range(args.timing_batches):
        sample_unconditional_latents(pipe, list(range(index * args.batch, (index + 1) * args.batch)), empty, **kwargs)
    torch.cuda.synchronize()
    report["samples_per_s"] = args.timing_batches * args.batch / (time.time() - started)
    report["peak_gb"] = torch.cuda.max_memory_allocated() / 2**30
    report["passed"] = report["manual_vs_stock_rel_l2"] < 0.02 and report["batch8_vs_batch64_rel_l2"] < 0.02
    print(json.dumps(report, indent=2, default=str))
    if not report["passed"]:
        raise SystemExit("smoke test failed")


if __name__ == "__main__":
    main()

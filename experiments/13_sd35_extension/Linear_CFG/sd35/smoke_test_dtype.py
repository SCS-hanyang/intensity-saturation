#!/usr/bin/env python3
"""Is the manual-loop vs stock-pipeline gap only bf16 rounding of the CFG combination?
Runs the manual loop with the pipeline's exact bf16 CFG arithmetic and compares."""

from __future__ import annotations

import sys

import torch

from .common import MODEL_ID, load_pipeline, read_jsonl, sample_latents


class Bf16CFG:
    def __init__(self, w): self.weight = w
    def reset(self): pass
    def config(self): return {}
    def stats(self): return {}
    def __call__(self, cond, uncond, advance=True): return uncond + self.weight * (cond - uncond)


def main():
    device, dtype, n = torch.device("cuda"), torch.bfloat16, 2
    pipe = load_pipeline(MODEL_ID, device, dtype)
    recs = read_jsonl(sys.argv[1])[:n]
    prompts, seeds = [r.prompt for r in recs], [r.seed for r in recs]
    gens = [torch.Generator(device="cpu").manual_seed(s) for s in seeds]
    ref = pipe(prompt=prompts, negative_prompt=[""] * n, height=1024, width=1024, num_inference_steps=40,
               guidance_scale=4.5, generator=gens, output_type="latent", max_sequence_length=256).images
    mine = sample_latents(pipe, prompts, seeds, Bf16CFG(4.5), None, device, dtype, num_steps=40, resolution=1024)
    err = float((mine.float() - ref.float()).norm() / ref.float().norm())
    print(f"bf16-exact manual loop vs pipeline rel err = {err:.3e}; max abs diff = {float((mine.float()-ref.float()).abs().max()):.3e}")


if __name__ == "__main__":
    main()

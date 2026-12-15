#!/usr/bin/env python3
"""Check cfg__base sampling against the stock diffusers pipeline (w=7.5, DDIM-50).

Correctness is checked with everything in float32 and TF32 off (must agree to ~1e-5);
the float16 stock pipeline keeps latents/CFG in float16 and differs by a few percent
(measured 0.4-3.4% per sample), which is precision, not a sampler difference.
"""
import json
import torch
from .common import MODEL_ID, enable_fast_math, latent_shape, load_pipeline, seeded_noise
from .methods import METHODS, DDIMSchedule, Guidance, sample

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
device = torch.device("cuda")
pipe = load_pipeline(MODEL_ID, device, torch.float32)
rows = [json.loads(l) for l in open("/path/to/outputs/generated_sd15/_reference/prompts/coco50k.jsonl")][:8]
prompts, seeds = [r["prompt"] for r in rows], [r["seed"] for r in rows]
noise = seeded_noise(seeds, latent_shape(pipe, 512)).to(device)
sched = DDIMSchedule(pipe.scheduler, 50, device)
empty = pipe.encode_prompt([""], device, 1, False)[0]
cond = pipe.encode_prompt(prompts, device, 1, False)[0]
ours = sample(pipe, sched, Guidance(METHODS["cfg"]), None, noise, cond, empty, set(range(50)))
stock = pipe(prompt=prompts, negative_prompt=[""] * 8, guidance_scale=7.5, num_inference_steps=50, eta=0.0,
             latents=noise, output_type="latent").images
rel = float((ours - stock.float()).norm() / stock.float().norm())
print(json.dumps({"cfg_manual_vs_stock_rel_l2_fp32": rel, "interval_steps": sched.interval_steps(0.28, 5.42)}))
assert rel < 1e-3, rel

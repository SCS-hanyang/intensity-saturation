#!/usr/bin/env python3
"""GPU smoke test: (1) reproduce stored unconditional latents, (2) manual CFG loop vs
stock pipeline, (3) cubic damping with a provisional basis. Writes images + report."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch

from edm2 import metrics_common as mc

from .common import (
    MODEL_ID,
    CubicPCDamping,
    build_guidance_operator,
    decode_latents,
    drop_text_encoders,
    encode_empty_prompt,
    load_pipeline,
    method_spec,
    read_jsonl,
    sample_latents,
    sample_unconditional_latents,
)

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/tmp/sd35_smoke")
SHARD = Path("/path/to/outputs/generated_sd35/_reference/uncond_latents/latents_00000000_00000008.pt")
PROV_BASIS = Path("/path/to/workspace/latent_eigenvectors_multimodel_20260917/results/sd3.5/basis_0-4.pt")
PROMPTS = Path("/path/to/outputs/generated_sd35/_reference/prompts/coco30k.jsonl")
N = 2


def rel(a, b):
    a = a.float(); b = b.float()
    return float((a - b).norm() / b.norm().clamp_min(1e-12))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    dtype = torch.bfloat16
    report = {"gpu": torch.cuda.get_device_name(device)}
    t0 = time.time()
    pipe = load_pipeline(MODEL_ID, device, dtype)
    report["load_seconds"] = round(time.time() - t0, 1)
    report["scheduler_config"] = dict(pipe.scheduler.config)
    print(report, flush=True)

    # (1) unconditional reproduction of the stored shard (seeds 0..N-1)
    empty_embeds, empty_pooled = encode_empty_prompt(pipe, device)
    t0 = time.time()
    unc = sample_unconditional_latents(pipe, list(range(N)), empty_embeds, empty_pooled, num_steps=40, resolution=1024)
    report["uncond_seconds_per_image"] = round((time.time() - t0) / N, 2)
    stored = torch.load(SHARD, map_location="cpu", weights_only=True)[:N]
    report["uncond_vs_stored_rel_err"] = rel(unc.cpu(), stored)
    report["uncond_vs_stored_per_sample"] = [rel(unc[i].cpu(), stored[i]) for i in range(N)]
    print("uncond", report["uncond_vs_stored_rel_err"], flush=True)

    # (2) manual CFG loop vs stock pipeline at w=4.5
    records = read_jsonl(PROMPTS)[:N]
    prompts = [r.prompt for r in records]
    seeds = [r.seed for r in records]
    gens = [torch.Generator(device="cpu").manual_seed(s) for s in seeds]
    t0 = time.time()
    ref = pipe(prompt=prompts, negative_prompt=[""] * N, height=1024, width=1024, num_inference_steps=40,
               guidance_scale=4.5, generator=gens, output_type="latent", max_sequence_length=256).images
    report["pipe_cfg_seconds_per_image"] = round((time.time() - t0) / N, 2)
    guidance = build_guidance_operator(method_spec(0), 4.5)
    t0 = time.time()
    mine = sample_latents(pipe, prompts, seeds, guidance, None, device, dtype, num_steps=40, resolution=1024)
    report["manual_cfg_seconds_per_image"] = round((time.time() - t0) / N, 2)
    report["manual_vs_pipe_rel_err"] = rel(mine, ref)
    print("cfg manual vs pipe", report["manual_vs_pipe_rel_err"], flush=True)

    # (3) cubic damping with a provisional basis (4096-sample eigenvectors)
    prov = torch.load(PROV_BASIS, map_location="cpu", weights_only=False)
    basis_path = OUT / "provisional_basis.pt"
    torch.save({"U": prov["U"].float(), "mean": prov["mean"].float().reshape(-1), "eigenvalues": prov["eigenvalues"].float(),
                "selected": [0, 1, 2, 3, 4], "source_metadata": {"model": MODEL_ID, "num_steps": 40}}, basis_path)
    images = {"cfg": decode_latents(pipe, mine)}
    stats_all = {}
    for idx in (1, 2, 3):
        spec = method_spec(idx)
        damping = CubicPCDamping(str(basis_path), spec["z_max"], pipe.scheduler, device,
                                 expected_model=MODEL_ID, expected_num_steps=40)
        lat = sample_latents(pipe, prompts, seeds, guidance, damping, device, dtype, num_steps=40, resolution=1024)
        stats = damping.stats()
        stats.pop("mean_gain_per_active_step_per_pc", None)
        stats_all[spec["name"]] = {**stats, "rel_change_vs_cfg": rel(lat, mine),
                                   "weights_first5_pc0": [round(w[0], 4) for w in damping.weights.cpu().tolist()[:5]],
                                   "weights_argmax_step_pc0": int(torch.argmax(damping.weights[:, 0])) + 1}
        images[spec["name"]] = decode_latents(pipe, lat)
        print(spec["name"], stats_all[spec["name"]], flush=True)
    report["damping"] = stats_all

    color = {}
    for name, ims in images.items():
        arr = torch.stack([torch.from_numpy(__import__("numpy").asarray(im)) for im in ims])
        sat, con = mc.saturation_contrast(arr)
        color[name] = {"saturation": sat.tolist(), "contrast": con.tolist()}
        for i, im in enumerate(ims):
            im.save(OUT / f"{name}_{i}.png")
    report["color"] = color
    report["peak_mem_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 1)
    (OUT / "report.json").write_text(json.dumps(report, indent=2, default=str))
    print(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()

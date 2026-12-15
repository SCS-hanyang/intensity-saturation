#!/usr/bin/env python3
"""Generate one SD-3.5-medium method on a range of the COCO-30k prompt manifest.

The manifest, prompt text and seeds are those of the SD-2.1 experiment
(``generated_sd21/_reference/prompts/coco30k.jsonl``), so every method and every
model shares prompt index, caption and initial-noise seed. Ranges let several Slurm
tasks fill one method directory in parallel; each range writes its own
``configs/config_<start>_<stop>.json`` and ``merge_configs`` folds them into
``config.json``.
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import time
from pathlib import Path

import torch

from .common import (
    DEFAULT_GUIDANCE_WEIGHT,
    DEFAULT_NUM_STEPS,
    DEFAULT_RESOLUTION,
    METHODS,
    MODEL_ID,
    CubicPCDamping,
    build_guidance_operator,
    decode_latents,
    image_path,
    json_ready,
    load_pipeline,
    method_spec,
    read_jsonl,
    sample_latents,
    save_images,
    torch_dtype,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate one method on a prompt-index range of the COCO-30k split.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("method", type=int, help="0 CFG, 1 CFG z1.5, 2 CFG z2, 3 CFG z2.5")
    parser.add_argument("--split", choices=("coco",), default="coco")
    parser.add_argument("--prompts", required=True)
    parser.add_argument("--outroot", required=True)
    parser.add_argument("--basis", default=None)
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument("--num_steps", type=int, default=DEFAULT_NUM_STEPS)
    parser.add_argument("--resolution", type=int, default=DEFAULT_RESOLUTION)
    parser.add_argument("--guidance_weight", type=float, default=DEFAULT_GUIDANCE_WEIGHT)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--decode_batch", type=int, default=4)
    parser.add_argument("--dtype", choices=("float16", "bfloat16", "float32"), default="bfloat16")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--stop", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    spec = method_spec(args.method)
    if min(args.num_steps, args.batch, args.decode_batch) <= 0:
        raise ValueError("--num_steps, --batch and --decode_batch must be positive")
    if spec["z_max"] is not None and args.basis is None:
        raise ValueError("cubic methods require --basis")

    records = read_jsonl(args.prompts)
    stop = len(records) if args.stop is None else min(args.stop, len(records))
    if not 0 <= args.start < stop:
        raise ValueError(f"require 0 <= start < stop <= {len(records)}")
    records = records[args.start : stop]
    split_root = Path(args.outroot) / spec["name"] / args.split
    config_dir = split_root / "configs"
    config_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    dtype = torch_dtype(args.dtype)
    pipe = load_pipeline(args.model, device, dtype)
    pipe.scheduler.set_timesteps(args.num_steps, device=device)
    guidance = build_guidance_operator(spec, args.guidance_weight)
    damping = None
    if spec["z_max"] is not None:
        damping = CubicPCDamping(
            args.basis,
            spec["z_max"],
            pipe.scheduler,
            device,
            expected_model=args.model,
            expected_num_steps=args.num_steps,
        )

    config = {
        "status": "running",
        "experiment": f"SD-3.5-medium COCO-{args.resolution} w={args.guidance_weight:g} cubic z_max sweep",
        "paper_protocol": {"coco": "30,000 random captions from COCO 2017 val (SD-2.1 manifest reused)"},
        "method_index": args.method,
        "method_order": [entry["name"] for entry in METHODS],
        "method": spec,
        "split": args.split,
        "prompt_manifest": str(Path(args.prompts).resolve()),
        "range": [args.start, stop],
        "num_records": len(records),
        "model": args.model,
        "resolution": args.resolution,
        "num_steps": args.num_steps,
        "dtype": args.dtype,
        "scheduler": {
            "class": pipe.scheduler.__class__.__name__,
            "config": dict(pipe.scheduler.config),
            "flow_t": [float(value) for value in pipe.scheduler.sigmas[: len(pipe.scheduler.timesteps)]],
        },
        "guidance": guidance.config(),
        "treatment": damping.config() if damping is not None else {"kind": "none"},
        "paired_design": "prompt index, prompt text and initial-noise seed are shared across methods and with generated_sd21",
        "environment": {
            "host": socket.gethostname(),
            "torch": torch.__version__,
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
    }
    config_path = config_dir / f"config_{args.start:05d}_{stop:05d}.json"
    config_path.write_text(json.dumps(json_ready(config), indent=2), encoding="utf-8")

    started = time.time()
    generated = 0
    skipped = 0
    for offset in range(0, len(records), args.batch):
        chunk = records[offset : offset + args.batch]
        if args.resume:
            pending = [record for record in chunk if not image_path(split_root, record).is_file()]
            skipped += len(chunk) - len(pending)
            chunk = pending
        if not chunk:
            continue
        latents = sample_latents(
            pipe,
            [record.prompt for record in chunk],
            [record.seed for record in chunk],
            guidance,
            damping,
            device,
            dtype,
            num_steps=args.num_steps,
            resolution=args.resolution,
        )
        for decode_offset in range(0, len(chunk), args.decode_batch):
            decode_records = chunk[decode_offset : decode_offset + args.decode_batch]
            images = decode_latents(pipe, latents[decode_offset : decode_offset + args.decode_batch])
            save_images(images, decode_records, split_root)
        generated += len(chunk)
        processed = args.start + min(offset + args.batch, len(records))
        rate = generated / max(time.time() - started, 1e-9)
        print(
            f"{spec['name']} {args.split} [{args.start},{stop}): {processed}/{stop}, "
            f"generated={generated}, skipped={skipped}, {rate:.3f} images/s, "
            f"{torch.cuda.max_memory_allocated() / 2**30:.1f} GB peak",
            flush=True,
        )

    config["status"] = "complete"
    config["environment"]["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    config["environment"]["seconds"] = round(time.time() - started, 2)
    config["environment"]["generated_this_run"] = generated
    config["environment"]["skipped_existing"] = skipped
    config["guidance_stats"] = guidance.stats()
    if damping is not None:
        config["treatment_stats"] = damping.stats()
    config_path.write_text(json.dumps(json_ready(config), indent=2), encoding="utf-8")
    print(f"complete: {split_root} range [{args.start}, {stop})")


if __name__ == "__main__":
    main()

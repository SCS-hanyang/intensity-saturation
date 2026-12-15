#!/usr/bin/env python3
"""Generate one range of unconditional SD-1.5 latents as 8-row shards.

Shards use the ``latents_<start>_<stop>.pt`` layout read by ``sd15.prepare_uncond_stats``
(float32 NCHW, scheduler latent space, seed = sample index). The UNet runs with a larger
forward batch (``--batch``) and each batch is split into ``--shard_rows`` files so the
convergence prefixes (5,000 / 9,488 / 10,000 / 19,488 / 20,000) fall on shard boundaries.
Already written shards are skipped, so rerunning the same command resumes. When
``--skip_if_marker`` appears (initial convergence passed) the task stops between batches.
"""

from __future__ import annotations

import argparse
import json
import socket
import time
from pathlib import Path

import torch

from .common import (
    DEFAULT_NUM_STEPS,
    DEFAULT_RESOLUTION,
    MODEL_ID,
    enable_fast_math,
    encode_empty_prompt,
    load_pipeline,
    sample_unconditional_latents,
    torch_dtype,
)


def shard_path(shard_dir: Path, start: int, stop: int) -> Path:
    return shard_dir / f"latents_{start:08d}_{stop:08d}.pt"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--shard_dir", required=True)
    parser.add_argument("--start", type=int, required=True)
    parser.add_argument("--stop", type=int, required=True)
    parser.add_argument("--batch", type=int, default=64, help="UNet forward batch")
    parser.add_argument("--shard_rows", type=int, default=8)
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument("--num_steps", type=int, default=DEFAULT_NUM_STEPS)
    parser.add_argument("--resolution", type=int, default=DEFAULT_RESOLUTION)
    parser.add_argument("--dtype", choices=("float16", "bfloat16", "float32"), default="float16")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--skip_if_marker", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    marker = Path(args.skip_if_marker) if args.skip_if_marker else None
    if marker is not None and marker.is_file():
        print(f"marker {marker} exists; nothing to generate for [{args.start}, {args.stop})")
        return
    if args.start < 0 or args.stop <= args.start:
        raise ValueError("require 0 <= start < stop")
    if args.start % args.shard_rows or args.stop % args.shard_rows:
        raise ValueError("start and stop must be multiples of shard_rows")
    if args.batch % args.shard_rows:
        raise ValueError("batch must be a multiple of shard_rows")

    shard_dir = Path(args.shard_dir)
    shard_dir.mkdir(parents=True, exist_ok=True)
    pending = [
        start
        for start in range(args.start, args.stop, args.shard_rows)
        if not shard_path(shard_dir, start, start + args.shard_rows).is_file()
    ]
    print(f"[{args.start}, {args.stop}): {len(pending)} shards pending", flush=True)
    if not pending:
        return

    enable_fast_math()
    device = torch.device(args.device)
    loaded = time.time()
    pipe = load_pipeline(args.model, device, torch_dtype(args.dtype))
    empty_embeds = encode_empty_prompt(pipe, device)
    print(f"pipeline loaded in {time.time() - loaded:.1f}s on {torch.cuda.get_device_name(device)}", flush=True)

    config = {
        "model": args.model,
        "resolution": args.resolution,
        "num_steps": args.num_steps,
        "unet_dtype": args.dtype,
        "state_dtype": "float32",
        "forward_batch": args.batch,
        "shard_rows": args.shard_rows,
        "prompt": "",
        "cfg": "none (guidance_scale=1.0, one UNet call per step)",
        "safety_checker": None,
        "scheduler": {"class": pipe.scheduler.__class__.__name__, "config": dict(pipe.scheduler.config), "eta": 0.0},
        "seed_rule": "seed = sample index, one CPU generator per sample",
        "latent_space": "scheduler latent space (VAE latent x scaling_factor), float32 NCHW",
        "host": socket.gethostname(),
        "torch": torch.__version__,
    }
    (shard_dir / f"generation_config_{args.start:08d}_{args.stop:08d}.json").write_text(
        json.dumps(config, indent=2, default=str), encoding="utf-8"
    )

    per_batch = args.batch // args.shard_rows
    started = time.time()
    done = 0
    for group_index in range(0, len(pending), per_batch):
        if marker is not None and marker.is_file():
            print(f"marker {marker} appeared; stopping after {done} samples", flush=True)
            return
        group = pending[group_index : group_index + per_batch]
        seeds = [seed for start in group for seed in range(start, start + args.shard_rows)]
        latents = sample_unconditional_latents(
            pipe, seeds, empty_embeds, num_steps=args.num_steps, resolution=args.resolution
        ).cpu()
        if latents.ndim != 4 or not torch.isfinite(latents).all():
            raise RuntimeError(f"bad latents for shards starting {group[0]}: shape {tuple(latents.shape)}")
        for offset, start in enumerate(group):
            rows = latents[offset * args.shard_rows : (offset + 1) * args.shard_rows].clone()
            path = shard_path(shard_dir, start, start + args.shard_rows)
            tmp = path.with_suffix(".tmp")
            torch.save(rows, tmp)
            tmp.replace(path)
        done += len(seeds)
        elapsed = time.time() - started
        print(
            f"{done}/{len(pending) * args.shard_rows} samples ({done / elapsed:.2f} samples/s, "
            f"{torch.cuda.max_memory_allocated() / 2**30:.1f} GB peak)",
            flush=True,
        )
    print(f"complete: [{args.start}, {args.stop}) in {(time.time() - started) / 60:.1f} min")


if __name__ == "__main__":
    main()

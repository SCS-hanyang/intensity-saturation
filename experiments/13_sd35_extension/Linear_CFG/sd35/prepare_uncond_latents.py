#!/usr/bin/env python3
"""Generate one contiguous range of unconditional SD-3.5-medium latent shards.

Several Slurm array tasks run this script on disjoint ``[start, stop)`` ranges so all
Blackwell GPUs work at once. Shards follow the ``latents_<start>_<stop>.pt`` naming
of ``sd21.prepare_uncond_stats`` (float32 NCHW, ``batch`` rows each) and extend the
seed prefix of the 4,096 shards copied from
``latent_eigenvectors_multimodel_20260917`` (seed = sample index).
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
    MAX_SEQUENCE_LENGTH,
    MODEL_ID,
    drop_text_encoders,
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
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument("--num_steps", type=int, default=DEFAULT_NUM_STEPS)
    parser.add_argument("--resolution", type=int, default=DEFAULT_RESOLUTION)
    parser.add_argument("--dtype", choices=("float16", "bfloat16", "float32"), default="bfloat16")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--skip_if_marker", default=None, help="exit immediately when this file exists")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.skip_if_marker and Path(args.skip_if_marker).is_file():
        print(f"marker {args.skip_if_marker} exists; nothing to generate for [{args.start}, {args.stop})")
        return
    if args.start < 0 or args.stop <= args.start:
        raise ValueError("require 0 <= start < stop")
    if args.start % args.batch or args.stop % args.batch:
        raise ValueError("start and stop must be multiples of batch so shard boundaries line up")

    shard_dir = Path(args.shard_dir)
    shard_dir.mkdir(parents=True, exist_ok=True)
    pending = [
        (start, min(start + args.batch, args.stop))
        for start in range(args.start, args.stop, args.batch)
        if not shard_path(shard_dir, start, min(start + args.batch, args.stop)).is_file()
    ]
    print(f"[{args.start}, {args.stop}): {len(pending)} shards pending", flush=True)
    if not pending:
        return

    device = torch.device(args.device)
    dtype = torch_dtype(args.dtype)
    loaded = time.time()
    pipe = load_pipeline(args.model, device, dtype)
    empty_embeds, empty_pooled = encode_empty_prompt(pipe, device)
    drop_text_encoders(pipe)
    print(f"pipeline loaded in {time.time() - loaded:.1f}s", flush=True)

    config = {
        "model": args.model,
        "resolution": args.resolution,
        "num_steps": args.num_steps,
        "dtype": args.dtype,
        "batch": args.batch,
        "prompt": "",
        "cfg": "none (guidance_scale=1.0)",
        "text_conditioning": f"empty prompt through CLIP-L + CLIP-G + T5-XXL (max_sequence_length={MAX_SEQUENCE_LENGTH})",
        "scheduler": {"class": pipe.scheduler.__class__.__name__, "config": dict(pipe.scheduler.config)},
        "seed_rule": "seed = sample index, one CPU generator per sample",
        "latent_space": "denoiser (scaled) latent space, float32 NCHW",
        "host": socket.gethostname(),
        "torch": torch.__version__,
    }
    (shard_dir / f"generation_config_{args.start:08d}_{args.stop:08d}.json").write_text(
        json.dumps(config, indent=2, default=str), encoding="utf-8"
    )

    started = time.time()
    done = 0
    for start, stop in pending:
        seeds = list(range(start, stop))
        latents = sample_unconditional_latents(
            pipe, seeds, empty_embeds, empty_pooled, num_steps=args.num_steps, resolution=args.resolution
        )
        latents = latents.to(torch.float32).cpu()
        if latents.ndim != 4 or not torch.isfinite(latents).all():
            raise RuntimeError(f"bad latents for [{start}, {stop}): shape {tuple(latents.shape)}")
        path = shard_path(shard_dir, start, stop)
        tmp = path.with_suffix(".tmp")
        torch.save(latents, tmp)
        tmp.replace(path)
        done += stop - start
        rate = done / max(time.time() - started, 1e-9)
        print(
            f"unconditional latents {stop}/{args.stop} ({rate:.2f} samples/s, "
            f"{torch.cuda.max_memory_allocated() / 2**30:.1f} GB peak)",
            flush=True,
        )
    print(f"complete: [{args.start}, {args.stop}) in {(time.time() - started) / 60:.1f} min")


if __name__ == "__main__":
    main()

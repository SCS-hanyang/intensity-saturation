#!/usr/bin/env python3
"""Convergence-controlled top-5 statistics from null-class DiT samples."""
import argparse
import sys
from pathlib import Path

import torch

HERE = Path('/path/to/workspace/Linear_CFG/dit-xl2/compute_uncond_stats.py').parent
sys.path.insert(0, str(HERE.parent / "common_50k"))
from lowrank_stats import estimate_topk  # noqa: E402
from dit_runtime import load_pipeline, sample_latents  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="pretrained/DiT-XL-2-512")
    p.add_argument("--out", default="uncond_stats")
    p.add_argument("--num_steps", type=int, default=250)
    p.add_argument("--microbatch", type=int, default=4)
    p.add_argument("--stats_batch", type=int, default=32)
    p.add_argument("--min_samples", type=int, default=4096)
    p.add_argument("--max_samples", type=int, default=20000)
    p.add_argument("--check_every", type=int, default=2048)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    device = torch.device(args.device)
    pipe = load_pipeline(args.model, device)

    def batches(limit, batch_size):
        pending = []
        for start in range(0, limit, args.microbatch):
            seeds = list(range(start, min(start + args.microbatch, limit)))
            pending.append(sample_latents(pipe, seeds, None, num_steps=args.num_steps).float().cpu())
            if sum(len(x) for x in pending) >= batch_size:
                yield torch.cat(pending)[:batch_size]
                pending = []
        if pending and sum(len(x) for x in pending) >= 20:
            yield torch.cat(pending)

    print(estimate_topk(
        batches, args.out, batch_size=args.stats_batch,
        min_samples=args.min_samples, max_samples=args.max_samples,
        check_every=args.check_every,
    ))


if __name__ == "__main__":
    main()

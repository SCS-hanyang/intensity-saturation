#!/usr/bin/env python3
"""Generate unconditional EDM2 latents and estimate only the requested top-5."""

import argparse
import sys
from pathlib import Path

import torch

HERE = Path('/path/to/workspace/Linear_CFG/edm2-xxl/compute_uncond_stats.py').parent
sys.path.insert(0, str(HERE.parent / "edm2"))
sys.path.insert(0, str(HERE.parent / "common_50k"))
import analyze_black_bg_real_edm2 as edm  # noqa: E402
from lowrank_stats import estimate_topk  # noqa: E402


@torch.inference_mode()
def sample(net, seeds, schedule, device):
    shape = (net.img_channels, net.img_resolution, net.img_resolution)
    noise = torch.stack([
        torch.randn(shape, generator=torch.Generator().manual_seed(seed)) for seed in seeds
    ]).to(device, torch.float64)
    x = noise * schedule[0]
    for index, (cur, nxt) in enumerate(zip(schedule[:-1], schedule[1:])):
        denoised = net(x.float(), cur, None).double()
        predicted = x + (nxt - cur) * (x - denoised) / cur
        if index < len(schedule) - 2:
            denoised_next = net(predicted.float(), nxt, None).double()
            x = x + (nxt - cur) * 0.5 * (
                (x - denoised) / cur + (predicted - denoised_next) / nxt
            )
        else:
            x = predicted
    return x.float().cpu()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--network", default="pretrained/edm2-img512-xs-uncond-2147483-0.015.pkl")
    parser.add_argument("--out", default="uncond_stats")
    parser.add_argument("--num_steps", type=int, default=32)
    parser.add_argument("--microbatch", type=int, default=4)
    parser.add_argument("--stats_batch", type=int, default=32)
    parser.add_argument("--min_samples", type=int, default=4096)
    parser.add_argument("--max_samples", type=int, default=20000)
    parser.add_argument("--check_every", type=int, default=2048)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    device = torch.device(args.device)
    net = edm.load_edm2_model(args.network, device, "EDM2-XXL guidance/unconditional")
    schedule = edm.build_sigma_schedule(args.num_steps, 0.002, 80.0, 7.0, device=device)

    def batches(limit, batch_size):
        pending = []
        for start in range(0, limit, args.microbatch):
            seeds = list(range(start, min(start + args.microbatch, limit)))
            pending.append(sample(net, seeds, schedule, device))
            if sum(len(x) for x in pending) >= batch_size:
                joined = torch.cat(pending)[:batch_size]
                pending = []
                yield joined
        if pending and sum(len(x) for x in pending) >= 20:
            yield torch.cat(pending)

    result = estimate_topk(
        batches, args.out, batch_size=args.stats_batch,
        min_samples=args.min_samples, max_samples=args.max_samples,
        check_every=args.check_every,
    )
    print(result)


if __name__ == "__main__":
    main()

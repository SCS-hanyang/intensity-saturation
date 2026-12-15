"""Optional regeneration of unconditional PCA statistics; supplied bases reproduce the paper."""

import argparse
from pathlib import Path
import torch
from .config import assets, MODELS
from .edm_core import load_edm2_model, build_sigma_schedule
from .io import atomic_json


@torch.inference_mode()
def sample_unconditional(net, noise, schedule):
    x = noise.to(torch.float64) * schedule[0]
    for i, (cur, nxt) in enumerate(zip(schedule[:-1], schedule[1:])):
        den = net(x.float(), cur, None).double()
        pred = x + (nxt - cur) * (x - den) / cur
        if i < len(schedule) - 2:
            dp = net(pred.float(), nxt, None).double()
            x = x + (nxt - cur) * 0.5 * ((x - den) / cur + (pred - dp) / nxt)
        else:
            x = pred
    return x.float().cpu()


@torch.inference_mode()
def sample_dense_original(net, batch, generator, schedule, device):
    """EDM2-S statistics recipe: device RNG, FP32 state, no churn, FP32 network."""
    x = torch.randn((batch, 4, 64, 64), device=device, generator=generator)
    x = x * schedule[0].float()
    for i, (cur, nxt) in enumerate(zip(schedule[:-1], schedule[1:])):
        den = net(x, cur, None).float()
        d = (x - den) / cur.float()
        pred = x + (nxt - cur).float() * d
        if i < len(schedule) - 2:
            den_next = net(pred, nxt, None).float()
            dp = (pred - den_next) / nxt.float()
            x = x + (nxt - cur).float() * (0.5 * d + 0.5 * dp)
        else:
            x = pred
    return x


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, choices=MODELS)
    p.add_argument("--assets", default="configs/assets.json")
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument(
        "--batch",
        type=int,
        default=4,
        help="Inference microbatch; preserve the original setting for numerical comparisons.",
    )
    p.add_argument(
        "--dense-batch",
        type=int,
        default=512,
        help="EDM2-S dense-statistics inference batch.",
    )
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    out = Path(a.out)
    if (out / "basis_0-4.pt").exists():
        raise FileExistsError(
            "Use a new output directory; do not overwrite the supplied paper bases."
        )
    cfg = assets(a.assets)
    spec = cfg["models"][a.model]
    device = torch.device(a.device)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    if a.model != "dit-xl2":
        net = load_edm2_model(spec["uncond"], device)
        schedule = build_sigma_schedule(32, 0.002, 80.0, 7.0, device=device)
    else:
        from .dit_core import load_pipeline, sample_latents

        pipe = load_pipeline(spec["model"], device)
    if a.model == "edm2-s":
        # This original dense covariance procedure needs >2 GiB just for moments,
        # plus the model and SVD workspace. Supplied bases avoid this expensive step.
        if hasattr(net, "use_fp16"):
            net.use_fp16 = False
        gen = torch.Generator(device=device).manual_seed(a.seed * 100003)
        sx = torch.zeros(16384, dtype=torch.float64, device=device)
        sxx = torch.zeros(16384, 16384, dtype=torch.float64, device=device)
        n = 50000
        for start in range(0, n, a.dense_batch):
            x = (
                sample_dense_original(
                    net, min(a.dense_batch, n - start), gen, schedule, device
                )
                .reshape(-1, 16384)
                .double()
            )
            sx += x.sum(0)
            sxx += x.T @ x
            print("dense statistics", min(start + a.dense_batch, n), flush=True)
        mean = sx / n
        cov = sxx / n - torch.outer(mean, mean)
        cov = 0.5 * (cov + cov.T)
        u, values, _ = torch.linalg.svd(cov.cpu())
        out.mkdir(parents=True, exist_ok=True)
        torch.save(
            dict(
                U=u[:, :5].float().contiguous(),
                mean=mean.float().cpu(),
                eigenvalues=values[:5].float(),
                selected=list(range(5)),
                shrink_pcs="0-4",
                flat_dim=16384,
                img_channels=4,
                img_resolution=64,
            ),
            out / "basis_0-4.pt",
        )
        atomic_json(
            out / "statistics.json",
            dict(
                n=50000,
                algorithm="dense population covariance, float64 SVD",
                seed=a.seed,
                batch=a.dense_batch,
            ),
        )
    else:
        from .lowrank_stats import estimate_topk

        def batches(limit, batch_size):
            # Original sketch used exactly 32 rows per IPCA update. Accumulate
            # inference microbatches without losing leftover rows.
            pending = []
            count = 0
            for start in range(0, limit, a.batch):
                seeds = list(range(start, min(start + a.batch, limit)))
                if a.model == "dit-xl2":
                    x = sample_latents(pipe, seeds, None, num_steps=250).float().cpu()
                else:
                    noise = torch.stack(
                        [
                            torch.randn(
                                (4, 64, 64), generator=torch.Generator().manual_seed(i)
                            )
                            for i in seeds
                        ]
                    ).to(device)
                    x = sample_unconditional(net, noise, schedule)
                pending.append(x)
                count += len(x)
                while count >= batch_size:
                    joined = torch.cat(pending)
                    yield joined[:batch_size]
                    pending = [joined[batch_size:]]
                    count -= batch_size
            if count >= 20:
                yield torch.cat(pending)

        estimate_topk(
            batches,
            out,
            batch_size=32,
            min_samples=4096,
            max_samples=20000,
            check_every=2048,
        )


if __name__ == "__main__":
    main()

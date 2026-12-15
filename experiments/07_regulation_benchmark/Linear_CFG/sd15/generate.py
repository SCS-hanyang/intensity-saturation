#!/usr/bin/env python3
"""Generate one shard of one SD-1.5 benchmark run (COCO-50k, 512x512 PNG).

Run names: ``{cfg,apg,cfgpp,interval,fdg,rescale,epcfg}__{base,ours}`` (see methods.py).
Prompt i of ``coco50k.jsonl`` uses initial noise seed i (CPU generator, float32), shared
by all runs. Batches are fixed blocks of ``--batch`` consecutive indices and are assigned
cyclically to shards, so batch composition does not depend on the number of GPUs.
Rerunning the same command resumes: a batch with any missing PNG is regenerated whole
and only the missing files are written (atomic rename).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import socket
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from .common import MODEL_ID, enable_fast_math, latent_shape, load_pipeline, seeded_noise
from .methods import METHODS, RUNS, Z_MAX, CubicDamping, DDIMSchedule, Guidance, sample

NUM_STEPS = 50
RESOLUTION = 512


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--run", required=True, choices=RUNS)
    parser.add_argument("--outroot", default="/path/to/outputs/generated_sd15")
    parser.add_argument("--prompts", default="/path/to/outputs/generated_sd15/_reference/prompts/coco50k.jsonl")
    parser.add_argument("--basis", default="/path/to/outputs/generated_sd15/_reference/uncond_stats/basis_0-4.pt")
    parser.add_argument("--expect_basis_samples", type=int, default=40000)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--decode_batch", type=int, default=4)
    parser.add_argument("--limit", type=int, default=None, help="only the first N prompts (smoke tests)")
    parser.add_argument("--subdir", default="", help="e.g. smoke/ to keep tests apart from paper runs")
    return parser.parse_args()


def sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def save_png(image, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    image.save(tmp, format="PNG")
    os.replace(tmp, path)


def main() -> None:
    torch.set_grad_enabled(False)  # inference only (VAE decode ran with autograd before)
    args = parse_args()
    name, variant = args.run.split("__")
    spec = METHODS[name]
    with open(args.prompts, encoding="utf-8") as handle:
        records = [json.loads(line) for line in handle if line.strip()]
    if [r["index"] for r in records] != list(range(len(records))):
        raise ValueError("prompt manifest indices must be 0..N-1")
    if args.limit is not None:
        records = records[: args.limit]
    run_dir = Path(args.outroot) / args.subdir / args.run
    batches = [records[i : i + args.batch] for i in range(0, len(records), args.batch)]
    mine = [b for k, b in enumerate(batches) if k % args.shards == args.shard]
    todo = [b for b in mine if any(not (run_dir / r["relative_path"]).is_file() for r in b)]
    print(f"{args.run} shard {args.shard}/{args.shards}: {len(todo)}/{len(mine)} batches to generate", flush=True)
    if not todo:
        return

    enable_fast_math()
    device = torch.device("cuda")
    pipe = load_pipeline(MODEL_ID, device, torch.float16)
    schedule = DDIMSchedule(pipe.scheduler, NUM_STEPS, device)
    all_steps = list(range(len(schedule)))
    if spec["kind"] == "interval":
        active = schedule.interval_steps(spec["sigma_lo"], spec["sigma_hi"])
        damp_steps = active
    else:
        active = all_steps
        damp_steps = all_steps[1:]
    damping = None
    if variant == "ours":
        damping = CubicDamping(args.basis, Z_MAX, schedule, damp_steps, device)
        got = damping.source_metadata.get("sample_count")
        if args.expect_basis_samples and got != args.expect_basis_samples:
            raise ValueError(f"basis built from {got} samples, expected {args.expect_basis_samples}")
        if damping.source_metadata.get("num_steps") != NUM_STEPS:
            raise ValueError("basis sampling steps differ from generation steps")
    guidance = Guidance(spec)
    empty = pipe.encode_prompt([""], device, 1, False)[0]
    shape = latent_shape(pipe, RESOLUTION)

    config = {
        "run": args.run, "method": spec, "variant": variant, "model": MODEL_ID, "resolution": RESOLUTION,
        "sampler": {"kind": "DDIM", "eta": 0.0, "steps": NUM_STEPS, "spacing": "leading", "steps_offset": 1,
                    "timesteps": schedule.timesteps.tolist(), "sigma": schedule.sigma.cpu().tolist()},
        "guidance_space": "x0 latent (eps converted per step); CFG++ renoises with eps_uncond",
        "guidance_active_steps": active,
        "negative_prompt": "", "safety_checker": None, "unet_dtype": "float16", "state_dtype": "float32",
        "guidance_dtype": "float64", "seed_rule": "seed = prompt index, CPU generator, float32 N(0,1)",
        "batch": args.batch, "shards": args.shards, "batch_assignment": "batch k -> shard k % shards",
        "png_quantization": "diffusers postprocess: (x/2+0.5).clamp(0,1)*255 rounded",
        "prompts": args.prompts, "prompts_sha256": sha256(args.prompts), "n_prompts": len(records),
        "damping": None if damping is None else {**damping.config(), "basis": args.basis, "basis_sha256": sha256(args.basis)},
        "code_sha256": {f: sha256(str(Path(__file__).with_name(f))) for f in ("generate.py", "methods.py", "common.py")},
        "host": socket.gethostname(), "gpu": torch.cuda.get_device_name(device), "torch": torch.__version__,
    }
    run_dir.mkdir(parents=True, exist_ok=True)
    config_path = run_dir / f"config_shard{args.shard}of{args.shards}.json"
    if config_path.is_file():
        old = json.loads(config_path.read_text())
        for key in ("method", "variant", "sampler", "prompts_sha256", "batch", "shards", "code_sha256"):
            if old.get(key) != config.get(key):
                raise ValueError(f"resume with different {key}; use a new output directory")
        if (old.get("damping") or {}).get("basis_sha256") != (config.get("damping") or {}).get("basis_sha256"):
            raise ValueError("resume with a different basis; use a new output directory")
    config_path.write_text(json.dumps(config, indent=2, default=str))

    pool = ThreadPoolExecutor(max_workers=8)
    pending = []
    started, done = time.time(), 0
    active_set = set(active)
    for batch in todo:
        prompts = [r["prompt"] for r in batch]
        cond = pipe.encode_prompt(prompts, device, 1, False)[0]
        noise = seeded_noise([r["seed"] for r in batch], shape).to(device)
        latents = sample(pipe, schedule, guidance, damping, noise, cond, empty, active_set)
        if not torch.isfinite(latents).all():
            raise RuntimeError(f"non-finite latents in batch starting at {batch[0]['index']}")
        images = []
        for i in range(0, len(batch), args.decode_batch):
            chunk = latents[i : i + args.decode_batch].to(pipe.vae.dtype) / pipe.vae.config.scaling_factor
            decoded = pipe.vae.decode(chunk, return_dict=False)[0]
            images += pipe.image_processor.postprocess(decoded, output_type="pil")
        pending = [f for f in pending if not f.done()]
        for image, r in zip(images, batch):
            path = run_dir / r["relative_path"]
            if not path.is_file():
                pending.append(pool.submit(save_png, image, path))
        done += len(batch)
        rate = done / (time.time() - started)
        left = (sum(len(b) for b in todo) - done) / max(rate, 1e-9)
        print(f"{done}/{sum(len(b) for b in todo)} images ({rate:.2f} img/s, eta {left / 3600:.1f} h)", flush=True)
    pool.shutdown(wait=True)
    for future in pending:
        future.result()
    stats = {"guidance": guidance.stats(), "damping": None if damping is None else damping.stats(),
             "minutes": (time.time() - started) / 60, "images": done}
    (run_dir / f"stats_shard{args.shard}of{args.shards}.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats), flush=True)


if __name__ == "__main__":
    main()

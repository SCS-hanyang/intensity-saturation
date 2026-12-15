#!/usr/bin/env python3
"""Generate 1000 classes x 50 images for one of six DiT-XL/2 methods."""

import argparse
import csv
import json
import os
import time
from pathlib import Path

import numpy as np
import PIL.Image
import torch

from dit_runtime import CubicDamping, decode, effective_sigmas, load_pipeline, sample_latents

METHODS = (
    {"name": "cfg_only", "guidance": "cfg", "z_max": None},
    {"name": "apg_only", "guidance": "apg", "z_max": None},
    {"name": "cfg_cubic_z2", "guidance": "cfg", "z_max": 2.0},
    {"name": "cfg_cubic_z3", "guidance": "cfg", "z_max": 3.0},
    {"name": "apg_cubic_z2", "guidance": "apg", "z_max": 2.0},
    {"name": "apg_cubic_z3", "guidance": "apg", "z_max": 3.0},
)


def path_for(run: Path, index: int, per_class: int) -> Path:
    return run / "images" / f"class{index // per_class:04d}" / f"img{index:08d}.png"


def write_manifest(path: Path, total: int, per_class: int):
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle); writer.writerow(("index", "noise_seed", "class_idx", "image"))
        for index in range(total):
            writer.writerow((index, index, index // per_class,
                              str(Path("images") / f"class{index // per_class:04d}" / f"img{index:08d}.png")))


def model_bytes(root: Path) -> int:
    return sum(path.stat().st_size for path in root.rglob("*") if path.is_file())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("method", type=int)
    p.add_argument("--model", default="pretrained/DiT-XL-2-512")
    p.add_argument("--basis", default="uncond_stats/basis_0-4.pt")
    p.add_argument("--outroot", default="/path/to/outputs/generated_50k_dit-xl2")
    p.add_argument("--num_classes", type=int, default=1000)
    p.add_argument("--per_class", type=int, default=50)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--decode_batch", type=int, default=4)
    p.add_argument("--num_steps", type=int, default=250)
    p.add_argument("--cfg_weight", type=float, default=4.0)
    p.add_argument("--apg_weight", type=float, default=4.0)
    p.add_argument("--apg_eta", type=float, default=0.0)
    p.add_argument("--apg_radius", type=float, default=2.5)
    p.add_argument("--apg_beta", type=float, default=-0.75)
    p.add_argument("--device", default="cuda")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--limit", type=int)
    p.add_argument("--benchmark", type=int, default=0)
    args = p.parse_args()
    if not 0 <= args.method < len(METHODS):
        p.error("method must be 0..5")
    if (args.num_classes, args.per_class) != (1000, 50):
        p.error("the requested protocol is exactly 1000 classes x 50 images")
    spec = METHODS[args.method]
    total = args.num_classes * args.per_class
    device = torch.device(args.device)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    pipe = load_pipeline(args.model, device)
    cubic = None
    if spec["z_max"] is not None:
        sigmas = effective_sigmas(pipe, args.num_steps, device)
        cubic = CubicDamping(args.basis, spec["z_max"], sigmas, device)

    kwargs = dict(
        num_steps=args.num_steps, guidance_kind=spec["guidance"],
        guidance_weight=args.cfg_weight if spec["guidance"] == "cfg" else args.apg_weight,
        apg_eta=args.apg_eta, apg_radius=args.apg_radius, apg_beta=args.apg_beta,
        cubic=cubic,
    )
    if args.benchmark:
        n = min(args.benchmark, args.batch)
        started = time.time()
        latents = sample_latents(pipe, list(range(n)), [0] * n, **kwargs)
        decode(pipe, latents, args.decode_batch)
        elapsed = time.time() - started
        print(f"{n} images: {elapsed:.2f}s; projected 50k: {elapsed / n * 50000 / 3600:.1f} GPU-hours")
        return

    run = Path(args.outroot) / spec["name"]
    old_config = run / "config.json"
    if args.resume and old_config.is_file():
        old = json.loads(old_config.read_text())
        if old.get("method_name") != spec["name"] or old.get("seeds", {}).get("index_range") != [0, total]:
            raise RuntimeError("refusing to resume an incompatible run")
    run.mkdir(parents=True, exist_ok=True)
    for class_idx in range(args.num_classes):
        (run / "images" / f"class{class_idx:04d}").mkdir(parents=True, exist_ok=True)
    write_manifest(run / "manifest.csv", total, args.per_class)
    model_root = Path(args.model).resolve()
    config = {
        "experiment": "50k metric comparison, DiT-XL/2 ImageNet-512",
        "method_index": args.method, "method_name": spec["name"], "run_name": spec["name"],
        "status": "running",
        "model": {"path": str(model_root), "bytes": model_bytes(model_root),
                  "source": "facebook/DiT-XL-2-512 diffusers conversion"},
        "sampler": {"kind": "DDIM", "steps": args.num_steps, "eta": 0.0,
                    "paired_noise": "noise_seed equals global image index"},
        "guidance": {"kind": spec["guidance"], "weight": kwargs["guidance_weight"],
                     "eta": args.apg_eta if spec["guidance"] == "apg" else None,
                     "radius": args.apg_radius if spec["guidance"] == "apg" else None,
                     "beta": args.apg_beta if spec["guidance"] == "apg" else None},
        "treatment": cubic.config() if cubic else {"kind": "none"},
        "seeds": {"num_classes": args.num_classes, "per_class": args.per_class,
                  "index_range": [0, total], "class_idx": "index // per_class",
                  "noise_seed": "index"},
        "output": {"layout": "one_directory_per_class", "format": "PNG", "resolution": 512},
    }
    old_config.write_text(json.dumps(config, indent=2) + "\n")

    stop = min(total, args.limit) if args.limit else total
    done = 0
    started = time.time()
    for start in range(0, stop, args.batch):
        indices = [i for i in range(start, min(start + args.batch, stop))
                   if not (args.resume and path_for(run, i, args.per_class).is_file())]
        if not indices:
            continue
        labels = [i // args.per_class for i in indices]
        latents = sample_latents(pipe, indices, labels, **kwargs)
        images = (decode(pipe, latents, args.decode_batch) * 255).round().byte()
        for index, image in zip(indices, images):
            array = image.permute(1, 2, 0).numpy()
            PIL.Image.fromarray(np.ascontiguousarray(array), "RGB").save(path_for(run, index, args.per_class))
        done += len(indices)
        if done % 100 == 0 or start + args.batch >= stop:
            print(f"{spec['name']}: wrote {done}, position {min(start + args.batch, stop)}/{stop}", flush=True)

    if stop == total and all(path_for(run, i, args.per_class).is_file() for i in range(total)):
        config["status"] = "complete"
        config["completed_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        config["seconds_this_invocation"] = round(time.time() - started, 1)
        old_config.write_text(json.dumps(config, indent=2) + "\n")


if __name__ == "__main__":
    main()

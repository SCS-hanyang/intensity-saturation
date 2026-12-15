#!/usr/bin/env python3
"""Generate one 5k cell of the cubic PC-damping stage-1 tuning grid.

This is intentionally separate from generate_50k_variants.py. The production
50k generator keeps its strict 1000 x 50 safety invariant, while this script
implements the explicit 100-class tuning protocol in tuning_stage1_common.py.
"""

import argparse
import csv
import json
import os
import socket
import sys
import time

import numpy as np
import PIL.Image
import torch

import analyze_black_bg_real_edm2 as base
import generate_50k_variants as gen
import tuning_stage1_common as protocol


def parse_args():
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--pcs", required=True, choices=protocol.PCS_SPECS)
    parser.add_argument(
        "--z_max", required=True, type=float, choices=protocol.Z_MAX_VALUES
    )
    parser.add_argument("--guidance", choices=("cfg", "apg"), default="cfg")
    parser.add_argument(
        "--outroot", default="/path/to/outputs/generated_cubic_tuning_stage1"
    )
    parser.add_argument("--basis", default=None)
    parser.add_argument(
        "--cond_pkl", default="pretrained/edm2-img512-s-2147483-0.070.pkl"
    )
    parser.add_argument(
        "--uncond_pkl", default="pretrained/edm2-img512-s-uncond-2147483-0.070.pkl"
    )
    parser.add_argument("--num_steps", type=int, default=32)
    parser.add_argument("--sigma_min", type=float, default=0.002)
    parser.add_argument("--sigma_max", type=float, default=80.0)
    parser.add_argument("--rho", type=float, default=7.0)
    parser.add_argument("--cfg_weight", type=float, default=4.0)
    parser.add_argument("--apg_weight", type=float, default=4.0)
    parser.add_argument("--apg_eta", type=float, default=0.0)
    parser.add_argument("--apg_radius", type=float, default=2.5)
    parser.add_argument("--apg_beta", type=float, default=-0.75)
    parser.add_argument(
        "--apg_momentum_per", choices=("eval", "step"), default="eval"
    )
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--decode_batch", type=int, default=16)
    parser.add_argument("--vae_name", default=None)
    parser.add_argument("--edm2_repo", default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--force_fp32", action="store_true")
    parser.add_argument("--no_tf32", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--benchmark", type=int, default=0)
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="validate and print protocol without loading models or writing files",
    )
    args = parser.parse_args()
    if args.batch <= 0 or args.decode_batch <= 0 or args.num_steps < 2:
        parser.error("batch sizes must be positive and num_steps must be at least 2")
    if args.limit is not None and not 0 < args.limit <= protocol.TOTAL_IMAGES:
        parser.error(f"--limit must be in [1, {protocol.TOTAL_IMAGES}]")
    if args.benchmark < 0:
        parser.error("--benchmark must be nonnegative")
    if args.basis is None:
        args.basis = f"edm2-img512-s-uncond/basis_{args.pcs}.pt"
    return args


def expected_selected(pcs):
    end = int(pcs.split("-")[1])
    return list(range(end + 1))


def signature(args):
    return {
        "experiment": "cubic_pc_tuning_stage1",
        "guidance": args.guidance,
        "pcs": args.pcs,
        "z_max": float(args.z_max),
        "class_indices": list(protocol.CLASS_INDICES),
        "num_classes": protocol.NUM_CLASSES,
        "per_class": protocol.PER_CLASS,
        "n_images": protocol.TOTAL_IMAGES,
        "noise_seed_mapping": "noise_seed = local image index 0..4999",
        "sigma_window": None,
        "num_steps": args.num_steps,
        "sigma_min": args.sigma_min,
        "sigma_max": args.sigma_max,
        "rho": args.rho,
    }


def validate_existing(run_dir, args):
    if not gen.output_contains_png(run_dir):
        return
    if not args.resume:
        raise RuntimeError(
            f"{run_dir} already contains PNGs; pass --resume or use a new outroot"
        )
    config_path = os.path.join(run_dir, "config.json")
    if not os.path.isfile(config_path):
        raise RuntimeError(f"cannot safely resume without {config_path}")
    with open(config_path) as handle:
        old = json.load(handle)
    if old.get("protocol_signature") != signature(args):
        raise RuntimeError(
            "resume refused: existing protocol_signature differs from this request"
        )


def write_manifest(path):
    with open(path, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["index", "noise_seed", "class_idx", "image"])
        for index in range(protocol.TOTAL_IMAGES):
            writer.writerow(
                [
                    index,
                    index,
                    protocol.class_for_index(index),
                    protocol.relative_image_path(index),
                ]
            )


def protocol_preview(args):
    rows = []
    for task_id in range(protocol.NUM_COMBINATIONS):
        pcs, z_max = protocol.combo_from_task(task_id)
        rows.append(
            {
                "task_id": task_id,
                "pcs": pcs,
                "z_max": z_max,
                "run_name": protocol.run_name(args.guidance, pcs, z_max),
            }
        )
    return {
        "selected_run": protocol.run_name(args.guidance, args.pcs, args.z_max),
        "basis": os.path.abspath(args.basis),
        "class_indices": list(protocol.CLASS_INDICES),
        "first_classes": list(protocol.CLASS_INDICES[:10]),
        "last_classes": list(protocol.CLASS_INDICES[-10:]),
        "num_classes": protocol.NUM_CLASSES,
        "per_class": protocol.PER_CLASS,
        "n_images": protocol.TOTAL_IMAGES,
        "grid": rows,
    }


def main():
    args = parse_args()
    preview = protocol_preview(args)
    if args.dry_run:
        print(json.dumps(preview, indent=2))
        return

    run_name = protocol.run_name(args.guidance, args.pcs, args.z_max)
    run_dir = os.path.join(args.outroot, run_name)
    validate_existing(run_dir, args)

    if not os.path.isfile(args.basis):
        raise FileNotFoundError(
            f"missing {args.basis}; run run_prepare_tuning_stage1.sh first"
        )
    basis_payload = torch.load(args.basis, map_location="cpu")
    selected = list(basis_payload.get("selected", []))
    if selected != expected_selected(args.pcs):
        raise RuntimeError(
            f"basis selected columns {selected} do not match pcs={args.pcs}"
        )

    planned = list(
        range(
            protocol.TOTAL_IMAGES
            if args.limit is None
            else min(args.limit, protocol.TOTAL_IMAGES)
        )
    )
    if args.resume:
        planned = [
            i for i in planned if not os.path.isfile(protocol.image_path(run_dir, i))
        ]
    if not planned and args.benchmark <= 0:
        print(f"complete: no missing images under {run_dir}")
        return

    device = torch.device(args.device)
    tf32 = not args.no_tf32
    torch.backends.cuda.matmul.allow_tf32 = tf32
    torch.backends.cudnn.allow_tf32 = tf32

    cond_net = base.load_edm2_model(args.cond_pkl, device, name="cond")
    uncond_net = base.load_edm2_model(args.uncond_pkl, device, name="uncond")
    label_dim = int(getattr(cond_net, "label_dim", 0))
    if label_dim <= max(protocol.CLASS_INDICES):
        raise RuntimeError(
            f"largest selected class {max(protocol.CLASS_INDICES)} exceeds "
            f"conditional label_dim={label_dim}"
        )

    channels = int(cond_net.img_channels)
    resolution = int(cond_net.img_resolution)
    latent_shape = (channels, resolution, resolution)
    flat_dim = channels * resolution * resolution
    schedule = base.build_sigma_schedule(
        args.num_steps, args.sigma_min, args.sigma_max, args.rho, device=device
    )
    active_steps = list(range(1, args.num_steps))
    guidance_weight = (
        args.cfg_weight if args.guidance == "cfg" else args.apg_weight
    )
    guidance = gen.build_guidance(
        args.guidance,
        weight=guidance_weight,
        eta=args.apg_eta,
        radius=args.apg_radius,
        beta=args.apg_beta,
        momentum_per=args.apg_momentum_per,
    )
    contraction = gen.CubicPCDamping(
        args.basis,
        args.z_max,
        device,
        flat_dim,
        schedule,
        active_steps,
    )
    encoder = base.load_edm2_encoder(args.edm2_repo, args.vae_name, device)

    print(
        f"{run_name}: {protocol.TOTAL_IMAGES} images = "
        f"{protocol.NUM_CLASSES} classes x {protocol.PER_CLASS}"
    )
    print(f"classes: {list(protocol.CLASS_INDICES)}")
    print(
        f"basis PCs={contraction.selected}, z_max={contraction.z_max}, "
        f"guidance={args.guidance}, active steps={active_steps[0]}..{active_steps[-1]}"
    )

    if args.benchmark > 0:
        n = min(args.benchmark, args.batch, protocol.TOTAL_IMAGES)
        indices = list(range(n))
        noise = gen.make_initial_noise(indices, latent_shape, device)
        classes = [protocol.class_for_index(i) for i in indices]
        if device.type == "cuda":
            torch.cuda.synchronize()
        started = time.time()
        latents = gen.sample_batch(
            cond_net,
            uncond_net,
            noise,
            classes,
            schedule,
            guidance,
            frozenset(active_steps),
            contraction,
            None,
            args.force_fp32,
        )
        encoder.decode(latents.to(torch.float32))
        if device.type == "cuda":
            torch.cuda.synchronize()
        seconds = time.time() - started
        print(
            f"benchmark: {n} images in {seconds:.2f}s; "
            f"projected 5k={seconds / n * protocol.TOTAL_IMAGES / 3600:.2f} GPU-hours"
        )
        return

    os.makedirs(run_dir, exist_ok=True)
    for class_idx in protocol.CLASS_INDICES:
        os.makedirs(
            os.path.join(run_dir, "images", f"class{class_idx:04d}"),
            exist_ok=True,
        )

    config = {
        "protocol_signature": signature(args),
        "run_name": run_name,
        "status": "running",
        "model": {
            "cond": gen.file_info(args.cond_pkl),
            "uncond": gen.file_info(args.uncond_pkl),
            "label_dim": label_dim,
            "img_channels": channels,
            "img_resolution": resolution,
        },
        "guidance": guidance.config(),
        "treatment": contraction.config(),
        "activation": {
            "sigma_window": "none",
            "steps": active_steps,
            "sigmas": [float(schedule[i]) for i in active_steps],
        },
        "sampler": {
            "kind": "deterministic Heun, no churn",
            "num_steps": args.num_steps,
            "state_dtype": "float64",
            "network_dtype": "float32",
            "tf32": tf32,
        },
        "output": {
            "layout": "selected_class_directories",
            "class_directory_pattern": "images/class{actual_class_idx:04d}",
            "filename_index": "local image index shared across all grid cells",
        },
        "env": {
            "git_commit": gen.git_commit(),
            "torch": torch.__version__,
            "host": socket.gethostname(),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
    }
    config_path = os.path.join(run_dir, "config.json")
    with open(config_path, "w") as handle:
        json.dump(config, handle, indent=2)
    write_manifest(os.path.join(run_dir, "manifest.csv"))

    print(f"generating {len(planned)} missing images")
    active = frozenset(active_steps)
    started = time.time()
    done = 0
    for a in range(0, len(planned), args.batch):
        chunk = planned[a : a + args.batch]
        noise = gen.make_initial_noise(chunk, latent_shape, device)
        classes = [protocol.class_for_index(i) for i in chunk]
        latents = gen.sample_batch(
            cond_net,
            uncond_net,
            noise,
            classes,
            schedule,
            guidance,
            active,
            contraction,
            None,
            args.force_fp32,
        )
        decoded_batches = []
        for b in range(0, latents.shape[0], args.decode_batch):
            decoded = encoder.decode(
                latents[b : b + args.decode_batch].to(torch.float32)
            )
            if decoded.dtype != torch.uint8:
                raise TypeError(f"expected uint8 VAE output, got {decoded.dtype}")
            decoded_batches.append(decoded.permute(0, 2, 3, 1).cpu().numpy())
        output = np.concatenate(decoded_batches, axis=0)
        for row, index in enumerate(chunk):
            PIL.Image.fromarray(output[row], "RGB").save(
                protocol.image_path(run_dir, index)
            )

        done += len(chunk)
        if (a // args.batch) % 20 == 0 or done == len(planned):
            rate = done / max(time.time() - started, 1e-9)
            eta = (len(planned) - done) / max(rate, 1e-9)
            print(
                f"  {done}/{len(planned)} {rate:.2f} img/s eta={eta / 3600:.2f}h",
                flush=True,
            )

    complete = all(
        os.path.isfile(protocol.image_path(run_dir, i))
        for i in range(protocol.TOTAL_IMAGES)
    )
    config["status"] = "complete" if complete else "partial"
    config["env"]["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    config["env"]["generated_this_run"] = done
    config["env"]["seconds_this_run"] = round(time.time() - started, 1)
    config["guidance_stats"] = guidance.stats()
    config["treatment_stats"] = contraction.stats()
    with open(config_path, "w") as handle:
        json.dump(config, handle, indent=2)
    print(f"{config['status']}: {run_dir}")


if __name__ == "__main__":
    main()

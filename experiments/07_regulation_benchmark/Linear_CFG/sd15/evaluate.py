#!/usr/bin/env python3
"""Table-2 metrics (except HPSv2.1) for one SD-1.5 run, all 50k COCO prompts.

Inception (StyleGAN3) features -> FID and precision/recall (Kynkaanniemi k=3) vs the 5,000 COCO 2017 val
images (ADM center-crop 512); DINOv2 ViT-L/14 CLS -> FD_DINOv2 (+ DINOv2 P/R) vs the same images;
mean HSV saturation and RMS contrast (edm2.metrics_common.saturation_contrast); ECA@10.
Writes <run>/results_n<N>.json and per_image_metrics_n<N>.npz on node2's disk (+ json copy to --copy_to).
"""
from __future__ import annotations

import argparse
import json
import socket
import time
from pathlib import Path

import numpy as np
import torch

from edm2 import metrics_common as mc
from sd21.evaluate import IndexedImageDataset

HI, LO, TAU = 249, 6, 0.10


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--outroot", type=Path, default=Path("/path/to/outputs/generated_sd15"))
    ap.add_argument("--prompts", type=Path, default=Path("/path/to/outputs/generated_sd15/_reference/prompts/coco50k.jsonl"))
    ref_dir = Path(__file__).resolve().parent / "_reference"
    ap.add_argument("--inception_ref", type=Path, default=ref_dir / "coco2017_val_inception_512.pt")
    ap.add_argument("--dino_ref", type=Path, default=ref_dir / "coco2017_val_dinov2_512.pt")
    ap.add_argument("--copy_to", type=Path, default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--pr_k", type=int, default=3)
    ap.add_argument("--no_cudnn", action="store_true",
                    help="main server: system cuDNN in /lib clashes with the venv's (SUBLIBRARY_VERSION_MISMATCH)")
    args = ap.parse_args()
    torch.set_grad_enabled(False)
    if args.no_cudnn:
        torch.backends.cudnn.enabled = False
    device = torch.device("cuda")

    records = [json.loads(l) for l in args.prompts.open() if l.strip()][: args.limit]
    run_dir = args.outroot / args.run
    paths = [run_dir / r["relative_path"] for r in records]
    missing = [p for p in paths if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"missing {len(missing)} images; first is {missing[0]}")
    n = len(paths)
    t0 = time.time()

    inc_ref = torch.load(args.inception_ref, map_location="cpu", weights_only=False)
    dino_ref = torch.load(args.dino_ref, map_location="cpu", weights_only=False)
    inception, dino = mc.InceptionV3Detector(), mc.DINOv2Detector(resize_mode="torch")
    inc_f = torch.empty((n, mc.InceptionV3Detector.feature_dim), dtype=torch.float32)
    dino_f = torch.empty((n, mc.DINOv2Detector.feature_dim), dtype=torch.float32)
    per = {k: np.empty(n) for k in ("saturation", "contrast", "eca_frac", "eca_white", "eca_black")}
    loader = torch.utils.data.DataLoader(IndexedImageDataset(paths), batch_size=args.batch, shuffle=False,
                                         num_workers=args.workers, prefetch_factor=4)
    w = 0
    for images, idx in loader:
        if [int(i) for i in idx] != list(range(w, w + len(idx))):
            raise RuntimeError(f"loader order mismatch near {w}")
        images = images.to(device, non_blocking=True)
        b = len(images)
        sat, con = mc.saturation_contrast(images)
        hi, lo = (images >= HI).all(-1), (images <= LO).all(-1)
        nchw = images.permute(0, 3, 1, 2).contiguous()
        inc_f[w: w + b] = inception(nchw).float().cpu()
        dino_f[w: w + b] = dino(nchw).float().cpu()
        per["saturation"][w: w + b] = sat.cpu().numpy()
        per["contrast"][w: w + b] = con.cpu().numpy()
        per["eca_frac"][w: w + b] = (hi | lo).flatten(1).float().mean(1).cpu().numpy()
        per["eca_white"][w: w + b] = hi.flatten(1).float().mean(1).cpu().numpy()
        per["eca_black"][w: w + b] = lo.flatten(1).float().mean(1).cpu().numpy()
        w += b
        if (w // b) % 100 == 0 or w == n:
            print(f"{args.run}: {w}/{n} ({w / (time.time() - t0):.1f} img/s)", flush=True)
    assert w == n

    def fd(fake, ref):
        x = fake.double()
        return float(mc.frechet_distance(x.mean(0).numpy(), torch.cov(x.T).numpy(),
                                         np.asarray(ref["mu"]), np.asarray(ref["covariance"])))

    p_inc, r_inc = mc.precision_recall(inc_ref["features"].to(device).float(), inc_f.to(device), args.pr_k, 512)
    p_dino, r_dino = mc.precision_recall(dino_ref["features"].to(device).float(), dino_f.to(device), args.pr_k, 512)
    f = per["eca_frac"]
    result = {
        "run": args.run, "n": n,
        "precision": float(p_inc), "recall": float(r_inc), "fid": fd(inc_f, inc_ref),
        "fd_dinov2": fd(dino_f, dino_ref), "precision_dinov2": float(p_dino), "recall_dinov2": float(r_dino),
        "saturation": float(per["saturation"].mean()), "contrast": float(per["contrast"].mean()),
        "eca10": float(np.maximum(f - TAU, 0).mean()), "cr10": float((f > TAU).mean()),
        "eca10_white": float(np.maximum(per["eca_white"] - TAU, 0).mean()),
        "eca10_black": float(np.maximum(per["eca_black"] - TAU, 0).mean()),
        "protocol": {"reference": "COCO 2017 val, 5,000 images, ADM center-crop 512",
                     "inception_ref": str(args.inception_ref), "dino_ref": str(args.dino_ref),
                     "precision_recall": f"Kynkaanniemi et al. 2019, k={args.pr_k}, Inception features (DINOv2 also given)",
                     "saturation": "mean HSV saturation in [0,1]",
                     "eca": "uint8 all channels >=249 or <=6; ECA@0.10 = mean(max(f-0.10,0)) (fraction)"},
        "runtime": {"seconds": round(time.time() - t0, 1), "host": socket.gethostname(),
                    "gpu": torch.cuda.get_device_name(device),
                    "cudnn": torch.backends.cudnn.enabled},
    }
    np.savez(run_dir / f"per_image_metrics_n{n}.npz", **per)
    torch.save({"inception": inc_f.half(), "dinov2": dino_f.half()}, run_dir / f"features_n{n}.pt")
    text = json.dumps(result, indent=2) + "\n"
    (run_dir / f"results_n{n}.json").write_text(text)
    if args.copy_to:
        args.copy_to.mkdir(parents=True, exist_ok=True)
        (args.copy_to / f"{args.run}__results_n{n}.json").write_text(text)
    print(text)


if __name__ == "__main__":
    main()

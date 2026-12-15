#!/usr/bin/env python3
"""FD-DINOv2 (and DINOv2-feature precision/recall) for the SD-3.5 methods.

Reference: all 5,000 COCO 2017 val images, ADM center-crop at --resolution (same
preprocessing as the Inception reference), DINOv2 ViT-L/14 CLS features (EDM2 detector).
Generated images are read at their native resolution; the detector resizes to 224.
Writes ``_reference/coco2017_val_dinov2_<res>.pt`` once and ``<method>/fd_dinov2_n<N>.json``.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from edm2 import metrics_common as mc
from sd21.evaluate import IndexedImageDataset

from .common import METHODS, image_path, read_jsonl


def features_for(detector, paths, batch, workers, device, transform=None):
    if transform is None:
        loader = torch.utils.data.DataLoader(IndexedImageDataset(paths), batch_size=batch, shuffle=False, num_workers=workers)
        iterator = (images for images, _ in loader)
    else:
        iterator = mc.make_loader([str(p) for p in paths], batch, workers, transform=transform)
    out = torch.empty((len(paths), mc.DINOv2Detector.feature_dim), dtype=torch.float32)
    written = 0
    for images in iterator:
        nchw = images.to(device, non_blocking=True).permute(0, 3, 1, 2).contiguous()
        feats = detector(nchw).to(torch.float32)
        out[written : written + len(feats)] = feats.cpu()
        written += len(feats)
        if written % (batch * 20) == 0 or written == len(paths):
            print(f"  {written}/{len(paths)}", flush=True)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--outroot", default="/path/to/outputs/generated_sd35")
    parser.add_argument("--coco_prompts", default="/path/to/outputs/generated_sd35/_reference/prompts/coco30k.jsonl")
    parser.add_argument("--coco_annotations", default="/path/to/datasets/coco/annotations/captions_val2017.json")
    parser.add_argument("--coco_images", default="/path/to/datasets/coco/val2017")
    parser.add_argument("--resolution", type=int, default=1024)
    parser.add_argument("--limit", type=int, default=5000)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--pr_k", type=int, default=3)
    args = parser.parse_args()
    device = torch.device("cuda")
    outroot = Path(args.outroot)
    detector = mc.DINOv2Detector(resize_mode="torch")

    ref_path = outroot / "_reference" / f"coco2017_val_dinov2_{args.resolution}.pt"
    if ref_path.is_file():
        ref = torch.load(ref_path, map_location="cpu", weights_only=False)
    else:
        rows = sorted(json.load(open(args.coco_annotations))["images"], key=lambda r: int(r["id"]))
        paths = [Path(args.coco_images) / r["file_name"] for r in rows]
        print(f"DINOv2 reference from {len(paths)} COCO val images", flush=True)
        t0 = time.time()
        feats = features_for(detector, paths, args.batch, args.workers, device,
                             transform=lambda arr: mc.center_crop_imagenet(args.resolution, arr))
        ref = {"features": feats, "mu": feats.double().mean(0), "covariance": torch.cov(feats.double().T),
               "preprocessing": f"ADM center-crop-dhariwal at {args.resolution}, DINOv2 ViT-L/14 CLS (torch bicubic resize to 224)",
               "seconds": round(time.time() - t0, 1)}
        torch.save(ref, ref_path)
        print(f"wrote {ref_path}", flush=True)
    real = ref["features"].to(device)
    mu_r, cov_r = np.asarray(ref["mu"]), np.asarray(ref["covariance"])

    records = read_jsonl(args.coco_prompts)[: args.limit]
    for spec in METHODS:
        root = outroot / spec["name"] / "coco"
        paths = [image_path(root, r) for r in records]
        missing = [p for p in paths if not p.is_file()]
        if missing:
            print(f"{spec['name']}: missing {len(missing)} images, skipped"); continue
        t0 = time.time()
        print(f"{spec['name']}: DINOv2 features", flush=True)
        fake = features_for(detector, paths, args.batch, args.workers, device)
        fd = mc.frechet_distance(fake.double().mean(0).numpy(), torch.cov(fake.double().T).numpy(), mu_r, cov_r)
        precision, recall = mc.precision_recall(real, fake.to(device), args.pr_k, 512)
        result = {"method": spec["name"], "n": len(paths), "fd_dinov2": float(fd),
                  "precision_dinov2": float(precision), "recall_dinov2": float(recall),
                  "reference": str(ref_path), "detector": "DINOv2 ViT-L/14 CLS, 1024-d", "pr_k": args.pr_k,
                  "seconds": round(time.time() - t0, 1)}
        (outroot / spec["name"] / f"fd_dinov2_n{len(paths)}.json").write_text(json.dumps(result, indent=2))
        torch.save(fake, outroot / spec["name"] / f"dinov2_features_n{len(paths)}.pt")
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()

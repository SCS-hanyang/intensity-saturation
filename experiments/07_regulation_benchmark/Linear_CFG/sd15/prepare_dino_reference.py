#!/usr/bin/env python3
"""DINOv2 ViT-L/14 CLS reference for all 5,000 COCO 2017 val images at 512 (ADM center-crop),
same preprocessing as the Inception reference and sd35/evaluate_dino.py."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from edm2 import metrics_common as mc


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--coco_annotations", default="/path/to/datasets/coco/annotations/captions_val2017.json")
    ap.add_argument("--coco_images", default="/path/to/datasets/coco/val2017")
    ap.add_argument("--resolution", type=int, default=512)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    device = torch.device("cuda")
    # main server: cuDNN conv fails with CUDNN_STATUS_SUBLIBRARY_VERSION_MISMATCH; the only conv is
    # DINOv2's patch embedding, so plain CUDA kernels are used here.
    torch.backends.cudnn.enabled = False
    detector = mc.DINOv2Detector(resize_mode="torch")
    rows = sorted(json.load(open(args.coco_annotations))["images"], key=lambda r: int(r["id"]))
    paths = [str(Path(args.coco_images) / r["file_name"]) for r in rows]
    t0 = time.time()
    feats = torch.empty((len(paths), mc.DINOv2Detector.feature_dim), dtype=torch.float32)
    written = 0
    loader = mc.make_loader(paths, args.batch, args.workers, transform=lambda a: mc.center_crop_imagenet(args.resolution, a))
    with torch.no_grad():
        for images in loader:
            f = detector(images.to(device, non_blocking=True).permute(0, 3, 1, 2).contiguous()).to(torch.float32)
            feats[written: written + len(f)] = f.cpu()
            written += len(f)
    assert written == len(paths)
    torch.save({"features": feats, "mu": feats.double().mean(0), "covariance": torch.cov(feats.double().T),
                "image_ids": [int(r["id"]) for r in rows],
                "preprocessing": f"ADM center-crop-dhariwal at {args.resolution}, DINOv2 ViT-L/14 CLS (torch bicubic resize to 224)",
                "seconds": round(time.time() - t0, 1)}, args.out)
    print(f"wrote {args.out} ({written} rows, {time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()

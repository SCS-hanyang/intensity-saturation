#!/usr/bin/env python3
"""FID, precision/recall, IS, CLIP, saturation and contrast for one SD-3.5 method.

Same metric code as ``sd21.evaluate`` (StyleGAN3 InceptionV3, kNN precision/recall,
open_clip ViT-g/14) restricted to the first ``--limit`` manifest records so that a
pilot subset can be scored before the full split exists. Per-image saturation,
contrast and CLIP arrays are saved for paired comparisons in ``summarize``.
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import time
from pathlib import Path

import numpy as np
import torch

from edm2 import metrics_common as mc
from sd21.evaluate import InceptionScoreAccumulator, IndexedImageDataset, clip_batch_score, load_clip

from .common import image_path, method_spec, read_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("method", type=int)
    parser.add_argument("--outroot", required=True)
    parser.add_argument("--coco_prompts", required=True)
    parser.add_argument("--real_features", required=True)
    parser.add_argument("--limit", type=int, default=None, help="score only the first N manifest records")
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--pr_k", type=int, default=3)
    parser.add_argument("--pr_chunk", type=int, default=512)
    parser.add_argument("--is_splits", type=int, default=10)
    parser.add_argument("--clip_model", default="ViT-g-14")
    parser.add_argument("--clip_pretrained", default="laion2b_s12b_b42k")
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    spec = method_spec(args.method)
    device = torch.device(args.device)
    records = read_jsonl(args.coco_prompts)
    if args.limit is not None:
        records = records[: args.limit]
    root = Path(args.outroot) / spec["name"] / "coco"
    paths = [image_path(root, record) for record in records]
    missing = [path for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"missing {len(missing)} outputs; first is {missing[0]}")
    started = time.time()

    reference = torch.load(args.real_features, map_location="cpu", weights_only=False)
    real = reference["features"].to(device=device, dtype=torch.float32)
    detector = mc.InceptionV3Detector()
    accumulator = mc.FeatureAccumulator(mc.InceptionV3Detector.feature_dim, device)
    fake = torch.empty((len(paths), mc.InceptionV3Detector.feature_dim), device=device)
    inception_score = InceptionScoreAccumulator(len(paths), args.is_splits, device)
    clip_model, clip_preprocess, clip_tokenizer = load_clip(args.clip_model, args.clip_pretrained, device)
    loader = torch.utils.data.DataLoader(
        IndexedImageDataset(paths), batch_size=args.batch, shuffle=False, num_workers=args.workers,
        prefetch_factor=(2 if args.workers > 0 else None),
    )
    per_image = {"saturation": np.empty(len(paths)), "contrast": np.empty(len(paths)), "clip": np.empty(len(paths))}
    written = 0
    for images, indices in loader:
        images = images.to(device, non_blocking=True)
        sat, contrast = mc.saturation_contrast(images)
        nchw = images.permute(0, 3, 1, 2).contiguous()
        features = detector(nchw).to(torch.float32)
        probabilities = detector.probabilities(nchw)
        accumulator.add(features)
        fake[written : written + len(features)] = features
        inception_score.add(probabilities)
        batch_indices = [int(value) for value in indices]
        if batch_indices != list(range(written, written + len(features))):
            raise RuntimeError(f"loader order mismatch near {written}")
        clip = clip_batch_score(clip_model, clip_preprocess, clip_tokenizer,
                                [paths[i] for i in batch_indices], [records[i].prompt for i in batch_indices], device)
        per_image["saturation"][written : written + len(features)] = sat.cpu().numpy()
        per_image["contrast"][written : written + len(features)] = contrast.cpu().numpy()
        per_image["clip"][written : written + len(features)] = clip.cpu().numpy()
        written += len(features)
        print(f"metrics {spec['name']}: {written}/{len(paths)}", flush=True)

    mu, covariance = accumulator.finalize()
    fid = mc.frechet_distance(mu, covariance, np.asarray(reference["mu"]), np.asarray(reference["covariance"]))
    precision, recall = mc.precision_recall(real, fake, args.pr_k, args.pr_chunk)
    is_mean, is_std = inception_score.finalize()
    result = {
        "method_index": args.method,
        "method": spec["name"],
        "n_coco": len(paths),
        "fid": fid,
        "precision": precision,
        "recall": recall,
        "inception_score": is_mean,
        "inception_score_std": is_std,
        "saturation": float(per_image["saturation"].mean()),
        "contrast": float(per_image["contrast"].mean()),
        "clip": float(per_image["clip"].mean()),
        "fid_reference": str(Path(args.real_features).resolve()),
        "fid_reference_preprocessing": reference.get("preprocessing"),
        "clip_detail": {"model": args.clip_model, "pretrained": args.clip_pretrained, "scale": "100 * paired cosine similarity"},
        "inception_detail": {"detector": "StyleGAN3 InceptionV3", "splits": args.is_splits},
        "environment": {
            "host": socket.gethostname(), "torch": torch.__version__,
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"), "seconds": round(time.time() - started, 2),
        },
    }
    method_root = Path(args.outroot) / spec["name"]
    suffix = f"_n{len(paths)}"
    np.savez(method_root / f"per_image_metrics{suffix}.npz", **per_image)
    (method_root / f"results{suffix}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

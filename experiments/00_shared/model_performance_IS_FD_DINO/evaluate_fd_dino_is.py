#!/usr/bin/env python3
"""FD-DINOv2 and Inception Score for one 50k generated-image run.

Protocol (identical to the earlier EDM2 / DiT-XL/2 evaluations in this repo):
  * FD-DINOv2: DINOv2 ViT-L/14 CLS embedding (1024-d), torch bicubic antialias
    resize to 224x224, FP32, Frechet distance against EDM2's official
    ImageNet-512 reference statistics (dataset-refs/img512.pkl, key fd_dinov2).
  * IS: StyleGAN3 InceptionV3 pickle, 1008-way no_output_bias probabilities,
    10 splits after a seeded shuffle (paths are class-blocked), mean and std
    over splits; the global (unsplit) IS is recorded as well.

Image order comes from manifest.csv / manifest_50k.csv when present, otherwise
from a sorted glob of images/class*/*.png.
"""

from __future__ import annotations

import argparse
import csv
import json
import socket
import sys
import time
from pathlib import Path

import numpy as np
import scipy.linalg
import torch

EDM2_DIR = Path("/path/to/workspace/Linear_CFG/edm2")
sys.path.insert(0, str(EDM2_DIR))
import metrics_common as mc  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--images", type=Path, required=True, help="run directory (contains images/)")
    p.add_argument("--tag", required=True, help="unique result name, e.g. node2__generated_50k__cfg_only")
    p.add_argument("--server", required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--method", required=True)
    p.add_argument("--output-dir", type=Path, default=Path('/path/to/workspace/model_performance_IS_FD_DINO/evaluate_fd_dino_is.py').parent)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--is-splits", type=int, default=10)
    p.add_argument("--is-seed", type=int, default=0)
    p.add_argument("--expect", type=int, default=50000)
    p.add_argument("--max-images", type=int)
    p.add_argument("--reference", default=mc.IMG512_REF_URL)
    return p.parse_args()


def list_images(run_dir: Path) -> tuple[list[str], str]:
    for name in ("manifest_50k.csv", "manifest.csv"):
        path = run_dir / name
        if path.is_file():
            with path.open(newline="") as handle:
                rows = list(csv.DictReader(handle))
            if "index" in rows[0]:
                rows.sort(key=lambda r: int(r["index"]))
            return [str(run_dir / r["image"]) for r in rows], name
    paths = sorted(str(p) for p in (run_dir / "images").glob("class*/*.png"))
    return paths, "glob(images/class*/*.png)"


def inception_score(probs: torch.Tensor, splits: int, seed: int) -> dict:
    """Official IS formula, shuffled because input paths are class-blocked."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    probs = probs[torch.randperm(probs.shape[0], generator=gen)].to(torch.float64)
    if not bool((probs > 0).all()):
        raise RuntimeError("Inception returned a non-positive probability")

    def score(part: torch.Tensor) -> float:
        marginal = part.mean(dim=0, keepdim=True)
        kl = part * (part.log() - marginal.log())
        return float(kl.sum(dim=1).mean().exp())

    split_scores = torch.tensor([score(p) for p in torch.tensor_split(probs, splits)], dtype=torch.float64)
    return {
        "inception_score": float(split_scores.mean()),
        "inception_score_std": float(split_scores.std(unbiased=False)),
        "inception_score_global": score(probs),
        "splits": splits,
        "shuffle_seed": seed,
    }


def frechet_distance(mu_a, sigma_a, mu_b, sigma_b) -> float:
    m = np.square(mu_a - mu_b).sum()
    try:
        s, _ = scipy.linalg.sqrtm(np.dot(sigma_a, sigma_b), disp=False)
    except TypeError:
        s = scipy.linalg.sqrtm(np.dot(sigma_a, sigma_b))
    return float(np.real(m + np.trace(sigma_a + sigma_b - s * 2)))


def main() -> None:
    args = parse_args()
    run_dir = args.images.resolve()
    paths, source = list_images(run_dir)
    if args.max_images:
        paths = paths[: args.max_images]
    elif len(paths) != args.expect:
        raise RuntimeError(f"{run_dir}: found {len(paths)} images, expected {args.expect}")
    results_dir = args.output_dir / "results"
    inter_dir = args.output_dir / "intermediate"
    results_dir.mkdir(parents=True, exist_ok=True)
    inter_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda")
    started = time.time()
    inception = mc.InceptionV3Detector()
    dino = mc.DINOv2Detector(resize_mode="torch")
    loader = mc.make_loader(paths, args.batch, args.workers)

    probs = torch.empty((len(paths), 1008), dtype=torch.float32)
    acc = mc.FeatureAccumulator(mc.DINOv2Detector.feature_dim, device)
    written = 0
    with torch.inference_mode():
        for bi, images in enumerate(loader):
            images = images.to(device, non_blocking=True).permute(0, 3, 1, 2).contiguous()
            n = images.shape[0]
            probs[written : written + n] = inception.probabilities(images).to(torch.float32).cpu()
            acc.add(dino(images).to(torch.float32))
            written += n
            if bi % 50 == 0 or written == len(paths):
                el = time.time() - started
                print(f"{args.tag}: {written}/{len(paths)} ({written / max(el, 1):.1f} img/s)", flush=True)
    if written != len(paths):
        raise RuntimeError(f"read {written}, expected {len(paths)}")

    mu, sigma = acc.finalize()
    ref = mc.load_reference_stats(args.reference)["fd_dinov2"]
    fd = frechet_distance(mu, sigma, ref["mu"], ref["sigma"])
    is_res = inception_score(probs, args.is_splits, args.is_seed)

    np.savez_compressed(inter_dir / f"{args.tag}_dinov2_stats.npz", mu=mu, sigma=sigma, n=np.array(written))
    result = {
        "server": args.server,
        "dataset": args.dataset,
        "method": args.method,
        "image_root": str(run_dir),
        "image_list_source": source,
        "n_images": written,
        "fd_dinov2": fd,
        **is_res,
        "protocol": {
            "fd_dinov2_detector": "DINOv2 ViT-L/14 CLS embedding (1024-d), FP32",
            "fd_dinov2_resize": "torch bicubic antialias to 224x224",
            "fd_dinov2_reference": args.reference,
            "is_detector": mc.INCEPTION_URL,
            "is_formula": "StyleGAN/official IS, 1008-way no_output_bias probs, seeded shuffle, 10 splits",
        },
        "runtime": {
            "seconds": round(time.time() - started, 1),
            "host": socket.gethostname(),
            "gpu": torch.cuda.get_device_name(device),
            "torch": torch.__version__,
            "batch": args.batch,
        },
    }
    out = results_dir / f"{args.tag}.json"
    tmp = out.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(result, indent=2) + "\n")
    tmp.replace(out)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

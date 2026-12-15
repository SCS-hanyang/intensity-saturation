#!/usr/bin/env python3
"""Evaluate HPSv2.1 and FD-DINOv2 on one DiT-XL/2 50k run.

HPS uses one class-conditional prompt per ImageNet class. FD-DINOv2 follows
EDM2 exactly: DINOv2 ViT-L/14 CLS features and the official ImageNet-512
reference statistics in ``dataset-refs/img512.pkl``.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import scipy.linalg
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.models import ResNet50_Weights


HERE = Path('/path/to/workspace/Linear_CFG/dit-xl2/method_performance/evaluate_hps_fddino.py').parent
EDM2_DIR = HERE.parents[1] / "edm2"
sys.path.insert(0, str(EDM2_DIR))
import metrics_common as mc  # noqa: E402

METHODS = (
    "cfg_only",
    "apg_only",
    "cfg_cubic_z2",
    "cfg_cubic_z3",
    "apg_cubic_z2",
    "apg_cubic_z3",
)
DEFAULT_ROOT = Path("/path/to/outputs/generated_50k_dit-xl2")
PROMPT_TEMPLATE = "a photo of a {class_name}"


class EvaluationImages(Dataset):
    def __init__(self, run_dir: Path, hps_transform, max_images: int | None):
        self.run_dir = run_dir
        self.hps_transform = hps_transform
        with (run_dir / "manifest.csv").open(newline="") as handle:
            self.rows = list(csv.DictReader(handle))
        if max_images is not None:
            self.rows = self.rows[:max_images]

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        row = self.rows[index]
        path = self.run_dir / row["image"]
        with Image.open(path) as image:
            image = image.convert("RGB")
            hps_image = self.hps_transform(image)
            dino_image = torch.from_numpy(np.array(image, dtype=np.uint8, copy=True)).permute(2, 0, 1)
        return int(row["index"]), int(row["class_idx"]), hps_image, dino_image


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("method", choices=METHODS)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--output-dir", type=Path, default=HERE / "intermediate")
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--max-images", type=int)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--reference", default=mc.IMG512_REF_URL)
    return parser.parse_args()


def load_hps(prompts: list[str], device: torch.device):
    import huggingface_hub
    from hpsv2 import img_score
    from hpsv2.src.open_clip import get_tokenizer
    from hpsv2.utils import hps_version_map

    img_score.initialize_model()
    model = img_score.model_dict["model"]
    checkpoint_path = huggingface_hub.hf_hub_download(
        "xswu/HPSv2", hps_version_map["v2.1"]
    )
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["state_dict"])
    model = model.to(device).eval().requires_grad_(False)

    tokenizer = get_tokenizer("ViT-H-14")
    chunks = []
    with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.float16):
        for start in range(0, len(prompts), 128):
            tokens = tokenizer(prompts[start : start + 128]).to(device)
            chunks.append(model.encode_text(tokens, normalize=True).to(torch.float32))
    return model, img_score.model_dict["preprocess_val"], torch.cat(chunks), checkpoint_path


def summary(values: np.ndarray) -> dict[str, float | int]:
    return {
        "n": int(values.size),
        "mean": float(values.mean()),
        "std": float(values.std(ddof=1)),
        "sem": float(values.std(ddof=1) / np.sqrt(values.size)),
        "median": float(np.median(values)),
        "p05": float(np.quantile(values, 0.05)),
        "p95": float(np.quantile(values, 0.95)),
    }


def atomic_json(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n")
    temporary.replace(path)


def frechet_distance_compatible(
    mu_a: np.ndarray, sigma_a: np.ndarray, mu_b: np.ndarray, sigma_b: np.ndarray
) -> float:
    """EDM2s formula, compatible with SciPy versions before and after 1.16."""
    mean_term = np.square(mu_a - mu_b).sum()
    product = np.dot(sigma_a, sigma_b)
    try:
        root, _ = scipy.linalg.sqrtm(product, disp=False)
    except TypeError:
        root = scipy.linalg.sqrtm(product)
    return float(np.real(mean_term + np.trace(sigma_a + sigma_b - root * 2)))


def main() -> None:
    args = parse_args()
    run_dir = (args.root / args.method).resolve()
    if not (run_dir / "manifest.csv").is_file():
        raise FileNotFoundError(run_dir / "manifest.csv")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    categories = ResNet50_Weights.DEFAULT.meta["categories"]
    prompts = [PROMPT_TEMPLATE.format(class_name=name) for name in categories]
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("this full 50k evaluation requires CUDA")

    started = time.time()
    hps_model, hps_transform, text_features, checkpoint_path = load_hps(prompts, device)
    dino = mc.DINOv2Detector(resize_mode="torch")
    dataset = EvaluationImages(run_dir, hps_transform, args.max_images)
    if not dataset:
        raise RuntimeError(f"no images found in {run_dir}")
    loader = DataLoader(
        dataset,
        batch_size=args.batch,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True,
        persistent_workers=args.workers > 0,
    )

    hps_values = np.empty(len(dataset), dtype=np.float32)
    dino_accumulator = mc.FeatureAccumulator(mc.DINOv2Detector.feature_dim, device)
    written = 0
    with torch.inference_mode():
        for batch_index, (indices, classes, hps_images, dino_images) in enumerate(loader):
            expected = torch.arange(written, written + len(indices), dtype=indices.dtype)
            if not torch.equal(indices, expected):
                raise RuntimeError(f"manifest index mismatch near sample {written}")
            classes = classes.to(device, non_blocking=True)
            hps_images = hps_images.to(device, non_blocking=True)
            dino_images = dino_images.to(device, non_blocking=True)

            with torch.autocast(device_type="cuda", dtype=torch.float16):
                image_features = hps_model.encode_image(hps_images, normalize=True).to(torch.float32)
            scores = (image_features * text_features[classes]).sum(dim=1)
            hps_values[written : written + len(indices)] = scores.cpu().numpy()

            # EDM2 evaluates DINOv2 in FP32.
            dino_accumulator.add(dino(dino_images).to(torch.float32))
            written += len(indices)
            if batch_index % 100 == 0 or written == len(dataset):
                elapsed = time.time() - started
                print(
                    f"{args.method}: {written}/{len(dataset)} "
                    f"({written / max(elapsed, 1):.1f} image/s)",
                    flush=True,
                )

    if written != len(dataset):
        raise RuntimeError(f"evaluated {written}, expected {len(dataset)}")
    dino_mu, dino_sigma = dino_accumulator.finalize()
    reference = mc.load_reference_stats(args.reference)
    fd_dinov2 = frechet_distance_compatible(
        dino_mu,
        dino_sigma,
        reference["fd_dinov2"]["mu"],
        reference["fd_dinov2"]["sigma"],
    )

    np.save(args.output_dir / f"{args.method}_hpsv2_1.npy", hps_values)
    np.savez_compressed(
        args.output_dir / f"{args.method}_dinov2_stats.npz",
        mu=dino_mu,
        sigma=dino_sigma,
        n_images=np.array(len(dataset)),
    )
    result = {
        "method": args.method,
        "image_root": str(run_dir),
        "n_images": len(dataset),
        "hpsv2_1": summary(hps_values),
        "fd_dinov2": fd_dinov2,
        "protocol": {
            "hps_version": "v2.1",
            "hps_checkpoint": str(checkpoint_path),
            "hps_prompt_template": PROMPT_TEMPLATE,
            "hps_class_names": "torchvision ResNet50_Weights.DEFAULT ImageNet-1K categories",
            "fd_dinov2_detector": "DINOv2 ViT-L/14 CLS embedding (1024-d)",
            "fd_dinov2_resize": "torch bicubic antialias to 224x224",
            "fd_dinov2_reference": args.reference,
        },
        "runtime": {
            "seconds": round(time.time() - started, 1),
            "gpu": torch.cuda.get_device_name(device),
            "batch_size": args.batch,
            "workers": args.workers,
        },
    }
    atomic_json(args.output_dir / f"{args.method}.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

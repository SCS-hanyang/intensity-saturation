#!/usr/bin/env python3
"""Batch HPSv2.1 and CLIP-IQA evaluation for generated_50k images.

HPS uses the fixed prompt template 'a photo of a {ImageNet class}'. Results
are intended for paired comparisons between methods generated with the same
class and seed, not as an absolute text-to-image benchmark.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.models import ResNet50_Weights


DEFAULT_ROOT = Path("/path/to/outputs/generated_50k")
DEFAULT_OUTPUT = Path('/path/to/workspace/Linear_CFG/edm2/evaluate_hps_clipiqa.py').parent / "hps_clipiqa_results"


class ManifestImages(Dataset):
    def __init__(self, run_dir: Path, hps_transform, max_images: int | None = None):
        self.run_dir = run_dir
        self.hps_transform = hps_transform
        with (run_dir / "manifest.csv").open(newline="") as handle:
            self.rows = list(csv.DictReader(handle))
        if max_images is not None:
            self.rows = self.rows[:max_images]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows[idx]
        path = self.run_dir / row["image"]
        with Image.open(path) as image:
            image = image.convert("RGB")
            hps_image = self.hps_transform(image)
            clipiqa_image = TF.pil_to_tensor(image).to(torch.float32).div_(255)
        return (
            int(row["index"]),
            int(row["noise_seed"]),
            int(row["class_idx"]),
            row["image"],
            hps_image,
            clipiqa_image,
        )


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("method", help="Subdirectory under --root, e.g. apg_only")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-images", type=int, default=None)
    parser.add_argument("--hps-version", default="v2.1", choices=("v2.0", "v2.1"))
    parser.add_argument("--prompt-template", default="a photo of a {class_name}")
    return parser.parse_args()


def load_hps(version: str, prompts: list[str], device: torch.device):
    import huggingface_hub
    from hpsv2 import img_score
    from hpsv2.src.open_clip import get_tokenizer
    from hpsv2.utils import hps_version_map

    img_score.initialize_model()
    model = img_score.model_dict["model"]
    checkpoint_path = huggingface_hub.hf_hub_download("xswu/HPSv2", hps_version_map[version])
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["state_dict"])
    model = model.to(device).eval()

    tokenizer = get_tokenizer("ViT-H-14")
    text_chunks = []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        for start in range(0, len(prompts), 128):
            tokens = tokenizer(prompts[start : start + 128]).to(device)
            text_chunks.append(model.encode_text(tokens, normalize=True))
    text_features = torch.cat(text_chunks).to(torch.float32)
    return model, img_score.model_dict["preprocess_val"], text_features


def summarize(values: np.ndarray):
    return {
        "n": int(values.size),
        "mean": float(values.mean()),
        "std": float(values.std(ddof=1)),
        "sem": float(values.std(ddof=1) / np.sqrt(values.size)),
        "median": float(np.median(values)),
        "p05": float(np.quantile(values, 0.05)),
        "p95": float(np.quantile(values, 0.95)),
    }


def main():
    args = parse_args()
    device = torch.device("cuda")
    run_dir = (args.root / args.method).resolve()
    if not (run_dir / "manifest.csv").exists():
        raise FileNotFoundError(run_dir / "manifest.csv")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_csv = args.output_dir / f"{args.method}.csv"
    output_json = args.output_dir / f"{args.method}.json"

    categories = ResNet50_Weights.DEFAULT.meta["categories"]
    prompts = [args.prompt_template.format(class_name=name) for name in categories]
    hps_model, hps_transform, text_features = load_hps(args.hps_version, prompts, device)

    import pyiqa

    clipiqa_model = pyiqa.create_metric("clipiqa", device=device)
    dataset = ManifestImages(run_dir, hps_transform, args.max_images)
    loader = DataLoader(
        dataset,
        batch_size=args.batch,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True,
        persistent_workers=args.workers > 0,
    )

    hps_values = np.empty(len(dataset), dtype=np.float32)
    clipiqa_values = np.empty(len(dataset), dtype=np.float32)
    metadata = []
    written = 0
    started = time.time()
    with torch.inference_mode():
        for batch_idx, batch in enumerate(loader):
            indices, seeds, classes, relpaths, hps_images, clipiqa_images = batch
            hps_images = hps_images.to(device, non_blocking=True)
            clipiqa_images = clipiqa_images.to(device, non_blocking=True)
            classes_gpu = classes.to(device, non_blocking=True)

            with torch.autocast("cuda", dtype=torch.float16):
                image_features = hps_model.encode_image(hps_images, normalize=True).to(torch.float32)
            hps_scores = (image_features * text_features[classes_gpu]).sum(dim=1)
            # Keep CLIP-IQA in its official FP32 inference mode.
            clipiqa_scores = clipiqa_model(clipiqa_images).flatten()

            count = len(indices)
            sl = slice(written, written + count)
            hps_values[sl] = hps_scores.cpu().numpy()
            clipiqa_values[sl] = clipiqa_scores.to(torch.float32).cpu().numpy()
            metadata.extend(
                zip(indices.tolist(), seeds.tolist(), classes.tolist(), list(relpaths))
            )
            written += count
            if batch_idx % 100 == 0 or written == len(dataset):
                elapsed = time.time() - started
                print(
                    f"{args.method}: {written}/{len(dataset)} "
                    f"({written / max(elapsed, 1):.1f} img/s)",
                    flush=True,
                )

    if written != len(dataset):
        raise RuntimeError(f"evaluated {written}, expected {len(dataset)}")
    with output_csv.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["index", "noise_seed", "class_idx", "class_name", "prompt", "image", "hpsv2_1", "clipiqa"]
        )
        for meta, hps, clipiqa in zip(metadata, hps_values, clipiqa_values):
            index, seed, class_idx, relpath = meta
            writer.writerow(
                [index, seed, class_idx, categories[class_idx], prompts[class_idx],
                 relpath, f"{hps:.8f}", f"{clipiqa:.8f}"]
            )

    result = {
        "method": args.method,
        "image_root": str(run_dir),
        "hps_version": args.hps_version,
        "hps_prompt_template": args.prompt_template,
        "hps_interpretation": "compare paired images with identical class prompt and noise seed",
        "clipiqa_model": "pyiqa clipiqa (official CLIP-IQA implementation)",
        "hpsv2_1": summarize(hps_values),
        "clipiqa": summarize(clipiqa_values),
        "seconds": round(time.time() - started, 1),
    }
    output_json.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Read-only metrics for a class-balanced subset of generated ImageNet images.

The default subset is classes 0 through 179, 50 images per class (9,000 total).
Nothing is written under the generated-image root. Results are printed as JSON
and may optionally be copied to a separate path with --out.
"""

import argparse
import functools
import json
import os
import time
from collections import Counter

import torch

import metrics_common as mc
from prepare_real_reference import collect_paths


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate a generated class subset without modifying it.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--root", default="/path/to/outputs/generated_50k")
    parser.add_argument(
        "--real_features",
        default="/path/to/outputs/generated_50k/_reference/real_inception_50k.pt",
    )
    parser.add_argument(
        "--methods",
        nargs="*",
        default=None,
        help="method directory names; omit to discover every eligible directory",
    )
    parser.add_argument("--class_start", type=int, default=0)
    parser.add_argument("--num_classes", type=int, default=180)
    parser.add_argument("--per_class", type=int, default=50)
    parser.add_argument(
        "--imagenet_root",
        default="/path/to/datasets/imagenet/ILSVRC/Data/CLS-LOC/train",
        help="real ImageNet synset directories for matched FD-DINOv2",
    )
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--pr_k", type=int, default=3)
    parser.add_argument("--pr_chunk", type=int, default=1024)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--is_splits", type=int, default=10)
    parser.add_argument("--is_seed", type=int, default=0)
    parser.add_argument(
        "--out",
        default=None,
        help="optional JSON path outside the generated method directories",
    )
    args = parser.parse_args()
    if args.class_start < 0 or args.num_classes <= 0 or args.per_class <= 0:
        parser.error("class_start must be nonnegative and counts must be positive")
    if args.class_start + args.num_classes > 1000:
        parser.error("requested class range exceeds ImageNet's 1000 classes")
    if args.is_splits <= 0:
        parser.error("--is_splits must be positive")
    return args


def generated_paths(method_dir, class_start, num_classes, per_class):
    paths = []
    for class_idx in range(class_start, class_start + num_classes):
        class_dir = os.path.join(method_dir, "images", f"class{class_idx:04d}")
        expected = [
            os.path.join(class_dir, f"img{index:08d}.png")
            for index in range(class_idx * per_class, (class_idx + 1) * per_class)
        ]
        missing = [path for path in expected if not os.path.isfile(path)]
        if missing:
            raise RuntimeError(
                f"{os.path.basename(method_dir)} class {class_idx:04d}: "
                f"missing {len(missing)}/{per_class} images; first={missing[0]}"
            )
        paths.extend(expected)
    return paths


def discover_methods(root):
    methods = []
    for name in sorted(os.listdir(root)):
        method_dir = os.path.join(root, name)
        if os.path.isdir(os.path.join(method_dir, "images")):
            methods.append(name)
    return methods


def select_real_features(payload, class_start, num_classes, per_class):
    features = payload["features"]
    labels = payload.get("class_indices")
    if labels is None:
        raise RuntimeError("real feature payload has no class_indices")
    labels = torch.as_tensor(labels, dtype=torch.long)
    if labels.numel() != features.shape[0]:
        raise RuntimeError(
            f"real label count {labels.numel()} != feature count {features.shape[0]}"
        )
    end = class_start + num_classes
    mask = (labels >= class_start) & (labels < end)
    selected = features[mask]
    counts = Counter(labels[mask].tolist())
    expected_classes = set(range(class_start, end))
    if set(counts) != expected_classes or set(counts.values()) != {per_class}:
        raise RuntimeError(
            f"real subset is not {num_classes} classes x {per_class}: {counts}"
        )
    expected_total = num_classes * per_class
    if selected.shape[0] != expected_total:
        raise RuntimeError(
            f"selected {selected.shape[0]} real features, expected {expected_total}"
        )
    return selected.to(torch.float32)


def select_real_paths(root, class_start, num_classes, per_class):
    synsets, paths, class_indices, short = collect_paths(root, per_class)
    if len(synsets) != 1000:
        raise RuntimeError(f"expected 1000 ImageNet synsets, found {len(synsets)}")
    if short:
        raise RuntimeError(f"classes with fewer than {per_class} images: {short[:5]}")
    end = class_start + num_classes
    selected = [
        path for path, label in zip(paths, class_indices) if class_start <= label < end
    ]
    expected = num_classes * per_class
    if len(selected) != expected:
        raise RuntimeError(f"selected {len(selected)} real paths, expected {expected}")
    return selected


@torch.no_grad()
def extract_real_dino_stats(paths, detector, args, device):
    accumulator = mc.FeatureAccumulator(mc.DINOv2Detector.feature_dim, device)
    transform = functools.partial(mc.center_crop_imagenet, args.resolution)
    loader = mc.make_loader(paths, args.batch, args.workers, transform=transform)
    written = 0
    for batch_idx, images in enumerate(loader):
        images = images.to(device, non_blocking=True)
        features = detector(images.permute(0, 3, 1, 2).contiguous()).to(torch.float32)
        accumulator.add(features)
        written += features.shape[0]
        if batch_idx % 20 == 0 or written == len(paths):
            print(f"  real FD-DINOv2: {written}/{len(paths)} features", flush=True)
    if written != len(paths):
        raise RuntimeError(f"real DINO feature count {written} != {len(paths)}")
    return accumulator.finalize()


def inception_score(probs, splits, seed):
    """Official IS formula, shuffled because input paths are class-blocked."""
    if splits > probs.shape[0]:
        raise ValueError(f"invalid IS split count {splits} for {probs.shape[0]} images")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    probs = probs[torch.randperm(probs.shape[0], generator=generator)].to(torch.float64)
    if not bool((probs > 0).all()):
        raise RuntimeError("Inception returned a non-positive probability")

    def score(part):
        marginal = part.mean(dim=0, keepdim=True)
        kl = part * (part.log() - marginal.log())
        return float(kl.sum(dim=1).mean().exp())

    split_scores = [score(part) for part in torch.tensor_split(probs, splits)]
    split_tensor = torch.tensor(split_scores, dtype=torch.float64)
    return {
        "inception_score": float(split_tensor.mean()),
        "inception_score_std": float(split_tensor.std(unbiased=False)),
        "inception_score_global": score(probs),
        "inception_score_splits": splits,
        "inception_score_shuffle_seed": seed,
    }


@torch.no_grad()
def evaluate_method(
    name,
    paths,
    inception,
    dino,
    real,
    real_inception_stats,
    real_dino_stats,
    args,
    device,
):
    total = len(paths)
    fake = torch.empty(
        (total, mc.InceptionV3Detector.feature_dim),
        dtype=torch.float32,
        device=device,
    )
    inception_accumulator = mc.FeatureAccumulator(
        mc.InceptionV3Detector.feature_dim, device
    )
    dino_accumulator = mc.FeatureAccumulator(mc.DINOv2Detector.feature_dim, device)
    probabilities = torch.empty((total, 1008), dtype=torch.float32, device="cpu")
    saturation_sum = 0.0
    contrast_sum = 0.0
    written = 0
    started = time.time()
    loader = mc.make_loader(paths, args.batch, args.workers)
    for batch_idx, images in enumerate(loader):
        images = images.to(device, non_blocking=True)
        saturation, contrast = mc.saturation_contrast(images)
        saturation_sum += float(saturation.sum())
        contrast_sum += float(contrast.sum())
        nchw = images.permute(0, 3, 1, 2).contiguous()
        features = inception(nchw).to(torch.float32)
        probs = inception.probabilities(nchw).to(torch.float32)
        dino_features = dino(nchw).to(torch.float32)
        inception_accumulator.add(features)
        dino_accumulator.add(dino_features)
        fake[written : written + features.shape[0]] = features
        probabilities[written : written + features.shape[0]] = probs.cpu()
        written += features.shape[0]
        if batch_idx % 20 == 0 or written == total:
            print(f"  {name}: {written}/{total} features", flush=True)
    if written != total:
        raise RuntimeError(f"{name}: read {written} images, expected {total}")

    fake_mu, fake_sigma = inception_accumulator.finalize()
    real_mu, real_sigma = real_inception_stats
    fid = mc.frechet_distance(fake_mu, fake_sigma, real_mu, real_sigma)
    fake_dino_mu, fake_dino_sigma = dino_accumulator.finalize()
    real_dino_mu, real_dino_sigma = real_dino_stats
    fd_dinov2 = mc.frechet_distance(
        fake_dino_mu, fake_dino_sigma, real_dino_mu, real_dino_sigma
    )
    precision, recall = mc.precision_recall(
        real, fake, k=args.pr_k, chunk=args.pr_chunk
    )
    result = {
        "n_images": total,
        "fid": fid,
        "fd_dinov2": fd_dinov2,
        "precision": precision,
        "recall": recall,
        "saturation": saturation_sum / total,
        "contrast": contrast_sum / total,
        "seconds": round(time.time() - started, 1),
    }
    result.update(inception_score(probabilities, args.is_splits, args.is_seed))
    return result


def main():
    args = parse_args()
    device = torch.device(args.device)
    methods = args.methods or discover_methods(args.root)
    if not methods:
        raise RuntimeError(f"no generated method directories found under {args.root}")

    payload = torch.load(args.real_features, map_location="cpu")
    real_cpu = select_real_features(
        payload, args.class_start, args.num_classes, args.per_class
    )
    real = real_cpu.to(device)
    real_accumulator = mc.FeatureAccumulator(mc.InceptionV3Detector.feature_dim, device)
    real_accumulator.add(real)
    real_inception_stats = real_accumulator.finalize()
    print(
        f"real subset: classes {args.class_start:04d}-"
        f"{args.class_start + args.num_classes - 1:04d}, {real.shape[0]} features"
    )

    method_paths = {}
    for name in methods:
        method_dir = os.path.join(args.root, name)
        method_paths[name] = generated_paths(
            method_dir, args.class_start, args.num_classes, args.per_class
        )
        print(f"validated {name}: {len(method_paths[name])} images")

    real_paths = select_real_paths(
        args.imagenet_root, args.class_start, args.num_classes, args.per_class
    )
    inception = mc.InceptionV3Detector()
    dino = mc.DINOv2Detector()
    print("InceptionV3 and DINOv2 ViT-L/14 loaded")
    real_dino_stats = extract_real_dino_stats(real_paths, dino, args, device)
    print(f"evaluating {len(methods)} methods")
    results = {}
    for name in methods:
        results[name] = evaluate_method(
            name,
            method_paths[name],
            inception,
            dino,
            real,
            real_inception_stats,
            real_dino_stats,
            args,
            device,
        )
        print(json.dumps({name: results[name]}, indent=2), flush=True)

    payload_out = {
        "protocol": {
            "name": "read-only class-subset metric test",
            "class_range": [args.class_start, args.class_start + args.num_classes],
            "num_classes": args.num_classes,
            "per_class": args.per_class,
            "n_images": args.num_classes * args.per_class,
            "real_features": os.path.abspath(args.real_features),
            "fid_reference": "same selected classes and per-class count",
            "fd_dinov2_reference": (
                "same deterministic real ImageNet subset, EDM2 DINOv2 ViT-L/14"
            ),
            "is": (
                "StyleGAN Inception probabilities with no output bias; deterministic "
                "shuffle before split calculation"
            ),
            "note": (
                "subset metrics are for within-experiment comparison, not standard "
                "ImageNet 50k scores"
            ),
        },
        "results": results,
    }
    print(json.dumps(payload_out, indent=2))
    if args.out:
        out_dir = os.path.dirname(os.path.abspath(args.out))
        os.makedirs(out_dir, exist_ok=True)
        with open(args.out, "w") as handle:
            json.dump(payload_out, handle, indent=2)
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Build the real-image reference needed for Precision and Recall.

FID uses NVIDIA's ``dataset-refs/img512.pkl``, which stores only a mean and a
covariance.  Precision and Recall are k-nearest-neighbour statistics, so they need
per-image features and the reference statistics cannot supply them.  This script
produces them.

It takes ``--per_class`` images from each of the 1000 ImageNet synsets, so the real
set matches the class distribution of the generated sets exactly (50 per class,
50,000 total), applies EDM2's ImageNet-512 preprocessing
(``center-crop-dhariwal`` at 512x512), and caches the InceptionV3 features.

Selection is deterministic: synsets sorted by name, files sorted by name, the
first ``--per_class`` of each.  Sorted synset order is the standard 0-based
ImageNet class index, which is also the label index EDM2 was trained with; that
was checked against four classes (207 golden retriever, 504 coffee mug,
817 sports car, 947 mushroom).

``dataset_tool.py --max-images`` is not usable here: it truncates in file order,
which would take everything from the first few synsets.

Run once before any evaluation, from /path/to/workspace/Linear_CFG/edm2:

    python prepare_real_reference.py
"""

import argparse
import json
import os
import time

import torch

import metrics_common as mc

EXPECTED_NUM_CLASSES = 1000
EXPECTED_PER_CLASS = 50


def parse_args():
    parser = argparse.ArgumentParser(
        description="Cache InceptionV3 features for a class-balanced real subset.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--imagenet_root",
        default="/path/to/datasets/imagenet/ILSVRC/Data/CLS-LOC/train",
        help="directory of synset subdirectories",
    )
    parser.add_argument("--num_classes", type=int, default=1000)
    parser.add_argument("--per_class", type=int, default=50)
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument(
        "--out", default="/path/to/outputs/generated_50k/_reference/real_inception_50k.pt"
    )
    parser.add_argument(
        "--save_images",
        default=None,
        help="optional directory to also write the preprocessed 512x512 PNGs",
    )
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--warm_fid_ref",
        default=mc.IMG512_REF_URL,
        help="also pull the FID reference into the dnnlib cache, so concurrent "
        "evaluation processes do not each download it; empty string to skip",
    )
    args = parser.parse_args()
    if args.num_classes <= 0 or args.per_class <= 0:
        parser.error("--num_classes and --per_class must be positive")
    if (args.num_classes, args.per_class) != (
        EXPECTED_NUM_CLASSES, EXPECTED_PER_CLASS
    ):
        parser.error(
            "this ImageNet-50k reference requires exactly 1000 classes x "
            "50 images per class"
        )
    return args


def collect_paths(root: str, per_class: int):
    if not os.path.isdir(root):
        raise FileNotFoundError(f"imagenet root not found: {root}")
    synsets = sorted(
        name for name in os.listdir(root) if os.path.isdir(os.path.join(root, name))
    )
    if not synsets:
        raise RuntimeError(f"no synset subdirectories under {root}")

    paths, class_indices, short = [], [], []
    for class_idx, synset in enumerate(synsets):
        files = sorted(
            name
            for name in os.listdir(os.path.join(root, synset))
            if name.lower().endswith((".jpeg", ".jpg", ".png"))
        )
        chosen = files[:per_class]
        if len(chosen) < per_class:
            short.append((synset, len(chosen)))
        for name in chosen:
            paths.append(os.path.join(root, synset, name))
            class_indices.append(class_idx)
    return synsets, paths, class_indices, short


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)

    synsets, paths, class_indices, short = collect_paths(
        args.imagenet_root, args.per_class
    )
    print(f"{len(synsets)} synsets, {len(paths)} images selected")
    if len(synsets) != args.num_classes:
        raise RuntimeError(
            f"expected exactly {args.num_classes} class directories, "
            f"found {len(synsets)} under {args.imagenet_root}"
        )
    if short:
        raise RuntimeError(
            f"{len(short)} classes have fewer than {args.per_class} images; "
            f"first entries: {short[:5]}"
        )
    expected_images = args.num_classes * args.per_class
    if len(paths) != expected_images:
        raise RuntimeError(
            f"selected {len(paths)} images, expected exactly {expected_images} "
            f"({args.num_classes} classes x {args.per_class} per class)"
        )

    if args.save_images:
        os.makedirs(args.save_images, exist_ok=True)

    def transform(arr):
        return mc.center_crop_imagenet(args.resolution, arr)

    loader = mc.make_loader(paths, args.batch, args.workers, transform=transform)
    detector = mc.InceptionV3Detector()
    print("InceptionV3 loaded")

    features = torch.empty(
        (len(paths), mc.InceptionV3Detector.feature_dim),
        dtype=torch.float32,
        device="cpu",
    )
    written = 0
    start = time.time()
    with torch.no_grad():
        for batch_idx, images in enumerate(loader):
            images = images.to(device, non_blocking=True)  # N,H,W,3 uint8
            if images.shape[1] != args.resolution or images.shape[2] != args.resolution:
                raise RuntimeError(
                    f"unexpected preprocessed size {tuple(images.shape)}"
                )
            nchw = images.permute(0, 3, 1, 2).contiguous()
            feats = detector(nchw).to(torch.float32).cpu()
            features[written : written + feats.shape[0]] = feats

            if args.save_images:
                import PIL.Image

                host = images.cpu().numpy()
                for row in range(host.shape[0]):
                    index = written + row
                    sub = os.path.join(
                        args.save_images, f"class{index // args.per_class:04d}"
                    )
                    os.makedirs(sub, exist_ok=True)
                    PIL.Image.fromarray(host[row], "RGB").save(
                        os.path.join(sub, f"real{index:08d}.png")
                    )

            written += feats.shape[0]
            if batch_idx % 50 == 0 or written == len(paths):
                rate = written / max(time.time() - start, 1e-9)
                print(f"  {written}/{len(paths)}  {rate:.1f} img/s", flush=True)

    if written != len(paths):
        raise RuntimeError(f"feature count {written} != image count {len(paths)}")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    payload = {
        "features": features,
        "feature_dim": mc.InceptionV3Detector.feature_dim,
        "detector": "InceptionV3, StyleGAN3 pickle, return_features=True",
        "detector_url": mc.INCEPTION_URL,
        "n_images": len(paths),
        "per_class": args.per_class,
        "num_classes": len(synsets),
        "resolution": args.resolution,
        "preprocessing": "center-crop-dhariwal, copied from EDM2 dataset_tool.py",
        "imagenet_root": os.path.abspath(args.imagenet_root),
        "selection": "synsets sorted by name, files sorted by name, first per_class",
        "synsets": synsets,
        "class_indices": class_indices,
        "short_synsets": short,
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    torch.save(payload, args.out)

    side_car = os.path.splitext(args.out)[0] + "_meta.json"
    with open(side_car, "w") as handle:
        json.dump(
            {key: value for key, value in payload.items() if key != "features"},
            handle,
            indent=2,
        )
    print(
        f"saved {len(paths)} features to {args.out} "
        f"({os.path.getsize(args.out) / 1e6:.0f} MB)"
    )

    if args.warm_fid_ref:
        reference = mc.load_reference_stats(args.warm_fid_ref)
        print(
            f"FID reference cached, metrics available: {sorted(reference.keys())}"
        )


if __name__ == "__main__":
    main()

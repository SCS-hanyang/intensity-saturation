"""Build the class-balanced real 50k Inception reference from ImageNet training images."""

import argparse, functools, json
from pathlib import Path
import torch
from . import ROOT
from .config import assets
from .io import sha, digest, atomic_json
from . import metric_core as mc
from .detectors import Inception


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--imagenet",
        required=True,
        help="ImageNet train directory containing 1,000 synset folders.",
    )
    p.add_argument("--assets", default="configs/assets.json")
    p.add_argument("--out", required=True)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    root = Path(a.imagenet)
    out = Path(a.out)
    if out.exists():
        raise FileExistsError(out)
    cfg = assets(a.assets)
    device = torch.device(a.device)
    synsets = sorted(p.name for p in root.iterdir() if p.is_dir())
    expected = json.loads((ROOT / "assets/references/provenance.json").read_text())[
        "edm2-s"
    ]["synsets"]
    if synsets != expected:
        raise ValueError(
            "The 1,000 synsets must match the original ImageNet class order."
        )
    paths = []
    for synset in synsets:
        chosen = sorted(
            p
            for p in (root / synset).iterdir()
            if p.suffix.lower() in (".jpeg", ".jpg", ".png")
        )[:50]
        if len(chosen) != 50:
            raise ValueError(f"Fewer than 50 images in {synset}.")
        paths.extend(chosen)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    detector = Inception(cfg["evaluation"]["inception"], device)
    features = []
    loader = mc.make_loader(
        [str(p) for p in paths],
        a.batch,
        a.workers,
        functools.partial(mc.center_crop_imagenet, 512),
    )
    for i, imgs in enumerate(loader):
        features.append(detector(imgs.permute(0, 3, 1, 2).to(device)).cpu())
        if i % 100 == 0:
            print("reference", min((i + 1) * a.batch, 50000), flush=True)
    features = torch.cat(features)
    if features.shape != (50000, 2048):
        raise ValueError("Incomplete reference.")
    meta = dict(
        n_images=50000,
        num_classes=1000,
        per_class=50,
        feature_dim=2048,
        resolution=512,
        preprocessing="center-crop-dhariwal",
        selection="sorted synsets; sorted files; first 50 per class",
        synsets=synsets,
        images=[str(p.relative_to(root)) for p in paths],
        detector_sha256=sha(cfg["evaluation"]["inception"]),
        torch=torch.__version__,
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(features=features, **meta), out)
    atomic_json(out.with_suffix(".json"), meta)


if __name__ == "__main__":
    main()

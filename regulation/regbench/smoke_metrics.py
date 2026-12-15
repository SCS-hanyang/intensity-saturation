"""Check metric-detector execution on a few PNGs; never a paper evaluation."""

import argparse, json
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from . import ROOT
from .config import assets
from .io import atomic_json
from .detectors import Inception, DINO, load_hps, autocast
from .evaluate import pixels


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--images", nargs="+", required=True)
    p.add_argument("--assets", default="configs/assets.json")
    p.add_argument("--class-index", type=int, default=0)
    p.add_argument("--output", default="outputs/smoke_metrics.json")
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    if not 0 <= a.class_index < 1000:
        raise ValueError("Invalid ImageNet class.")
    if len(a.images) > 32:
        raise ValueError("Use at most 32 images for this diagnostic.")
    cfg = assets(a.assets)["evaluation"]
    device = torch.device(a.device)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    imgs = []
    for p in a.images:
        with Image.open(p) as im:
            if im.size != (512, 512):
                raise ValueError("Expected 512x512 images.")
            imgs.append(np.array(im.convert("RGB")))
    x = torch.from_numpy(np.stack(imgs)).to(device)
    f, sat = pixels(x)
    result = dict(
        protocol="diagnostic",
        n=len(imgs),
        not_for_paper_table=True,
        eca10=float(torch.clamp(f - 0.1, min=0).mean()),
        hsv_saturation=float(sat.mean()),
    )
    for name, cls, path in [
        ("inception", Inception, cfg["inception"]),
        ("dinov2", DINO, cfg["dino_checkpoint"]),
    ]:
        detector = cls(path, device)
        features = detector(x.permute(0, 3, 1, 2))
        if not torch.isfinite(features).all():
            raise ValueError("Non-finite detector output.")
        result[name + "_shape"] = list(features.shape)
        del detector, features
        torch.cuda.empty_cache()
        print(name, "passed", flush=True)
    prompts = json.loads((ROOT / "assets/prompts.json").read_text())
    model, transform, text = load_hps(cfg["hps_checkpoint"], prompts, device)
    batch = torch.stack([transform(Image.fromarray(im)) for im in imgs]).to(device)
    with autocast(device):
        emb = model.encode_image(batch, normalize=True).float()
        scores = (emb * text[a.class_index]).sum(1)
    if not torch.isfinite(scores).all():
        raise ValueError("Non-finite HPS scores.")
    result["hpsv2_1_scores"] = scores.cpu().tolist()
    atomic_json(a.output, result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()

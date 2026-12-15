#!/usr/bin/env python3
"""HPSv2.1 (paired COCO caption) and ECA@10 for one SD-1.5 run (first --limit records).

Copy of ``sd35/evaluate_hps_eca.py`` (run directory = <outroot>/<run>, coco50k prompts); runs in the ``.venv-iqa`` environment.
HPSv2.1: HPS ViT-H/14 checkpoint from xswu/HPSv2, score = 100 * cos(image, caption).
ECA@10 : per-image fraction f of pixels whose RGB channels are all extreme
         (uint8 >= 249 or <= 6); ECA@tau = mean(max(f - tau, 0)), tau = 0.10.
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
from PIL import Image
from torch.utils.data import DataLoader, Dataset

HI, LO, TAU = 249, 6, 0.10


class Images(Dataset):
    def __init__(self, image_root: Path, records: list[dict], hps_transform):
        self.root, self.records, self.tf = image_root, records, hps_transform

    def __len__(self):
        return len(self.records)

    def __getitem__(self, i):
        r = self.records[i]
        with Image.open(self.root / r["relative_path"]) as im:
            im = im.convert("RGB")
            arr = np.asarray(im)
            hi, lo = arr >= HI, arr <= LO
            frac = torch.tensor([float((hi | lo).all(-1).mean()), float(hi.all(-1).mean()), float(lo.all(-1).mean())])
            hps_img = self.tf(im)
        return int(r["index"]), hps_img, frac


def load_hps(device):
    import huggingface_hub
    from hpsv2 import img_score
    from hpsv2.src.open_clip import get_tokenizer
    from hpsv2.utils import hps_version_map

    img_score.initialize_model()
    model = img_score.model_dict["model"]
    ckpt_path = huggingface_hub.hf_hub_download("xswu/HPSv2", hps_version_map["v2.1"])
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    model = model.to(device).eval().requires_grad_(False)
    return model, img_score.model_dict["preprocess_val"], get_tokenizer("ViT-H-14"), ckpt_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("method")
    ap.add_argument("--outroot", type=Path, default=Path("/path/to/outputs/generated_sd15"))
    ap.add_argument("--prompts", type=Path, default=Path("/path/to/outputs/generated_sd15/_reference/prompts/coco50k.jsonl"))
    ap.add_argument("--copy_to", type=Path, default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    device = torch.device("cuda")
    if os.environ.get("NO_CUDNN"):  # main server: system cuDNN in /lib clashes with the venv's
        torch.backends.cudnn.enabled = False
    method_dir = args.outroot / args.method
    records = [json.loads(l) for l in args.prompts.open() if l.strip()]
    if args.limit:
        records = records[: args.limit]
    missing = [r["relative_path"] for r in records if not (method_dir / r["relative_path"]).is_file()]
    if missing:
        raise FileNotFoundError(f"missing {len(missing)} images; first is {missing[0]}")

    t0 = time.time()
    model, tf, tokenizer, ckpt_path = load_hps(device)
    loader = DataLoader(Images(method_dir, records, tf), batch_size=args.batch, shuffle=False,
                        num_workers=args.workers, pin_memory=True, persistent_workers=args.workers > 0)
    n = len(records)
    hps = np.empty(n, dtype=np.float32)
    clip_frac = np.empty((n, 3), dtype=np.float64)
    written = 0
    with torch.inference_mode():
        for bi, (idx, imgs, fr) in enumerate(loader):
            b = len(idx)
            if not torch.equal(idx, torch.arange(written, written + b, dtype=idx.dtype)):
                raise RuntimeError(f"manifest index mismatch near {written}")
            tokens = tokenizer([records[i]["prompt"] for i in idx.tolist()]).to(device)
            imgs = imgs.to(device, non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                im_f = model.encode_image(imgs, normalize=True).float()
                tx_f = model.encode_text(tokens, normalize=True).float()
            hps[written:written + b] = (100.0 * (im_f * tx_f).sum(1)).cpu().numpy()
            clip_frac[written:written + b] = fr.numpy()
            written += b
            if bi % 50 == 0 or written == n:
                print(f"{args.method}: {written}/{n} ({written / max(time.time() - t0, 1):.1f} img/s)", flush=True)
    assert written == n

    f = clip_frac[:, 0]
    out_dir = args.outroot / args.method
    suffix = f"_n{n}"
    np.savez(out_dir / f"per_image_hps_eca{suffix}.npz", hpsv2_1=hps, clip_frac=clip_frac)
    result = {
        "method": args.method, "n_images": n, "image_root": str(method_dir),
        "hpsv2_1": {"mean": float(hps.mean()), "std": float(hps.std(ddof=1)),
                    "sem": float(hps.std(ddof=1) / np.sqrt(n)), "median": float(np.median(hps))},
        "eca": {"tau": TAU, "mean_f": float(f.mean()), "CR": float((f > TAU).mean()),
                "CA": float(f[f > TAU].mean()) if (f > TAU).any() else None,
                "ECA": float(np.maximum(f - TAU, 0).mean()),
                "ECA_white": float(np.maximum(clip_frac[:, 1] - TAU, 0).mean()),
                "ECA_black": float(np.maximum(clip_frac[:, 2] - TAU, 0).mean())},
        "protocol": {"hps_version": "v2.1", "hps_checkpoint": str(ckpt_path),
                     "hps_prompt": "paired COCO caption from coco50k.jsonl", "hps_scale": "100 * cosine",
                     "clip_threshold_uint8": {"hi": HI, "lo": LO}},
        "runtime": {"seconds": round(time.time() - t0, 1), "gpu": torch.cuda.get_device_name(device), "host": socket.gethostname(), "cudnn": torch.backends.cudnn.enabled},
    }
    (out_dir / f"hps_eca{suffix}.json").write_text(json.dumps(result, indent=2) + "\n")
    if args.copy_to:
        args.copy_to.mkdir(parents=True, exist_ok=True)
        (args.copy_to / f"{args.method}__hps_eca{suffix}.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

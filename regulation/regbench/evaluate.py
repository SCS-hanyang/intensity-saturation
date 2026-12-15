"""Six table metrics, with full-50k input validation and independently resumable stages."""

import argparse
import fcntl
import importlib.metadata
import json
import pickle
import time
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from . import ROOT
from .config import assets
from .io import sha, digest, atomic_json, validated_inputs
from . import metric_core as mc
from .detectors import Inception, DINO, load_hps, autocast


class HPSImages(Dataset):
    def __init__(self, paths, transform):
        self.paths, self.transform = paths, transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(self.paths[i]) as im:
            x = self.transform(im.convert("RGB"))
        return x, i // 50


def pixels(images):
    f = ((images.amin(-1) >= 249) | (images.amax(-1) <= 6)).float().flatten(1).mean(1)
    sat = mc.saturation_contrast(images)[0]
    return f, sat


def evaluate(run, asset_config, stage="all", batch=64, workers=4, device="cuda"):
    run = Path(run)
    device = torch.device(device)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    cfg, paths = validated_inputs(run)
    case = cfg["identity"]["case"]
    ev = asset_config["evaluation"]
    spec = asset_config["models"][case["model"]]
    inputs = dict(
        config_hash=cfg["config_hash"],
        manifest_sha256=sha(run / "manifest.csv"),
        n=50000,
        assets={k: sha(p) for k, p in ev.items()},
        real_features=sha(spec["real_features"]),
        code={
            str(p.relative_to(ROOT)): sha(p)
            for p in sorted((ROOT / "regbench").rglob("*.py"))
        },
        versions={
            k: importlib.metadata.version(k)
            for k in [
                "torch",
                "torchvision",
                "diffusers",
                "numpy",
                "scipy",
                "Pillow",
                "hpsv2",
            ]
        },
        batch=batch,
        pr_k=3,
        pr_chunk=512,
        tf32_matmul=False,
        tf32_cudnn=True,
    )
    expected = json.loads((ROOT / "assets/checkpoint_hashes.json").read_text())
    checkpoint_names = {
        "inception": "inception-2015-12-05.pkl",
        "dino_checkpoint": "dinov2_vitl14_pretrain.pth",
        "reference_stats": "img512.pkl",
        "hps_checkpoint": "HPS_v2.1_compressed.pt",
    }
    for key, name in checkpoint_names.items():
        if inputs["assets"][key] != expected[name][""]:
            raise ValueError(f"Paper evaluation asset mismatch: {key}")
    input_hash = digest(inputs)
    out = run / "evaluation"
    out.mkdir(exist_ok=True)
    stages = ["core", "dino", "hps"] if stage == "all" else [stage]
    for s in stages:
        with (out / f"{s}.lock").open("w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            target = out / f"{s}.json"
            if target.exists():
                if json.loads(target.read_text())["input_hash"] != input_hash:
                    raise ValueError(
                        "Cached evaluation inputs differ; use a new evaluation directory."
                    )
                continue
            atomic_json(out / "inputs.json", inputs)
            start = time.time()
            result = dict(
                case=case["id"],
                n=50000,
                protocol="paper-50k",
                input_hash=input_hash,
                stage=s,
            )
            with open(ev["reference_stats"], "rb") as f:
                ref = pickle.load(f)
            if s == "core":
                detector = Inception(ev["inception"], device)
                features = []
                fractions = []
                saturations = []
                with torch.inference_mode():
                    for i, imgs in enumerate(mc.make_loader(paths, batch, workers)):
                        imgs = imgs.to(device)
                        features.append(detector(imgs.permute(0, 3, 1, 2)).cpu())
                        f, sat = pixels(imgs)
                        fractions.append(f.cpu().numpy())
                        saturations.append(sat.cpu().numpy())
                        if i % 100 == 0:
                            print(
                                "inception/pixels",
                                min((i + 1) * batch, 50000),
                                flush=True,
                            )
                del detector
                torch.cuda.empty_cache()
                fake = torch.cat(features).to(device)
                del features
                rp = torch.load(
                    spec["real_features"], map_location="cpu", weights_only=False
                )
                if (
                    rp["n_images"],
                    rp["num_classes"],
                    rp["per_class"],
                    rp["feature_dim"],
                ) != (50000, 1000, 50, 2048):
                    raise ValueError(
                        "Real reference must contain 50,000 class-balanced Inception features."
                    )
                real = rp["features"].to(device, torch.float32)
                if (
                    real.shape != (50000, 2048)
                    or fake.shape != (50000, 2048)
                    or not torch.isfinite(real).all()
                    or not torch.isfinite(fake).all()
                ):
                    raise ValueError("Invalid feature bank.")
                precision, recall = mc.precision_recall(real, fake, k=3, chunk=512)
                acc = mc.FeatureAccumulator(2048, device)
                acc.add(fake)
                mu, cov = acc.finalize()
                np.savez(
                    out / "inception.npz",
                    indices=np.arange(50000),
                    features=fake.cpu().numpy(),
                )
                f = np.concatenate(fractions).astype(np.float64)
                sat = np.concatenate(saturations).astype(np.float64)
                np.savez(
                    out / "pixels.npz",
                    indices=np.arange(50000),
                    f_ext=f,
                    saturation=sat,
                )
                result.update(
                    precision=precision,
                    recall=recall,
                    eca10=float(np.maximum(f - 0.1, 0).mean()),
                    hsv_saturation=float(sat.mean()),
                    fid=mc.frechet_distance(
                        mu, cov, ref["fid"]["mu"], ref["fid"]["sigma"]
                    ),
                )
                del fake, real, rp, acc
            elif s == "dino":
                detector = DINO(ev["dino_checkpoint"], device)
                acc = mc.FeatureAccumulator(1024, device)
                with torch.inference_mode():
                    for i, imgs in enumerate(mc.make_loader(paths, batch, workers)):
                        acc.add(detector(imgs.permute(0, 3, 1, 2).to(device)))
                        if i % 100 == 0:
                            print("DINOv2", min((i + 1) * batch, 50000), flush=True)
                mu, cov = acc.finalize()
                if acc.n != 50000:
                    raise ValueError("Incomplete DINO features.")
                np.savez(out / "dinov2_stats.npz", mu=mu, sigma=cov, n=acc.n)
                result["fd_dinov2"] = mc.frechet_distance(
                    mu, cov, ref["fd_dinov2"]["mu"], ref["fd_dinov2"]["sigma"]
                )
                del detector, acc
            else:
                prompts = json.loads((ROOT / "assets/prompts.json").read_text())
                model, transform, text = load_hps(ev["hps_checkpoint"], prompts, device)
                scores = []
                hps_batch = min(batch, 32)
                loader = DataLoader(
                    HPSImages(paths, transform),
                    batch_size=hps_batch,
                    num_workers=workers,
                    shuffle=False,
                )
                with torch.inference_mode(), autocast(device):
                    for i, (imgs, cls) in enumerate(loader):
                        emb = model.encode_image(
                            imgs.to(device), normalize=True
                        ).float()
                        scores.append((emb * text[cls.to(device)]).sum(1).cpu().numpy())
                        if i % 200 == 0:
                            print(
                                "HPSv2.1", min((i + 1) * hps_batch, 50000), flush=True
                            )
                vals = np.concatenate(scores)
                if len(vals) != 50000:
                    raise ValueError("Incomplete HPS scores.")
                np.savez(out / "hpsv2_1.npz", indices=np.arange(50000), scores=vals)
                result.update(
                    hpsv2_1=float(vals.mean()),
                    hpsv2_1_std=float(vals.std(ddof=1)),
                    prompts_sha256=sha(ROOT / "assets/prompts.json"),
                )
                del model, text
            torch.cuda.empty_cache()
            result["seconds"] = time.time() - start
            for k in (
                "eca10",
                "hsv_saturation",
                "precision",
                "recall",
                "hpsv2_1",
                "fd_dinov2",
                "fid",
            ):
                if k in result and not np.isfinite(result[k]):
                    raise ValueError(f"Non-finite {k}.")
            atomic_json(target, result)
            print(json.dumps(result), flush=True)
    parts = [out / f"{s}.json" for s in ("core", "dino", "hps")]
    if all(p.exists() for p in parts):
        merged = dict(
            case=case["id"], n=50000, protocol="paper-50k", input_hash=input_hash
        )
        for p in parts:
            d = json.loads(p.read_text())
            if d["input_hash"] != input_hash or d["n"] != 50000:
                raise ValueError("Mixed evaluation inputs or sample counts.")
            merged.update(
                {
                    k: d[k]
                    for k in (
                        "eca10",
                        "hsv_saturation",
                        "precision",
                        "recall",
                        "hpsv2_1",
                        "fd_dinov2",
                        "fid",
                    )
                    if k in d
                }
            )
        atomic_json(out / "metrics.json", merged)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True)
    p.add_argument("--assets", default="configs/assets.json")
    p.add_argument("--stage", choices=["all", "core", "dino", "hps"], default="all")
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    evaluate(a.run, assets(a.assets), a.stage, a.batch, a.workers, a.device)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""FID, improved precision/recall (k=3) and HPSv2.1 for one 50k run directory.

Same detectors, references and formulas as cfgpp_experiment/evaluate.py (which produced
the existing metrics.json files in generated_50k), without that experiment's
identity/hash gate, so it can evaluate any run that has a 50,000-row manifest.csv.
Writes <run>/metrics.json, <run>/inception.npz and <run>/hpsv2_1.npz.
Run with /path/to/workspace/.venv-iqa/bin/python.
"""
import argparse, csv, hashlib, json, os, sys, time
from pathlib import Path
WORK = Path("/path/to/workspace"); LINEAR = WORK / "Linear_CFG"
os.environ["HF_HOME"] = str(WORK / ".cache/huggingface")
sys.path.insert(0, str(LINEAR / "cfgpp_experiment"))
from common import disable_triton, assert_no_triton_kernels, atomic_json, sha, digest  # noqa
disable_triton()
import numpy as np, torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.models import ResNet50_Weights
sys.path.insert(0, str(LINEAR / "edm2"))
import metrics_common as mc  # noqa
from evaluate_hps_clipiqa import load_hps  # noqa
from metric_ops import frechet_distance  # noqa

REAL = LINEAR / "cfgpp_experiment/assets/real_a8910ff798a22c57c2e0d09b80a408c336b87c3cafd0165d63c516c62e31fe64.pt"


class HPSImages(Dataset):
    def __init__(self, paths, classes, transform): self.paths, self.classes, self.t = paths, classes, transform
    def __len__(self): return len(self.paths)
    def __getitem__(self, i):
        with Image.open(self.paths[i]) as im: return self.t(im.convert("RGB")), self.classes[i]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--manifest", default="manifest.csv")
    p.add_argument('--limit', type=int)
    p.add_argument('--stage', choices=['pilot','full'], required=True)
    a = p.parse_args(); assert_no_triton_kernels()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    run = Path(a.run)
    rows = list(csv.DictReader(open(run / a.manifest)))
    expected=5000 if a.stage=='pilot' else 50000
    assert len(rows)==expected, len(rows)
    if a.limit: rows = rows[:a.limit]
    dest = Path(__file__).resolve().parent / a.stage / ('smoke' if a.limit else 'results') / run.name
    dest.mkdir(parents=True, exist_ok=True)
    paths = [str(run / r["image"]) for r in rows]
    classes = [int(r["class_idx"]) for r in rows]
    indices = [int(r["index"]) for r in rows]
    missing = [q for q in paths if not os.path.isfile(q)]
    assert not missing, f"{len(missing)} missing, e.g. {missing[0]}"
    rp = torch.load(REAL, map_location="cpu")
    assert (rp["n_images"], rp["num_classes"], rp["per_class"], rp["feature_dim"]) == (50000, 1000, 50, 2048)
    assert rp["detector_url"] == mc.INCEPTION_URL
    device = torch.device("cuda"); start = time.time()
    detector = mc.InceptionV3Detector(); feats = []
    with torch.inference_mode():
        for b, imgs in enumerate(mc.make_loader(paths, 64, 4)):
            feats.append(detector(imgs.permute(0, 3, 1, 2).to(device)).float().cpu())
            if b % 100 == 0: print(f"inception {min((b+1)*64, len(paths))}/{len(paths)}", flush=True)
    fake = torch.cat(feats).to(device); del detector; torch.cuda.empty_cache()
    acc = mc.FeatureAccumulator(2048, device); acc.add(fake); mu, cov = acc.finalize()
    ref = mc.load_reference_stats(mc.IMG512_REF_URL)
    fid = frechet_distance(mu, cov, ref["fid"]["mu"], ref["fid"]["sigma"])
    real = rp["features"].to(device, torch.float32)
    if a.limit: real = real[:max(a.limit,4)]
    precision, recall = mc.precision_recall(real, fake, k=3, chunk=512)
    np.savez(dest / "inception.npz", indices=np.asarray(indices), features=fake.cpu().numpy(), mu=mu, sigma=cov)
    del fake, real, acc, rp; torch.cuda.empty_cache()
    names = ResNet50_Weights.IMAGENET1K_V2.meta["categories"]
    prompts = [f"a photo of a {n}" for n in names]
    hps, transform, text = load_hps("v2.1", prompts, device); values = []
    loader = DataLoader(HPSImages(paths, classes, transform), batch_size=32, num_workers=4, shuffle=False)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        for b, (imgs, cls) in enumerate(loader):
            f = hps.encode_image(imgs.to(device), normalize=True).float()
            values.append((f * text[cls.to(device)]).sum(1).cpu().numpy())
            if b % 200 == 0: print(f"HPSv2.1 {min((b+1)*32, len(paths))}/{len(paths)}", flush=True)
    values = np.concatenate(values)
    np.savez(dest / "hpsv2_1.npz", indices=np.asarray(indices), scores=values)
    result = {"run": str(run), "method": run.name, "stage": "smoke" if a.limit else a.stage, "n_generated": len(paths),
              "fid": fid, "precision": precision, "recall": recall,
              "hpsv2_1": float(values.mean()), "hpsv2_1_std": float(values.std(ddof=1)),
              "manifest_sha256": hashlib.sha256((run / a.manifest).read_bytes()).hexdigest(),
              "evaluation": {"real_n": min(a.limit,50000) if a.limit else 50000, "real_features": str(REAL), "fid_reference": mc.IMG512_REF_URL,
                             "detector": mc.INCEPTION_URL, "pr_k": 3, "hps_version": "v2.1",
                             "prompt_template": "a photo of a {class_name}", "prompts_sha256": digest(prompts),
                             "torch": torch.__version__, "elapsed_seconds": time.time() - start}}
    assert all(np.isfinite(result[k]) for k in ("fid", "precision", "recall", "hpsv2_1"))
    atomic_json(dest / "metrics.json", result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()

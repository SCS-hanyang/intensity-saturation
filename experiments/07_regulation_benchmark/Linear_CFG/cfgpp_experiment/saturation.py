"""APG-paper color metrics: per-image mean HSV saturation and RMS grayscale contrast.

Saturation: RGB -> HSV, S = (max-min)/max per pixel (0 where max==0), averaged over
pixels, then averaged over images (Sadat et al., arXiv 2410.02416, Sec. 5 "Color metrics").
Contrast: population std of ITU-R 601 grayscale in [0,1] per image, averaged over images.
Pure CPU (PIL + numpy); same formula as edm2/metrics_common.saturation_contrast.
"""
import argparse, csv, hashlib, json, os, socket, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from PIL import Image

W = (0.299, 0.587, 0.114)

def one(path):
    with Image.open(path) as im:
        x = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
    mx = x.max(-1); mn = x.min(-1)
    sat = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-12), 0.0)
    gray = W[0]*x[..., 0] + W[1]*x[..., 1] + W[2]*x[..., 2]
    return float(sat.mean()), float(gray.std())

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True, help="run directory containing manifest and images/")
    p.add_argument("--manifest", default="manifest.csv")
    p.add_argument("--subset", default=None, help="json with 'indices' to report as a subset")
    p.add_argument("--out", required=True, help="output prefix (writes .npz and .json)")
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--limit", type=int, default=0)
    a = p.parse_args()
    run = Path(a.run)
    rows = list(csv.DictReader(open(run / a.manifest)))
    if a.limit: rows = rows[:a.limit]
    idx = np.array([int(r["index"]) for r in rows]); paths = [str(run / r["image"]) for r in rows]
    t = time.time()
    with Pool(a.workers) as pool:
        vals = np.array(pool.map(one, paths, chunksize=64), dtype=np.float64)
    sat, con = vals[:, 0], vals[:, 1]
    np.savez(a.out + ".npz", indices=idx, saturation=sat, contrast=con)
    res = {"run": str(run), "host": socket.gethostname(), "n": len(idx),
           "saturation": float(sat.mean()), "saturation_std": float(sat.std()),
           "contrast": float(con.mean()), "contrast_std": float(con.std()),
           "manifest_sha256": hashlib.sha256((run / a.manifest).read_bytes()).hexdigest(),
           "protocol": {"saturation": "mean over pixels of HSV S=(max-min)/max on float RGB in [0,1], S=0 where max==0; then mean over images",
                        "contrast": "population std of grayscale 0.299R+0.587G+0.114B in [0,1] per image; then mean over images",
                        "resolution": "native PNG, no resize"},
           "seconds": time.time() - t}
    if a.subset:
        sel = set(json.load(open(a.subset))["indices"]); m = np.array([i in sel for i in idx])
        res["subset"] = {"n": int(m.sum()), "saturation": float(sat[m].mean()), "saturation_std": float(sat[m].std()),
                         "contrast": float(con[m].mean()), "contrast_std": float(con[m].std())}
    json.dump(res, open(a.out + ".json", "w"), indent=2)
    print(json.dumps({k: v for k, v in res.items() if k != "protocol"}))

if __name__ == "__main__": main()

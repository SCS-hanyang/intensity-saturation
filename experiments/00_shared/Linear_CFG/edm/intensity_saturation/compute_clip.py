"""Per-image intensity-clip fraction for one generated set.

A pixel is "clipped" when all three RGB channels are extreme in [-1, 1] space,
|x| > 0.95. On uint8 PNGs that is v >= 249 (x > 0.95) or v <= 6 (x < -0.95).
Three per-image fractions are stored:
  f_ext   : all channels extreme, sign ignored (the definition)
  f_white : all channels >= 249
  f_black : all channels <= 6
"""
import argparse, csv, os, sys, time
from multiprocessing import Pool
import numpy as np
from PIL import Image

HI, LO = 249, 6

def one(path):
    x = np.asarray(Image.open(path).convert("RGB"))
    hi = x >= HI
    lo = x <= LO
    ext = (hi | lo).all(-1).mean()
    white = hi.all(-1).mean()
    black = lo.all(-1).mean()
    return float(ext), float(white), float(black)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--manifest", default="manifest.csv")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--all", action="store_true", help="ignore the subset_8k column and use every manifest row")
    a = ap.parse_args()
    with open(os.path.join(a.root, a.manifest), newline="") as fh:
        rows = list(csv.DictReader(fh))
    if "subset_8k" in rows[0] and not a.all:
        rows = [r for r in rows if r["subset_8k"] == "True"]
    paths = [os.path.join(a.root, r["image"]) for r in rows]
    missing = [p for p in paths if not os.path.exists(p)]
    if missing:
        sys.exit(f"{len(missing)} images missing, e.g. {missing[0]}")
    t0 = time.time()
    with Pool(a.workers) as pool:
        res = pool.map(one, paths, chunksize=64)
    res = np.asarray(res, dtype=np.float64)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["index", "class_idx", "image", "f_ext", "f_white", "f_black"])
        for r, (e, wh, bl) in zip(rows, res):
            w.writerow([r["index"], r["class_idx"], r["image"], f"{e:.8f}", f"{wh:.8f}", f"{bl:.8f}"])
    print(f"{a.root}: n={len(rows)} mean f_ext={res[:,0].mean():.5f} "
          f"CR@10={(res[:,0]>0.10).mean():.5f} ECA@10={np.maximum(res[:,0]-0.10,0).mean():.5f} "
          f"({time.time()-t0:.0f}s)")

if __name__ == "__main__":
    main()

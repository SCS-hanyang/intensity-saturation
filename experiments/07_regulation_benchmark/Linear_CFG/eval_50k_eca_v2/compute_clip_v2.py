#!/usr/bin/env python3
"""Per-image clipped-pixel fraction with the revised pixel indicator (ECA v2).

Pixel p of image i is clipped when every channel is near white or every channel is near
black, in [-1, 1] space:

    C_i(p) = 1{ min_c x_{i,c}(p) > 0.95  or  max_c x_{i,c}(p) < -0.95 }

On uint8 PNGs (x = v/127.5 - 1) that is  min_c v >= 249  or  max_c v <= 6.
Differs from edm/intensity_saturation/compute_clip.py, whose f_ext accepted pixels whose
channels are extreme with mixed signs (e.g. R>=249, G<=6, B<=6).  f_white/f_black are the
same as before; the new f_ext equals f_white + f_black.

f_i = mean_p C_i(p);  CR@tau = P(f_i > tau);  ECA@tau = E[max(f_i - tau, 0)].
"""
import argparse, csv, json, os, socket, sys, time
from multiprocessing import Pool
import numpy as np
from PIL import Image

HI, LO, TAU = 249, 6, 0.10


def one(path):
    x = np.asarray(Image.open(path).convert("RGB"))
    white = (x >= HI).all(-1)   # min_c x > 0.95
    black = (x <= LO).all(-1)   # max_c x < -0.95
    return float((white | black).mean()), float(white.mean()), float(black.mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--manifest", default="manifest.csv")
    ap.add_argument("--out", required=True, help="output prefix: writes <out>.csv and <out>.json")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    with open(os.path.join(a.root, a.manifest), newline="") as fh:
        rows = list(csv.DictReader(fh))
    paths = [os.path.join(a.root, r["image"]) for r in rows]
    missing = [p for p in paths if not os.path.exists(p)]
    if missing:
        sys.exit(f"{len(missing)} images missing, e.g. {missing[0]}")
    t0 = time.time()
    with Pool(a.workers) as pool:
        res = np.asarray(pool.map(one, paths, chunksize=64), dtype=np.float64)
    f = res[:, 0]
    with open(a.out + ".csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["index", "class_idx", "image", "f_ext", "f_white", "f_black"])
        for r, (e, wh, bl) in zip(rows, res):
            w.writerow([r["index"], r["class_idx"], r["image"], f"{e:.8f}", f"{wh:.8f}", f"{bl:.8f}"])
    summary = {"run": a.root, "manifest": a.manifest, "host": socket.gethostname(), "n": len(rows),
               "mean_f_ext": float(f.mean()), "CR@10": float((f > TAU).mean()),
               "ECA@10": float(np.maximum(f - TAU, 0).mean()),
               "ECA_white@10": float(np.maximum(res[:, 1] - TAU, 0).mean()),
               "ECA_black@10": float(np.maximum(res[:, 2] - TAU, 0).mean()),
               "definition": "C_i(p)=1{min_c x_c(p)>0.95 or max_c x_c(p)<-0.95}, x=v/127.5-1 (uint8: all v>=249 or all v<=6); "
                             "f_i=mean_p C_i(p); CR@10=P(f_i>0.10); ECA@10=E[max(f_i-0.10,0)]",
               "seconds": time.time() - t0}
    json.dump(summary, open(a.out + ".json", "w"), indent=2)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()

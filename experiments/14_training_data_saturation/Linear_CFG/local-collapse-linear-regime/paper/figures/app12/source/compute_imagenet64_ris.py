"""Per-image saturated-pixel counts of the ImageNet-1k training set at the EDM ImageNet-64 setting.

Each JPEG is converted to RGB and transformed exactly as EDM's dataset_tool.py
--transform=center-crop-dhariwal --resolution=64x64 (the ADM crop used for the EDM ImageNet-64 model),
then mapped to x = v/127.5 - 1 in [-1, 1]. Counts follow
Linear_CFG/edm/ris_and_initial_noise_correlation/analyze_cfg_weight_signed_ris_balance.py:

    white_count    = #pixels with  x  > 0.95 in all three channels   (uint8: every channel >= 249)
    black_count    = #pixels with  x  < -0.95 in all three channels  (uint8: every channel <= 6)
    absolute_count = #pixels with |x| > 0.95 in all three channels   (uint8: every channel >= 249 or <= 6; mixed signs allowed)

Saturated pixels used for the cohort and the area are the pure white or pure black pixels, saturated = W + B
(every channel > 0.95, or every channel < -0.95). The statistics with the mixed-sign absolute_count are kept
under "definition": "absolute" for reference.

Writes data/imagenet64/train_counts.npz (uint16 counts, int16 label, synset ids, relative paths) and
data/imagenet64/train_ris_summary.json with the two statistics used by the figures:
  - population percent of images with absolute_count >= 410 (>= 10% of 4096) that are one sided
    (20*min(B,W) < max(B,W)) or two sided (20*min(B,W) > max(B,W)), max(B,W) > 0, as in figure 4.4;
  - mean saturated area over all images of area * 1{cohort}, cohorts one sided (20*min < max) and
    two sided (20*min >= max) with area > 10%, as in app6 cfg_mechanism_saturated_area.
Both are reported for the 50 classes of the generated-sample analysis and for all 1000 classes.
"""
import argparse, json, os, time, socket
from multiprocessing import Pool
from pathlib import Path
import numpy as np, PIL.Image as Image

RES, HI, LO, N_PIX, MIN_PIX = 64, 249, 6, 64 * 64, 410
TRAIN = Path("/path/to/datasets/imagenet/train")
OUT = Path('/path/to/workspace/Linear_CFG/local-collapse-linear-regime/paper/figures/app12/source/compute_imagenet64_ris.py').parent / "data" / "imagenet64"

def center_crop_dhariwal(pil, image_size=RES):
    while min(*pil.size) >= 2 * image_size:
        pil = pil.resize(tuple(x // 2 for x in pil.size), resample=Image.Resampling.BOX)
    scale = image_size / min(*pil.size)
    pil = pil.resize(tuple(round(x * scale) for x in pil.size), resample=Image.Resampling.BICUBIC)
    arr = np.array(pil); cy = (arr.shape[0] - image_size) // 2; cx = (arr.shape[1] - image_size) // 2
    return arr[cy:cy + image_size, cx:cx + image_size]

def work(path):
    try:
        with Image.open(path) as im: arr = center_crop_dhariwal(im.convert("RGB"))
        hi, lo = arr >= HI, arr <= LO
        return path, int((hi | lo).all(-1).sum()), int(hi.all(-1).sum()), int(lo.all(-1).sum())
    except Exception:
        return path, -1, -1, -1

def stats(absolute, white, black, definition="pure_bw"):
    w, b = white.astype(np.int64), black.astype(np.int64)
    a = (w + b) if definition == "pure_bw" else absolute.astype(np.int64)
    n = len(a); minority, majority = np.minimum(w, b), np.maximum(w, b)
    cohort = a >= MIN_PIX; valid = cohort & (majority > 0)
    one = valid & (20 * minority < majority); two_strict = valid & (20 * minority > majority); equal = valid & (20 * minority == majority)
    area = a / N_PIX
    return {"definition": definition, "n_images": int(n), "n_ris_cohort": int(cohort.sum()), "ris_cohort_population_percent": 100 * cohort.mean(),
            "one_sided_count": int(one.sum()), "two_sided_count": int(two_strict.sum()), "equal_ratio_count": int(equal.sum()),
            "no_pure_color_count": int((cohort & (majority == 0)).sum()),
            "one_sided_population_percent": 100 * one.mean(), "two_sided_population_percent": 100 * two_strict.mean(),
            "plotted_population_percent": 100 * (one | two_strict).mean(),
            "mean_area_percent_one_sided": 100 * float(np.mean(area * (one & (area > .1)))),
            "mean_area_percent_two_sided": 100 * float(np.mean(area * ((valid & (20 * minority >= majority)) & (area > .1)))),
            "mean_area_percent_all_ris": 100 * float(np.mean(area * (area > .1))),
            "mean_area_percent_no_cohort_restriction": 100 * float(area.mean())}

def main():
    p = argparse.ArgumentParser(); p.add_argument("--workers", type=int, default=32); p.add_argument("--limit", type=int, default=0)
    p.add_argument("--summarize-only", action="store_true", help="recompute train_ris_summary.json from the saved counts"); a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.summarize_only: return summarize()
    idx2wnid = json.load(open(OUT / "idx2wnid.json")); classes = [idx2wnid[str(i)] for i in range(1000)]
    assert classes == sorted(os.listdir(TRAIN)), "idx2wnid order must equal sorted synset folders"
    common = json.load(open(OUT / "cfg_weight_signed_ris_balance_50classes_manifest.json"))["common_class_ids"]; assert len(common) == 50
    paths, labels = [], []
    for ci, c in enumerate(classes):
        fs = sorted(os.listdir(TRAIN / c)); paths += [str(TRAIN / c / f) for f in fs]; labels += [ci] * len(fs)
    if a.limit: sel = np.random.default_rng(0).choice(len(paths), a.limit, replace=False); paths = [paths[i] for i in sel]; labels = [labels[i] for i in sel]
    labels = np.asarray(labels, np.int16); n = len(paths); print(f"{n} images, {a.workers} workers", flush=True)
    A = np.zeros(n, np.int32); Wc = np.zeros(n, np.int32); B = np.zeros(n, np.int32); order = {q: i for i, q in enumerate(paths)}; t0 = time.time()
    with Pool(a.workers) as pool:
        for k, (q, ab, wh, bl) in enumerate(pool.imap_unordered(work, paths, chunksize=256)):
            i = order[q]; A[i], Wc[i], B[i] = ab, wh, bl
            if k % 100000 == 0: print(f"  {k}/{n} {time.time()-t0:.0f}s", flush=True)
    keep = A >= 0; print(f"failed decodes: {(~keep).sum()}", flush=True)
    A, Wc, B, labels = A[keep], Wc[keep], B[keep], labels[keep]
    assert (Wc + B <= A).all()
    np.savez_compressed(OUT / "train_counts.npz", absolute_count=A.astype(np.uint16), white_count=Wc.astype(np.uint16), black_count=B.astype(np.uint16),
                        label=labels, classes=np.array(classes), paths=np.array([os.path.relpath(q, TRAIN) for q, k in zip(paths, keep) if k]))
    summarize({"host": socket.gethostname(), "seconds": round(time.time() - t0, 1), "workers": a.workers, "n_failed": int((~keep).sum())})

def summarize(env=None):
    """Aggregate statistics from data/imagenet64/train_counts.npz (re-runnable without decoding)."""
    d = np.load(OUT / "train_counts.npz"); A, Wc, B, labels = d["absolute_count"], d["white_count"], d["black_count"], d["label"]; classes = list(d["classes"])
    common = json.load(open(OUT / "cfg_weight_signed_ris_balance_50classes_manifest.json"))["common_class_ids"]; in50 = np.isin(labels, common)
    res = {"dataset": "ImageNet-1k train", "source": str(TRAIN), "n_images": int(len(A)),
           "preprocessing": "EDM dataset_tool.py --transform=center-crop-dhariwal --resolution=64x64; PIL convert('RGB'); x = v/127.5 - 1",
           "saturated_pixel": "every channel > 0.95 (white) or every channel < -0.95 (black); saturated count = W + B",
           "pixel_threshold": 0.95, "uint8_thresholds": {"white": ">= 249", "black": "<= 6"}, "ris_min_pixels": MIN_PIX, "n_pixels": N_PIX,
           "minority_to_majority_ratio": 0.05, "common_class_ids": common,
           "classes_1000": stats(A, Wc, B), "classes_50": stats(A[in50], Wc[in50], B[in50]),
           "per_class": {classes[c]: stats(A[labels == c], Wc[labels == c], B[labels == c]) for c in range(1000)},
           "absolute_definition_reference": {"classes_1000": stats(A, Wc, B, "absolute"), "classes_50": stats(A[in50], Wc[in50], B[in50], "absolute")}}
    if env: res["env"] = env
    (OUT / "train_ris_summary.json").write_text(json.dumps(res, indent=2))
    print(json.dumps({k: res[k] for k in ("classes_1000", "classes_50")}, indent=2), flush=True)

if __name__ == "__main__": main()

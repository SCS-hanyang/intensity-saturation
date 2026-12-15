#!/usr/bin/env python3
"""Baseline: a random draw from the class Gaussian N(mu, Sigma) versus the w=1 saturation mask.

For every class and every initial noise (seed) one independent sample x ~ N(mu_c, Sigma_c) is drawn,
x = mu + U diag(sqrt(lambda)) eps, eps ~ N(0, I) (torch CPU generator, seed BASE_SEED + class_idx).
Its saturation mask (all RGB |value| > alpha) is compared with the mask of the trained-model w=1
image generated from that initial noise.  The draw does not depend on the initial noise, so this is
the accuracy obtainable from the class statistics alone.

Cohorts, colour groups and aggregations are identical to
compute_w1_full_ode_saturation_precision_recall.py, whose per-class caches supply the actual,
white and black counts (run that script first).
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import compute_w1_full_ode_saturation_precision_recall as base
from compute_w1_full_ode_saturation_precision_recall import (COHORTS, DATA_DIR, DATA_ROOT, DIMENSION, EXPECTED_CLASSES,
                                                             GROUPS, IMAGE_SHAPE, N_PIXELS, OUT, REQUIRED_WEIGHTS,
                                                             aggregate, class_paths, composition, count_masks,
                                                             discover_classes, table_figure, write_latex, write_markdown)

STEM = "w1_gaussian_sample_baseline_precision_recall_50classes"
BASE_SEED = 20260921


@torch.inference_mode()
def compute_class(class_idx: int, alpha: float, device: torch.device, batch: int, actual_cache: Path) -> dict[str, np.ndarray]:
    with np.load(actual_cache) as z:
        assert int(z["class_idx"]) == class_idx and math.isclose(float(z["alpha"]), alpha)
        seeds = z["seeds"].copy()
        actual_count = z["actual_count"].astype(np.int64)
    n = len(seeds)
    p = class_paths(DATA_ROOT, class_idx)
    final = np.load(p["final"], mmap_mode="r")
    assert final.shape == (n, *IMAGE_SHAPE)
    mean = torch.as_tensor(torch.load(p["mean"], map_location="cpu", weights_only=False)).reshape(-1).float()
    cov = torch.load(p["covariance"], map_location="cpu", weights_only=False, mmap=True)
    basis = torch.as_tensor(cov[0]).float()
    eig = torch.as_tensor(cov[1]).reshape(-1).double()
    assert basis.shape == (DIMENSION, DIMENSION) and bool((eig > -1e-7).all())
    scale = torch.sqrt(eig.clamp_min(0)).float()
    mean, basis, scale = mean.to(device), basis.to(device), scale.to(device)
    gen = torch.Generator(device="cpu").manual_seed(BASE_SEED + class_idx)

    out = {k: np.zeros(n, dtype=np.int64) for k in ("predicted_count", "intersection_count")}
    started = time.perf_counter()
    for s in range(0, n, batch):
        e = min(s + batch, n)
        actual = torch.from_numpy(np.asarray(final[s:e], dtype=np.float32)).to(device).reshape(e - s, -1)
        am = count_masks(actual, alpha)["absolute"]
        assert np.array_equal(am.sum((-2, -1)).cpu().numpy(), actual_count[s:e])
        eps = torch.randn((e - s, DIMENSION), generator=gen).to(device)
        sample = (eps * scale) @ basis.T + mean
        pm = count_masks(sample, alpha)["absolute"]
        out["predicted_count"][s:e] = pm.sum((-2, -1)).cpu().numpy()
        out["intersection_count"][s:e] = (am & pm).sum((-2, -1)).cpu().numpy()
    out["seeds"] = seeds
    out["elapsed_seconds"] = np.asarray(time.perf_counter() - started)
    out["generator_seed"] = np.asarray(BASE_SEED + class_idx)
    del basis, mean, scale, cov
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--alpha", type=float, default=0.95)
    ap.add_argument("--composition-ratio", type=float, default=0.05)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--batch-size", type=int, default=250)
    ap.add_argument("--recompute", action="store_true")
    args = ap.parse_args()
    alpha, ratio = args.alpha, args.composition_ratio
    device = torch.device(args.device)
    classes = discover_classes(DATA_ROOT)
    if len(classes) != EXPECTED_CLASSES:
        raise SystemExit(f"expected {EXPECTED_CLASSES} classes, found {len(classes)}")

    chunks, audit_classes = [], []
    for class_idx in classes:
        actual_cache = DATA_DIR / f"class_{class_idx:03d}_alpha{round(alpha * 100):03d}.npz"
        cache = DATA_DIR / f"class_{class_idx:03d}_alpha{round(alpha * 100):03d}_gaussian_baseline.npz"
        if cache.exists() and not args.recompute:
            with np.load(cache) as z:
                d = {k: z[k] for k in z.files}
            source = "cache"
        else:
            d = compute_class(class_idx, alpha, device, args.batch_size, actual_cache)
            d["class_idx"], d["alpha"] = np.asarray(class_idx), np.asarray(alpha)
            np.savez_compressed(cache, **d)
            source = "computed"
        with np.load(actual_cache) as z:
            assert np.array_equal(z["seeds"], d["seeds"])
            frame = pd.DataFrame({"class_idx": class_idx, "seed": d["seeds"],
                                  **{k: z[k].astype(np.int64) for k in ("actual_count", "white_count", "black_count")}})
        frame["predicted_count"] = d["predicted_count"]
        frame["intersection_count"] = d["intersection_count"]
        assert np.all(frame.intersection_count <= np.minimum(frame.actual_count, frame.predicted_count))
        frame["composition"] = composition(frame.white_count.to_numpy(), frame.black_count.to_numpy(), ratio)
        chunks.append(frame)
        audit_classes.append({"class_idx": class_idx, "n_samples": len(frame), "source": source, "cache": str(cache),
                              "generator_seed": int(d["generator_seed"]),
                              "mean_predicted_coverage": float(frame.predicted_count.mean() / N_PIXELS),
                              "mean_actual_coverage": float(frame.actual_count.mean() / N_PIXELS)})
        print(f"[class {class_idx:03d}] {source} n={len(frame)} elapsed={float(d['elapsed_seconds']):.1f}s "
              f"pred cov={audit_classes[-1]['mean_predicted_coverage']:.4f} actual cov={audit_classes[-1]['mean_actual_coverage']:.4f}", flush=True)

    samples = pd.concat(chunks, ignore_index=True)
    res = aggregate(samples)
    res.to_csv(OUT / f"{STEM}.csv", index=False)
    samples.to_csv(DATA_DIR / f"{STEM}_per_sample.csv.gz", index=False)
    title_md = f"# Gaussian-sample baseline: w=1 intensity-saturation precision / recall ({len(classes)} classes)"
    write_markdown(res, OUT / f"{STEM}.md", alpha, ratio, len(classes))
    md = (OUT / f"{STEM}.md").read_text().split("\n")
    md[0] = title_md
    md[2] = (f"Saturation mask: all RGB |value| > {alpha:g}. Baseline: one independent draw x = μ + U diag(√λ) ε, ε ~ N(0, I), "
             f"per initial noise (torch CPU generator, seed {BASE_SEED} + class); the draw is independent of the initial noise.")
    (OUT / f"{STEM}.md").write_text("\n".join(md))
    write_latex(res, OUT / f"{STEM}.tex")
    _table_figure_baseline(res, OUT / STEM, alpha, ratio, len(classes))
    audit = {"data_root": str(DATA_ROOT), "classes": classes, "n_classes": len(classes), "n_samples": int(len(samples)),
             "alpha": alpha, "baseline": "x = mu + U diag(sqrt(lambda)) eps, eps ~ N(0,I), one draw per initial noise, independent of it",
             "generator": f"torch.Generator('cpu').manual_seed({BASE_SEED} + class_idx), consumed in sample order",
             "saturation_mask": "all RGB |value| > alpha", "minority_to_majority_threshold": ratio,
             "actual_counts_source": "per-class caches of compute_w1_full_ode_saturation_precision_recall.py (re-verified against final.npy)",
             "cohorts": {c: (None if v is None else f"actual_count >= {math.ceil(v * N_PIXELS)}") for c, v in COHORTS},
             "composition_population": samples.composition.value_counts().to_dict(), "classes_detail": audit_classes}
    (OUT / f"{STEM}.json").write_text(json.dumps(audit, indent=2) + "\n")
    pd.set_option("display.width", 200)
    print(res[["cohort", "composition", "n_samples", "pooled_precision", "pooled_recall", "sample_mean_precision",
               "sample_mean_recall", "sample_mean_precision_n", "sample_mean_recall_n"]].to_string(index=False))
    print(OUT / f"{STEM}.png")


def _table_figure_baseline(res, stem, alpha, ratio, n_classes):
    import matplotlib.pyplot as plt
    original_text = plt.Axes.text

    def patched(self, x, y, s, *a, **k):
        if s.startswith("Full analytic ODE prediction"):
            s = f"Gaussian-sample baseline for the w=1 intensity-saturation mask ({n_classes} classes, α = {alpha:g})"
        elif s.startswith("Saturation:"):
            s = s.replace("Saturation:", "Baseline: one draw x = μ + U diag(√λ) ε, ε ~ N(0, I) per initial noise, independent of it.  Saturation:")
        return original_text(self, x, y, s, *a, **k)

    plt.Axes.text = patched
    try:
        table_figure(res, stem, alpha, ratio, n_classes)
    finally:
        plt.Axes.text = original_text


if __name__ == "__main__":
    main()

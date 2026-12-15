#!/usr/bin/env python3
"""Precision / recall of the full analytic-ODE prediction for the w=1 intensity-saturation mask.

Saturation mask (former "RIS"): every RGB channel has |value| > alpha (alpha = 0.95) in the
trained-model w=1 image.  The prediction applies the linear-Gaussian probability-flow ODE gain
sqrt(lambda_i / (lambda_i + sigma_max^2)) to the centred initial noise sigma_max*z - mu in the
class covariance eigenbasis, adds mu back, and thresholds the result with the same alpha.

Classes: every class in the data root whose cfg_samples/cfg folder contains w1, w2, w2.5, w3 and
w3.5 (exactly 50 are expected).

Reported for each actual-coverage cohort (all, >=5%, >=10%, >=20%, >=50%) and each colour group
(all samples; one colour: min(W,B)/max(W,B) < 5%; coexistence: >= 5%, W = white all RGB > alpha,
B = black all RGB < -alpha, samples with W=B=0 excluded from both colour groups):
  pixel-pooled precision / recall   = sum(intersection) / sum(predicted | actual)
  mean of per-sample precision / recall, samples with a zero denominator excluded per metric.

Outputs (parent ``tables`` directory): CSV, LaTeX (booktabs + multirow), Markdown, PNG/PDF table
figure and a JSON audit.  Per-class per-sample counts are cached in ``source/data``.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from fractions import Fraction
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

HERE = Path('/path/to/workspace/Linear_CFG/local-collapse-linear-regime/paper/tables/source/compute_w1_full_ode_saturation_precision_recall.py').parent
DATA_DIR = HERE / "data"
OUT = HERE.parent
STEM = "w1_full_ode_saturation_precision_recall_50classes"
DATA_ROOT = Path("/path/to/outputs/Covariance_ImageNetGenerated")
REQUIRED_WEIGHTS = ("w1", "w2", "w2.5", "w3", "w3.5")
EXPECTED_CLASSES = 50
REFERENCE_CONFIG_CLASS = 523
LEGACY_RESULTS = Path("/path/to/workspace/Linear_CFG/edm/ris_and_initial_noise_correlation/results")
IMAGE_SHAPE = (3, 64, 64)
DIMENSION = math.prod(IMAGE_SHAPE)
N_PIXELS = 64 * 64
COHORTS = [("all", None), ("coverage_ge05", 0.05), ("coverage_ge10", 0.10),
           ("coverage_ge20", 0.20), ("coverage_ge50", 0.50)]
COHORT_LABEL = {"all": "All samples", "coverage_ge05": "Coverage ≥ 5%", "coverage_ge10": "Coverage ≥ 10%",
                "coverage_ge20": "Coverage ≥ 20%", "coverage_ge50": "Coverage ≥ 50%"}
GROUPS = ["all", "one_color", "coexistence"]
GROUP_LABEL = {"all": "All", "one_color": "One colour", "coexistence": "Coexistence"}


# ----------------------------------------------------------------------------- data discovery
def discover_classes(data_root: Path) -> list[int]:
    found = []
    for class_dir in sorted(data_root.glob("class_*")):
        suffix = class_dir.name.removeprefix("class_")
        if not (class_dir.is_dir() and suffix.isdigit()):
            continue
        cfg = class_dir / "cfg_samples" / "cfg"
        if all((cfg / w).is_dir() for w in REQUIRED_WEIGHTS):
            found.append(int(suffix))
    return sorted(found)


def class_paths(data_root: Path, class_idx: int) -> dict[str, Path]:
    class_dir = data_root / f"class_{class_idx}"
    w1 = class_dir / "cfg_samples" / "cfg" / "w1"
    return {"mean": class_dir / "mean.pt", "covariance": class_dir / "covariance.pt",
            "config": class_dir / "cfg_samples" / "config.json", "meta": w1 / "meta.json",
            "final": w1 / "final.npy"}


def make_initial_noise(seeds: np.ndarray) -> torch.Tensor:
    values = torch.empty((len(seeds), DIMENSION), dtype=torch.float32)
    for row, seed in enumerate(seeds.tolist()):
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        values[row] = torch.randn(IMAGE_SHAPE, generator=gen).reshape(-1)
    return values


def count_masks(flat: torch.Tensor, alpha: float) -> dict[str, torch.Tensor]:
    img = flat.reshape(-1, *IMAGE_SHAPE)
    return {"absolute": (img.abs() > alpha).all(1), "white": (img > alpha).all(1), "black": (img < -alpha).all(1)}


# ----------------------------------------------------------------------------- per-class compute
@torch.inference_mode()
def compute_class(class_idx: int, alpha: float, device: torch.device, batch: int) -> dict[str, np.ndarray]:
    p = class_paths(DATA_ROOT, class_idx)
    final = np.load(p["final"], mmap_mode="r")
    n = len(final)
    assert final.shape == (n, *IMAGE_SHAPE)
    if p["config"].exists() and p["meta"].exists():
        config = json.loads(p["config"].read_text())
        meta = json.loads(p["meta"].read_text())
        assert int(config["class_idx"]) == class_idx and int(meta["class_idx"]) == class_idx
        assert math.isclose(float(meta["weight"]), 1.0) and int(meta["n_samples"]) == n
        config_source = str(p["config"])
    else:
        # The three later-added classes (534, 535, 555) ship only final.npy; earlier analyses
        # (analyze_u1_direction_one_color.py) used the shared sampler config of class 523 for them.
        config = json.loads(class_paths(DATA_ROOT, REFERENCE_CONFIG_CLASS)["config"].read_text())
        config_source = f"reference config of class {REFERENCE_CONFIG_CLASS} (class has no config.json/meta.json)"
    assert int(config["n_samples"]) == n
    seed_start = int(config["seeds"]["start"])
    assert int(config["seeds"]["n"]) == n
    seeds = np.arange(seed_start, seed_start + n, dtype=np.int64)
    sigma_max = float(config.get("sigma_max", 80.0))

    mean = torch.as_tensor(torch.load(p["mean"], map_location="cpu", weights_only=False)).reshape(-1).float()
    cov = torch.load(p["covariance"], map_location="cpu", weights_only=False, mmap=True)
    basis = torch.as_tensor(cov[0]).float()
    eig = torch.as_tensor(cov[1]).reshape(-1).double()
    assert mean.numel() == DIMENSION and basis.shape == (DIMENSION, DIMENSION) and eig.numel() == DIMENSION
    assert bool((eig > -1e-7).all())
    gain = torch.sqrt(eig.clamp_min(0) / (eig.clamp_min(0) + sigma_max ** 2)).float()
    mean, basis, gain = mean.to(device), basis.to(device), gain.to(device)

    out = {k: np.zeros(n, dtype=np.int64) for k in
           ("actual_count", "white_count", "black_count", "predicted_count", "intersection_count")}
    started = time.perf_counter()
    for s in range(0, n, batch):
        e = min(s + batch, n)
        actual = torch.from_numpy(np.asarray(final[s:e], dtype=np.float32)).to(device).reshape(e - s, -1)
        assert torch.isfinite(actual).all()
        am = count_masks(actual, alpha)
        noise = make_initial_noise(seeds[s:e]).to(device)
        coeff = (noise * sigma_max - mean) @ basis
        pred = (coeff * gain) @ basis.T + mean
        pm = count_masks(pred, alpha)["absolute"]
        out["actual_count"][s:e] = am["absolute"].sum((-2, -1)).cpu().numpy()
        out["white_count"][s:e] = am["white"].sum((-2, -1)).cpu().numpy()
        out["black_count"][s:e] = am["black"].sum((-2, -1)).cpu().numpy()
        out["predicted_count"][s:e] = pm.sum((-2, -1)).cpu().numpy()
        out["intersection_count"][s:e] = (am["absolute"] & pm).sum((-2, -1)).cpu().numpy()
    out["seeds"] = seeds
    out["elapsed_seconds"] = np.asarray(time.perf_counter() - started)
    out["sigma_max"] = np.asarray(sigma_max)
    out["config_source"] = np.asarray(config_source)
    del basis, mean, gain, cov
    torch.cuda.empty_cache() if device.type == "cuda" else None
    return out


def cross_check_legacy(class_idx: int, d: dict[str, np.ndarray], alpha: float) -> dict[str, object]:
    """Compare with older caches computed from the previous data location (informational)."""
    report: dict[str, object] = {}
    old = LEGACY_RESULTS / "ris_mask_prediction" / "raw" / f"class_{class_idx:03d}.npz"
    if old.exists():
        with np.load(old) as z:
            ai, = np.flatnonzero(np.isclose(z["ris_thresholds"], alpha))
            mi = list(z["method_ids"]).index("full_probability_ode")
            report["ris_mask_prediction_raw"] = {
                "actual_equal": bool(np.array_equal(z["actual_count"][ai], d["actual_count"])),
                "predicted_equal": bool(np.array_equal(z["predicted_count"][ai, mi], d["predicted_count"])),
                "intersection_equal": bool(np.array_equal(z["intersection_count"][ai, mi], d["intersection_count"])),
                "predicted_max_abs_diff": int(np.abs(z["predicted_count"][ai, mi].astype(np.int64) - d["predicted_count"]).max()),
            }
    old = LEGACY_RESULTS / "cfg_weight_signed_ris_balance" / "raw" / f"class_{class_idx:03d}.npz"
    if old.exists():
        with np.load(old) as z:
            if np.isclose(float(z["pixel_threshold"]), alpha):
                wi, = np.flatnonzero(np.isclose(z["weights"], 1.0))
                report["cfg_weight_signed_ris_balance_raw"] = {
                    "actual_equal": bool(np.array_equal(z["absolute_count"][wi].astype(np.int64), d["actual_count"])),
                    "white_equal": bool(np.array_equal(z["white_count"][wi].astype(np.int64), d["white_count"])),
                    "black_equal": bool(np.array_equal(z["black_count"][wi].astype(np.int64), d["black_count"])),
                }
    return report


# ----------------------------------------------------------------------------- aggregation
def composition(white: np.ndarray, black: np.ndarray, ratio: float) -> np.ndarray:
    major, minor = np.maximum(white, black), np.minimum(white, black)
    fr = Fraction(str(ratio))
    below = fr.denominator * minor < fr.numerator * major  # exact decimal boundary
    return np.select([(major > 0) & below, (major > 0) & ~below], ["one_color", "coexistence"], default="no_white_black")


def aggregate(samples: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for cohort, cov in COHORTS:
        sel = samples if cov is None else samples[samples.actual_count >= math.ceil(N_PIXELS * cov)]
        for group in GROUPS:
            sub = sel if group == "all" else sel[sel.composition == group]
            a, p, i = (sub[c].to_numpy(np.int64) for c in ("actual_count", "predicted_count", "intersection_count"))
            row = {"cohort": cohort, "cohort_label": COHORT_LABEL[cohort], "coverage_threshold": cov,
                   "composition": group, "composition_label": GROUP_LABEL[group],
                   "n_classes": int(sub.class_idx.nunique()), "n_samples": len(sub),
                   "actual_pixels": int(a.sum()), "predicted_pixels": int(p.sum()), "intersection_pixels": int(i.sum()),
                   "pooled_precision": i.sum() / p.sum() if p.sum() else np.nan,
                   "pooled_recall": i.sum() / a.sum() if a.sum() else np.nan}
            for metric, denom in (("precision", p), ("recall", a)):
                valid = denom > 0
                row[f"sample_mean_{metric}"] = float((i[valid] / denom[valid]).mean()) if valid.any() else np.nan
                row[f"sample_mean_{metric}_n"] = int(valid.sum())
            rows.append(row)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- outputs
def fmt(v: float) -> str:
    return "–" if not np.isfinite(v) else f"{v:.3f}"


def write_markdown(res: pd.DataFrame, path: Path, alpha: float, ratio: float, n_classes: int) -> None:
    lines = [f"# Full analytic ODE: w=1 intensity-saturation precision / recall ({n_classes} classes)", "",
             f"Saturation mask: all RGB |value| > {alpha:g}. Prediction: sqrt(λ/(λ+σ_max²)) gain on σ_max·z − μ in the class eigenbasis, same threshold.",
             f"White: all RGB > {alpha:g}; black: all RGB < −{alpha:g}. One colour: min(W,B)/max(W,B) < {ratio:.0%}; coexistence: ≥ {ratio:.0%}; W=B=0 samples appear only in 'All'.",
             "Pooled = pixel-pooled over the cohort; Sample mean = mean of per-sample ratios, zero-denominator samples excluded (valid counts in the CSV).", "",
             "| Cohort | Group | N | Pooled P | Pooled R | Sample-mean P | Sample-mean R |", "|---|---|---:|---:|---:|---:|---:|"]
    for r in res.itertuples():
        lines.append(f"| {r.cohort_label} | {r.composition_label} | {r.n_samples:,} | {fmt(r.pooled_precision)} | {fmt(r.pooled_recall)} | "
                     f"{fmt(r.sample_mean_precision)} | {fmt(r.sample_mean_recall)} |")
    path.write_text("\n".join(lines) + "\n")


def write_latex(res: pd.DataFrame, path: Path) -> None:
    lines = [r"\begin{tabular}{llrrrrr}", r"\toprule",
             r"Cohort & Group & $N$ & \multicolumn{2}{c}{Pixel-pooled} & \multicolumn{2}{c}{Mean of per-sample} \\",
             r"\cmidrule(lr){4-5} \cmidrule(lr){6-7}",
             r" & & & Precision & Recall & Precision & Recall \\", r"\midrule"]
    for ci, (cohort, _) in enumerate(COHORTS):
        sub = res[res.cohort == cohort]
        for i, r in enumerate(sub.itertuples()):
            label = COHORT_LABEL[cohort].replace("≥", r"$\geq$").replace("%", r"\%")
            first = rf"\multirow{{{len(sub)}}}{{*}}{{{label}}}" if i == 0 else ""
            lines.append(f"{first} & {r.composition_label} & {r.n_samples:,} & {fmt(r.pooled_precision)} & {fmt(r.pooled_recall)} & "
                         f"{fmt(r.sample_mean_precision)} & {fmt(r.sample_mean_recall)} \\\\")
        if ci < len(COHORTS) - 1:
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}"]
    path.write_text("\n".join(lines).replace("–", "--") + "\n")


def table_figure(res: pd.DataFrame, stem: Path, alpha: float, ratio: float, n_classes: int, fontsize: float = 9.5) -> None:
    col_labels = ["Cohort", "Group", "N", "Precision", "Recall", "Precision", "Recall"]
    cells, sep_rows = [], []
    for cohort, _ in COHORTS:
        sub = res[res.cohort == cohort]
        for i, r in enumerate(sub.itertuples()):
            cells.append([COHORT_LABEL[cohort] if i == 0 else "", r.composition_label, f"{r.n_samples:,}",
                          fmt(r.pooled_precision), fmt(r.pooled_recall), fmt(r.sample_mean_precision), fmt(r.sample_mean_recall)])
        sep_rows.append(len(cells))
    fig, ax = plt.subplots(figsize=(9.0, 0.30 * (len(cells) + 4.5)))
    ax.axis("off")
    widths = [0.17, 0.15, 0.12, 0.14, 0.14, 0.14, 0.14]
    table = ax.table(cellText=cells, colLabels=col_labels, colWidths=widths, loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(fontsize)
    table.scale(1, 1.45)
    for (r, c), cl in table.get_celld().items():
        cl.set_edgecolor("0.75")
        cl.set_linewidth(0.6)
        if r == 0:
            cl.set_text_props(weight="bold")
            cl.set_facecolor("0.92")
        elif c in (5, 6):
            cl.set_facecolor("#EAF2FB")
        if r > 0 and c in (0, 1):
            cl._loc = "left"
        if r in sep_rows[:-1] and r > 0:
            cl.visible_edges = "BLR" if c else "BLR"
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    inv = ax.transAxes.inverted()
    for c0, c1, label in ((3, 4, "Pixel-pooled"), (5, 6, "Mean of per-sample")):
        left = table[0, c0].get_window_extent(renderer)
        right = table[0, c1].get_window_extent(renderer)
        x0, y = inv.transform((left.x0, left.y1))
        x1 = inv.transform((right.x1, right.y1))[0]
        ax.text((x0 + x1) / 2, y + 0.012, label, ha="center", va="bottom", fontsize=fontsize + 1, weight="bold", transform=ax.transAxes)
        ax.plot([x0 + 0.004, x1 - 0.004], [y + 0.008, y + 0.008], color="0.3", lw=0.8, transform=ax.transAxes, clip_on=False)
    ax.text(0.5, 1.09, f"Full analytic ODE prediction of the w=1 intensity-saturation mask ({n_classes} classes, α = {alpha:g})",
            ha="center", va="bottom", fontsize=fontsize + 2, weight="bold", transform=ax.transAxes)
    ax.text(0.0, -0.02,
            f"Saturation: all RGB |value| > {alpha:g}.  Cohorts by actual saturated-pixel coverage.  "
            f"One colour: min(W,B)/max(W,B) < {ratio:.0%}, coexistence: ≥ {ratio:.0%} (W: all RGB > {alpha:g}, B: all RGB < −{alpha:g}); "
            f"samples with W=B=0 are only in 'All'.  Pixel-pooled: Σ intersection / Σ predicted (precision) or Σ actual (recall).  "
            f"Mean of per-sample: mean of per-sample ratios, zero-denominator samples excluded.",
            ha="left", va="top", fontsize=fontsize - 2, transform=ax.transAxes, wrap=True)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"{stem}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------------------- main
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
    print(f"[classes] {len(classes)} classes with {REQUIRED_WEIGHTS}: {classes}", flush=True)
    if len(classes) != EXPECTED_CLASSES:
        raise SystemExit(f"expected {EXPECTED_CLASSES} classes, found {len(classes)}")

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    chunks, audit_classes = [], []
    for class_idx in classes:
        cache = DATA_DIR / f"class_{class_idx:03d}_alpha{round(alpha * 100):03d}.npz"
        if cache.exists() and not args.recompute:
            with np.load(cache) as z:
                d = {k: z[k] for k in z.files}
            assert int(d["class_idx"]) == class_idx
            source = "cache"
        else:
            d = compute_class(class_idx, alpha, device, args.batch_size)
            d["class_idx"] = np.asarray(class_idx)
            d["alpha"] = np.asarray(alpha)
            np.savez_compressed(cache, **d)
            source = "computed"
        n = len(d["seeds"])
        assert np.all(d["white_count"] + d["black_count"] <= d["actual_count"])
        assert np.all(d["intersection_count"] <= np.minimum(d["actual_count"], d["predicted_count"]))
        check = cross_check_legacy(class_idx, d, alpha)
        frame = pd.DataFrame({"class_idx": class_idx, "seed": d["seeds"], **{k: d[k] for k in
                              ("actual_count", "white_count", "black_count", "predicted_count", "intersection_count")}})
        frame["composition"] = composition(frame.white_count.to_numpy(), frame.black_count.to_numpy(), ratio)
        chunks.append(frame)
        audit_classes.append({"class_idx": class_idx, "n_samples": n, "source": source, "cache": str(cache),
                              "sampler_config": str(d.get("config_source", "unknown")), "legacy_cross_check": check})
        print(f"[class {class_idx:03d}] {source} n={n} elapsed={float(d['elapsed_seconds']):.1f}s check={check}", flush=True)

    samples = pd.concat(chunks, ignore_index=True)
    res = aggregate(samples)
    population = samples.composition.value_counts().to_dict()

    res.to_csv(OUT / f"{STEM}.csv", index=False)
    samples.to_csv(DATA_DIR / f"{STEM}_per_sample.csv.gz", index=False)
    write_markdown(res, OUT / f"{STEM}.md", alpha, ratio, len(classes))
    write_latex(res, OUT / f"{STEM}.tex")
    table_figure(res, OUT / STEM, alpha, ratio, len(classes))
    legacy_ok = {
        "ris_mask_prediction_raw": {
            "compared": sum("ris_mask_prediction_raw" in a["legacy_cross_check"] for a in audit_classes),
            "all_equal": sum(all(v for k, v in a["legacy_cross_check"]["ris_mask_prediction_raw"].items() if k.endswith("_equal"))
                             for a in audit_classes if "ris_mask_prediction_raw" in a["legacy_cross_check"])},
        "cfg_weight_signed_ris_balance_raw": {
            "compared": sum("cfg_weight_signed_ris_balance_raw" in a["legacy_cross_check"] for a in audit_classes),
            "all_equal": sum(all(a["legacy_cross_check"]["cfg_weight_signed_ris_balance_raw"].values())
                             for a in audit_classes if "cfg_weight_signed_ris_balance_raw" in a["legacy_cross_check"])}}
    audit = {"data_root": str(DATA_ROOT), "required_weights": list(REQUIRED_WEIGHTS), "classes": classes,
             "n_classes": len(classes), "n_samples": int(len(samples)), "alpha": alpha,
             "saturation_mask": "all RGB |value| > alpha (actual w=1 image; predicted image thresholded identically)",
             "predictor": "full analytic ODE: mu + U diag(sqrt(lambda/(lambda+sigma_max^2))) U^T (sigma_max z - mu)",
             "minority_to_majority_threshold": ratio,
             "one_color": f"max(W,B)>0 and min(W,B)/max(W,B)<{ratio:g}", "coexistence": f"max(W,B)>0 and min(W,B)/max(W,B)>={ratio:g}",
             "white": "all RGB > alpha", "black": "all RGB < -alpha",
             "cohorts": {c: (None if v is None else f"actual_count >= ceil({v}*4096) = {math.ceil(v * N_PIXELS)}") for c, v in COHORTS},
             "aggregation": {"pooled": "sum intersection / sum denominator over cohort pixels",
                             "sample_mean": "mean of per-sample ratios; zero denominators excluded independently per metric"},
             "composition_population": population, "legacy_cross_check_summary": legacy_ok, "classes_detail": audit_classes}
    (OUT / f"{STEM}.json").write_text(json.dumps(audit, indent=2) + "\n")
    pd.set_option("display.width", 200)
    print(res[["cohort", "composition", "n_samples", "pooled_precision", "pooled_recall", "sample_mean_precision",
               "sample_mean_recall", "sample_mean_precision_n", "sample_mean_recall_n"]].to_string(index=False))
    print("composition population:", population)
    print("legacy cross-check:", json.dumps(legacy_ok))
    print(OUT / f"{STEM}.png")


if __name__ == "__main__":
    main()

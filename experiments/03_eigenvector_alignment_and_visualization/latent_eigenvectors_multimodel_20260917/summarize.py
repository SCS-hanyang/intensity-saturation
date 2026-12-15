#!/usr/bin/env python3
"""Cross-model comparison: latent-space DC (brightness) energy of top-5 eigenvectors + overview figure."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

ROOT = Path("/path/to/workspace/latent_eigenvectors_multimodel_20260917")
RES = ROOT / "results"
BASES = {
    "FLUX.1-dev": RES / "flux/basis_0-4.pt",
    "SD3.5-medium": RES / "sd3.5/basis_0-4.pt",
    "SDXL-base": RES / "sdxl/basis_0-4.pt",
    "SD2-base": RES / "sd2-base/basis_0-4.pt",
    "SD2.1-base (ref)": Path("/path/to/outputs/sd21_uncond_stats_adaptive/basis_0-4.pt"),
    "EDM2-S (ref)": Path("/path/to/workspace/Linear_CFG/edm2/edm2-img512-s-uncond/basis_0-4.pt"),
    "EDM2-XXL (ref)": Path("/path/to/workspace/Linear_CFG/edm2-xxl/uncond_stats/basis_0-4.pt"),
    "DiT-XL/2 (ref)": Path("/path/to/workspace/Linear_CFG/dit-xl2/uncond_stats/basis_0-4.pt"),
}
IMG_DIRS = {"FLUX.1-dev": "flux", "SD3.5-medium": "sd3.5", "SDXL-base": "sdxl", "SD2-base": "sd2-base", "SD2.1-base (ref)": "sd2.1-base(ref)"}


def dc_fraction(u, shape):
    c, h, w = shape
    uu = u.T.reshape(-1, c, h, w)
    return (uu.mean((2, 3)) ** 2).sum(1) * h * w


def lowfreq_fraction(u, shape, cut=4):
    """Energy fraction in the lowest cut x cut spatial DFT frequencies (per channel), incl. DC."""
    c, h, w = shape
    uu = u.T.reshape(-1, c, h, w)
    f = torch.fft.fft2(uu, norm="ortho")
    f = torch.fft.fftshift(f, dim=(-2, -1))
    ch, cw = h // 2, w // 2
    lo = f[..., ch - cut // 2: ch + (cut + 1) // 2, cw - cut // 2: cw + (cut + 1) // 2]
    return lo.abs().square().sum((1, 2, 3)) / f.abs().square().sum((1, 2, 3))


rows = []
for name, path in BASES.items():
    if not path.exists():
        print("missing", name, path); continue
    d = torch.load(path, map_location="cpu", weights_only=False)
    u = d["U"].float(); vals = d["eigenvalues"].float()
    if "latent_shape" in d: shape = tuple(d["latent_shape"])
    elif "img_channels" in d: shape = (d["img_channels"], d["img_resolution"], d["img_resolution"])
    elif "source_metadata" in d and "latent_shape" in d["source_metadata"]: shape = tuple(d["source_metadata"]["latent_shape"])
    else: shape = (4, int((u.shape[0] // 4) ** 0.5), int((u.shape[0] // 4) ** 0.5))
    n = d.get("num_samples") or d.get("source_metadata", {}).get("sample_count") or d.get("source_statistics", {}).get("n_samples")
    dc = dc_fraction(u, shape); lf = lowfreq_fraction(u, shape)
    img = None
    if name in IMG_DIRS and (RES / IMG_DIRS[name] / "brightness_metrics.json").exists():
        img = json.loads((RES / IMG_DIRS[name] / "brightness_metrics.json").read_text())["pcs"]
    rows.append(dict(model=name, num_samples=n, latent_shape=list(shape), eigenvalues=vals.tolist(),
                     latent_dc_fraction=dc.tolist(), latent_lowfreq4x4_fraction=lf.tolist(),
                     image_per_channel_dc_fraction=[m["per_channel_dc_fraction"] for m in img] if img else None,
                     image_gray_dc_fraction=[m["gray_dc_fraction"] for m in img] if img else None,
                     image_mean_gray_minus2_to_plus2=[[m["mean_gray_at"][0], m["mean_gray_at"][-1]] for m in img] if img else None))
(RES / "comparison.json").write_text(json.dumps(rows, indent=2))

# markdown table
lines = ["| model | N | latent | PC | λ | latent DC frac | latent low-freq(4x4) frac | image per-ch DC frac | image gray frac | mean gray −2SD→+2SD |", "|---|---|---|---|---|---|---|---|---|---|"]
for r in rows:
    for i in range(5):
        img_dc = f"{r['image_per_channel_dc_fraction'][i]:.2f}" if r["image_per_channel_dc_fraction"] else "-"
        img_g = f"{r['image_gray_dc_fraction'][i]:.2f}" if r["image_gray_dc_fraction"] else "-"
        mg = "%.2f→%.2f" % tuple(r["image_mean_gray_minus2_to_plus2"][i]) if r["image_mean_gray_minus2_to_plus2"] else "-"
        lines.append(f"| {r['model'] if i==0 else ''} | {r['num_samples'] if i==0 else ''} | {'x'.join(map(str,r['latent_shape'])) if i==0 else ''} | PC{i+1} | {r['eigenvalues'][i]:.1f} | {r['latent_dc_fraction'][i]:.2f} | {r['latent_lowfreq4x4_fraction'][i]:.2f} | {img_dc} | {img_g} | {mg} |")
(RES / "comparison_table.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))

# overview figure: for each model with images, show PC1..PC5 at -2SD and +2SD around the mean
avail = [(n, IMG_DIRS[n]) for n in IMG_DIRS if (RES / IMG_DIRS[n] / "images/pc1_centered_-2.png").exists()]
if avail:
    fig, axes = plt.subplots(len(avail) * 2, 5, figsize=(5 * 2.4 + 1.5, len(avail) * 2 * 2.4 + 1), squeeze=False)
    for mi, (name, d) in enumerate(avail):
        for pc in range(5):
            for si, a in enumerate((-2, 2)):
                ax = axes[mi * 2 + si, pc]
                ax.imshow(Image.open(RES / d / f"images/pc{pc+1}_centered_{a:+d}.png").resize((256, 256)), interpolation="none")
                ax.set(xticks=[], yticks=[])
                for s in ax.spines.values(): s.set_visible(False)
                if mi == 0 and si == 0: ax.set_title(f"PC{pc+1}", fontsize=14)
                if pc == 0: ax.set_ylabel(f"{name}\n{a:+d} SD", fontsize=11)
    fig.suptitle("Mean-centered traversal μ ± 2√λₖ uₖ decoded by each model's VAE", fontsize=16)
    fig.subplots_adjust(left=0.1, right=0.99, bottom=0.01, top=0.94, wspace=0.03, hspace=0.04)
    fig.savefig(RES / "overview_mean_centered_pm2sd.png", dpi=110, facecolor="white")
    print("overview written")

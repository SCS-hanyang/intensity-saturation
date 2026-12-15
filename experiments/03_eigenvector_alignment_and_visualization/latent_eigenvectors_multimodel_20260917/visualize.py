#!/usr/bin/env python3
"""Decode top-k latent eigenvectors through each model's VAE and quantify brightness alignment."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

VAE_SPECS = {
    "sd2-base": dict(repo="sd2-community/stable-diffusion-2-base", kwargs={}),
    "sdxl": dict(repo="stabilityai/stable-diffusion-xl-base-1.0", kwargs=dict(variant="fp16")),
    "flux": dict(repo="black-forest-labs/FLUX.1-dev", kwargs={}),
    "sd2.1-base(ref)": dict(repo="sd2-community/stable-diffusion-2-1-base", kwargs={}),
    "sd3.5": dict(repo="stabilityai/stable-diffusion-3.5-medium", kwargs={}),
}
TITLES = {"sd2-base": "SD2-base (512px)", "sdxl": "SDXL-base-1.0 (1024px)", "flux": "FLUX.1-dev (1024px)",
          "sd2.1-base(ref)": "SD2.1-base (ref, 20k samples)", "sd3.5": "SD3.5-medium (1024px)"}


def load_vae(model, device):
    from diffusers import AutoencoderKL
    spec = VAE_SPECS[model]
    vae = AutoencoderKL.from_pretrained(spec["repo"], subfolder="vae", torch_dtype=torch.float32, **spec["kwargs"]).eval().to(device)
    scale = float(vae.config.scaling_factor)
    shift = float(getattr(vae.config, "shift_factor", None) or 0.0)
    return vae, scale, shift


def to_img(dec):
    return (dec[0].float().cpu() / 2 + 0.5).clamp(0, 1).permute(1, 2, 0).numpy()


def grid(images, coeffs, values, title, sub, formula, path):
    k = len(images)
    fig, axes = plt.subplots(k, len(coeffs), figsize=(2.6 * len(coeffs) + 1.4, 2.6 * k + 1.6), squeeze=False)
    for i in range(k):
        for j, a in enumerate(coeffs):
            ax = axes[i, j]
            ax.imshow(images[i][j], interpolation="none")
            ax.set(xticks=[], yticks=[])
            for s in ax.spines.values():
                s.set_visible(False)
            if i == 0:
                ax.set_title("Mean latent" if a == 0 else f"{a:+g} SD", fontsize=14, pad=8)
            if j == 0:
                ax.set_ylabel(f"PC{i+1}\nλ = {values[i]:.1f}", fontsize=12, labelpad=10)
    fig.suptitle(f"{title}\n{sub}", fontsize=17, y=0.99)
    fig.text(0.5, 0.02, formula, ha="center", fontsize=11)
    fig.subplots_adjust(left=0.12, right=0.99, bottom=0.06, top=0.9, wspace=0.03, hspace=0.05)
    fig.savefig(path, dpi=130, facecolor="white")
    plt.close(fig)


def channel_heatmaps(u, shape, values, title, path):
    c, h, w = shape
    k = u.shape[1]
    uu = u.T.reshape(k, c, h, w).numpy()
    fig, axes = plt.subplots(k, c, figsize=(1.6 * c + 1.2, 1.6 * k + 1.2), squeeze=False)
    for i in range(k):
        vmax = np.abs(uu[i]).max()
        for j in range(c):
            ax = axes[i, j]
            ax.imshow(uu[i, j], cmap="RdBu_r", vmin=-vmax, vmax=vmax, interpolation="none")
            ax.set(xticks=[], yticks=[])
            if i == 0:
                ax.set_title(f"ch{j}", fontsize=10)
            if j == 0:
                ax.set_ylabel(f"PC{i+1}\nλ={values[i]:.0f}", fontsize=10)
    fig.suptitle(f"{title}: eigenvectors in latent space (per channel, shared color scale per row)", fontsize=12)
    fig.subplots_adjust(left=0.08, right=0.99, bottom=0.02, top=0.88, wspace=0.05, hspace=0.08)
    fig.savefig(path, dpi=120, facecolor="white")
    plt.close(fig)


def delta_figure(deltas, values, title, path):
    """Row per PC: (a) decoded change dec(+2SD)-dec(-2SD), shared symmetric scale; (b) same with per-channel
    mean removed (spatial residual); (c) luminance-removed chromatic part. All shown as 0.5 + delta/(2*vmax)."""
    k = len(deltas)
    vmax = max(np.abs(d).max() for d in deltas)
    fig, axes = plt.subplots(k, 3, figsize=(3 * 2.8 + 1.4, 2.8 * k + 1.4), squeeze=False)
    for i, d in enumerate(deltas):
        resid = d - d.mean((0, 1), keepdims=True)
        chroma = d - d.mean(2, keepdims=True)
        for j, (im, name) in enumerate(((d, "Δ = dec(+2SD) − dec(−2SD)"), (resid, "Δ − per-channel mean (spatial part)"), (chroma, "Δ − luminance (chromatic part)"))):
            ax = axes[i, j]
            ax.imshow(np.clip(0.5 + im / (2 * vmax), 0, 1), interpolation="none")
            ax.set(xticks=[], yticks=[])
            for sp in ax.spines.values():
                sp.set_visible(False)
            if i == 0:
                ax.set_title(name, fontsize=11)
            if j == 0:
                ax.set_ylabel(f"PC{i+1}\nλ = {values[i]:.1f}", fontsize=12)
    fig.suptitle(f"{title}: decomposition of the decoded PC change (common scale, mid-gray = 0)", fontsize=13)
    fig.subplots_adjust(left=0.1, right=0.99, bottom=0.02, top=0.92, wspace=0.04, hspace=0.06)
    fig.savefig(path, dpi=120, facecolor="white")
    plt.close(fig)


def image_dc_fraction(delta: np.ndarray) -> dict:
    """delta: (H,W,3) decoded difference. Fraction of energy in (a) per-channel constant, (b) luminance-uniform gray shift."""
    hw = delta.shape[0] * delta.shape[1]
    total = float((delta ** 2).sum()) + 1e-12
    per_ch = delta.mean((0, 1))
    dc = float((per_ch ** 2).sum() * hw)
    gray = float(delta.mean() ** 2 * hw * 3)
    return dict(per_channel_dc_fraction=dc / total, gray_dc_fraction=gray / total, mean_rgb_shift=per_ch.tolist(),
                spatial_nonuniform_fraction=1 - dc / total, chromatic_uniform_fraction=(dc - gray) / total,
                gray_shift=float(delta.mean()))


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--basis", default=None)
    p.add_argument("--outdir", default="/path/to/workspace/latent_eigenvectors_multimodel_20260917/results")
    args = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.outdir) / args.model
    out.mkdir(parents=True, exist_ok=True)
    (out / "images").mkdir(exist_ok=True)
    basis = args.basis or out / "basis_0-4.pt"
    pay = torch.load(basis, map_location="cpu", weights_only=False)
    u, mu, vals = pay["U"].float(), pay["mean"].float().reshape(-1), pay["eigenvalues"].float()
    shape = tuple(pay.get("latent_shape") or (4, int((mu.numel() // 4) ** 0.5), int((mu.numel() // 4) ** 0.5)))
    k = u.shape[1]
    vae, scale, shift = load_vae(args.model, device)
    title = TITLES.get(args.model, args.model)
    print(f"[{args.model}] basis {basis}, shape {shape}, scale {scale}, shift {shift}", flush=True)

    def decode(z):
        raw = z.reshape(1, *shape).to(device) / scale + shift
        dec = vae.decode(raw, return_dict=False)[0]
        assert torch.isfinite(dec).all()
        return to_img(dec)

    metrics = dict(model=args.model, eigenvalues=vals.tolist(), latent_shape=list(shape), pcs=[])
    coeffs_c = [-2, -1, 0, 1, 2]
    coeffs_i = [-2, -1, 1, 2]
    imgs_c, imgs_i, deltas = [], [], []
    mean_img = decode(mu)
    Image.fromarray((mean_img * 255).round().astype(np.uint8)).save(out / "images/mean_latent.png")
    for i in range(k):
        row_c, row_i = [], []
        for a in coeffs_c:
            im = mean_img if a == 0 else decode(mu + a * vals[i].sqrt() * u[:, i])
            row_c.append(im)
            Image.fromarray((im * 255).round().astype(np.uint8)).save(out / f"images/pc{i+1}_centered_{a:+d}.png")
        for a in coeffs_i:
            im = decode(a * vals[i].sqrt() * u[:, i])
            row_i.append(im)
            Image.fromarray((im * 255).round().astype(np.uint8)).save(out / f"images/pc{i+1}_isolated_{a:+d}.png")
        imgs_c.append(row_c); imgs_i.append(row_i)
        delta = row_c[-1] - row_c[0]  # +2SD minus -2SD around mean
        deltas.append(delta)
        m = image_dc_fraction(delta)
        m.update(pc=i + 1, eigenvalue=float(vals[i]),
                 mean_gray_at=[float(im.mean()) for im in row_c],
                 latent_dc_fraction=float((u[:, i].reshape(shape).mean((1, 2)) ** 2).sum() * shape[1] * shape[2]))
        metrics["pcs"].append(m)
        print(f"[{args.model}] PC{i+1}: latent DC frac {m['latent_dc_fraction']:.3f}, image per-ch DC frac {m['per_channel_dc_fraction']:.3f}, "
              f"gray frac {m['gray_dc_fraction']:.3f}, mean gray -2SD..+2SD {[round(v,3) for v in m['mean_gray_at']]}", flush=True)
    sub_c = "Mean-centered traversal"
    f_c = f"VAE((μ + a·√λₖ·uₖ)/{scale}" + (f" + {shift})" if shift else ")") + "  — stored eigenvector signs, clip(x/2+0.5), no per-image normalization"
    grid(imgs_c, coeffs_c, vals.tolist(), title, sub_c, f_c, out / "mean_centered_traversal.png")
    f_i = f"VAE((a·√λₖ·uₖ)/{scale}" + (f" + {shift})" if shift else ")")
    grid(imgs_i, coeffs_i, vals.tolist(), title, "Isolated latent components", f_i, out / "isolated_components.png")
    channel_heatmaps(u, shape, vals.tolist(), title, out / "latent_channel_heatmaps.png")
    delta_figure(deltas, vals.tolist(), title, out / "decoded_delta_decomposition.png")
    (out / "brightness_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"[{args.model}] figures written to {out}", flush=True)


if __name__ == "__main__":
    main()

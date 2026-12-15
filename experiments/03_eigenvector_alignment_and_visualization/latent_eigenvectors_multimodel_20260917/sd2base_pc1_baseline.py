#!/usr/bin/env python3
"""Baseline for the PC1-tail experiment: 66 random seeds (drawn from seeds >= 10000 so they are disjoint from
the 10k pool), same prompt / CFG / steps, plus a comparison figure against the |z|>3 tail samples."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw

ROOT = Path("/path/to/workspace/latent_eigenvectors_multimodel_20260917/sd2base_pc1_tail_poodle")
S = json.loads((ROOT / "summary.json").read_text())
N = len(S["selected"]); shape = (4, 64, 64)
u1 = torch.load(S["basis"], map_location="cpu", weights_only=False)["U"][:, 0].float()
out = ROOT / "baseline_random"; (out / "images").mkdir(parents=True, exist_ok=True)

rng = np.random.default_rng(2026)
seeds = sorted(int(s) for s in rng.choice(np.arange(10_000, 1_000_000), size=N, replace=False))
def noise(s): return torch.randn(1, *shape, generator=torch.Generator(device="cpu").manual_seed(s))
zs = {s: float(noise(s).reshape(-1) @ u1) for s in seeds}
print(f"random seeds: {N}, z mean {np.mean(list(zs.values())):.3f} std {np.std(list(zs.values())):.3f} max|z| {max(abs(v) for v in zs.values()):.2f}", flush=True)

from diffusers import StableDiffusionPipeline
pipe = StableDiffusionPipeline.from_pretrained(S["model"], torch_dtype=torch.float16, safety_checker=None, requires_safety_checker=False).to("cuda")
pipe.set_progress_bar_config(disable=True)
records, tiles = [], []
B = 8
for i in range(0, N, B):
    batch = seeds[i:i + B]
    lat = torch.cat([noise(s) for s in batch]).to("cuda", torch.float16)
    with torch.no_grad():
        imgs = pipe(prompt=[S["prompt"]] * len(batch), latents=lat, num_inference_steps=S["steps"], guidance_scale=S["cfg"]).images
    for s, im in zip(batch, imgs):
        im.save(out / f"images/seed{s:06d}_z{zs[s]:+.2f}.png")
        gray = sum(im.convert("L").getdata()) / (im.width * im.height) / 255
        records.append(dict(seed=s, z=zs[s], mean_gray=gray))
        t = im.resize((256, 256)); ImageDraw.Draw(t).text((5, 5), f"seed {s}  z={zs[s]:+.2f}", fill=(255, 0, 0)); tiles.append(t)
    print(f"generated {i+len(batch)}/{N}", flush=True)
cols = 8; rows = (N + cols - 1) // cols
sheet = Image.new("RGB", (cols * 256, rows * 256), "white")
for k, t in enumerate(tiles): sheet.paste(t, ((k % cols) * 256, (k // cols) * 256))
sheet.save(out / "contact_sheet_random.png")
(out / "summary.json").write_text(json.dumps(dict(num=N, seed_sampling="numpy default_rng(2026), uniform over [10000, 1e6), disjoint from the 10k pool",
                                                   prompt=S["prompt"], cfg=S["cfg"], steps=S["steps"], model=S["model"], selected=records), indent=2))

# ---- comparison figure ----
tail = S["selected"]
neg = [d for d in tail if d["z"] < 0]; pos = [d for d in tail if d["z"] > 0]
groups = [("PC1 tail  z < −3\n(n=%d)" % len(neg), neg), ("random seeds\n(n=%d)" % N, records), ("PC1 tail  z > +3\n(n=%d)" % len(pos), pos)]
fig = plt.figure(figsize=(22, 13))
gs = fig.add_gridspec(2, 3, height_ratios=[1.15, 1], hspace=0.12, wspace=0.08)
# top: 3 image mosaics (6x3 tiles each, 18 samples per group, spread over the group sorted by z)
for j, (name, recs) in enumerate(groups):
    ax = fig.add_subplot(gs[0, j])
    recs_sorted = sorted(recs, key=lambda d: d["z"])
    idx = np.linspace(0, len(recs_sorted) - 1, min(18, len(recs_sorted))).round().astype(int)
    mosaic = Image.new("RGB", (6 * 128, 3 * 128), "white")
    for k, ii in enumerate(idx):
        d = recs_sorted[ii]
        f = (ROOT / "images" / f"seed{d['seed']:05d}_z{d['z']:+.2f}.png") if recs is not records else (out / "images" / f"seed{d['seed']:06d}_z{d['z']:+.2f}.png")
        mosaic.paste(Image.open(f).resize((128, 128)), ((k % 6) * 128, (k // 6) * 128))
    ax.imshow(mosaic); ax.set(xticks=[], yticks=[]); ax.set_title(name.replace("\n", " "), fontsize=15)
    ax.set_xlabel(f"mean gray = {np.mean([d['mean_gray'] for d in recs]):.3f} ± {np.std([d['mean_gray'] for d in recs]):.3f}", fontsize=13)
# bottom-left: scatter z vs mean gray
ax = fig.add_subplot(gs[1, 0:2])
ax.scatter([d["z"] for d in records], [d["mean_gray"] for d in records], c="gray", label="random seeds", s=40)
ax.scatter([d["z"] for d in neg], [d["mean_gray"] for d in neg], c="tab:blue", label="tail z<−3", s=40)
ax.scatter([d["z"] for d in pos], [d["mean_gray"] for d in pos], c="tab:orange", label="tail z>+3", s=40)
ax.axvline(-3, ls="--", c="k", lw=0.8); ax.axvline(3, ls="--", c="k", lw=0.8)
ax.set_xlabel("z = ⟨initial noise, u₁⟩  (PC1 coordinate of the initial noise)", fontsize=13); ax.set_ylabel("mean gray of generated image", fontsize=13)
ax.set_title(f'SD2-base, prompt "{S["prompt"]}", CFG {S["cfg"]}, {S["steps"]} steps', fontsize=14); ax.legend(fontsize=12); ax.grid(alpha=0.3)
# bottom-right: box plot
ax = fig.add_subplot(gs[1, 2])
data = [[d["mean_gray"] for d in neg], [d["mean_gray"] for d in records], [d["mean_gray"] for d in pos]]
ax.boxplot(data, tick_labels=["z<−3", "random", "z>+3"], widths=0.5)
for k, vals in enumerate(data):
    ax.scatter(np.full(len(vals), k + 1) + np.random.default_rng(0).uniform(-0.12, 0.12, len(vals)), vals, s=12, c=["tab:blue", "gray", "tab:orange"][k], alpha=0.7)
ax.set_ylabel("mean gray", fontsize=13); ax.set_title("Image brightness by group", fontsize=14); ax.grid(alpha=0.3, axis="y")
fig.suptitle("Initial-noise PC1 coordinate vs. generated brightness (SD2-base)", fontsize=18, y=0.98)
fig.savefig(ROOT / "comparison_tail_vs_random.png", dpi=110, facecolor="white", bbox_inches="tight")
print("mean gray: z<-3 %.3f | random %.3f | z>+3 %.3f" % tuple(np.mean(v) for v in data), flush=True)
print("done", flush=True)

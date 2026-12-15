#!/usr/bin/env python3
"""Generalized PC1-tail experiment (SDXL / SD2-base): 10k initial noises -> z=<eps,u1>; generate |z|>3 tail and
an equal-size random-seed baseline with the same prompt/CFG; write contact sheets + 3-group comparison figure."""
from __future__ import annotations
import argparse, json, time
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw

SPECS = {
    "sdxl": dict(repo="stabilityai/stable-diffusion-xl-base-1.0", kwargs=dict(variant="fp16"), res=1024, steps=30, batch=4, title="SDXL-base-1.0"),
    "sd2-base": dict(repo="sd2-community/stable-diffusion-2-base", kwargs=dict(safety_checker=None, requires_safety_checker=False), res=512, steps=50, batch=8, title="SD2-base"),
}
p = argparse.ArgumentParser()
p.add_argument("--model", choices=sorted(SPECS), required=True)
p.add_argument("--num_noise", type=int, default=10_000)
p.add_argument("--threshold", type=float, default=3.0)
p.add_argument("--cfg", type=float, default=7.5)
p.add_argument("--prompt", default="a poodle with very dark background")
p.add_argument("--steps", type=int, default=None)
args = p.parse_args()
spec = SPECS[args.model]; steps = args.steps or spec["steps"]
ROOT = Path('/path/to/workspace/latent_eigenvectors_multimodel_20260917/pc1_tail_experiment.py').parent
basis_path = ROOT / "results" / args.model / "basis_0-4.pt"
out = ROOT / f"{args.model}_pc1_tail_poodle"
(out / "images").mkdir(parents=True, exist_ok=True); (out / "baseline_random" / "images").mkdir(parents=True, exist_ok=True)
pay = torch.load(basis_path, map_location="cpu", weights_only=False)
u1 = pay["U"][:, 0].float(); shape = tuple(pay["latent_shape"]); lam1 = float(pay["eigenvalues"][0])
assert abs(u1.norm() - 1) < 1e-4

def noise(s): return torch.randn(1, *shape, generator=torch.Generator(device="cpu").manual_seed(s))
def z_of(s): return float(noise(s).reshape(-1) @ u1)

# ---- 1) projection of the 10k pool ----
t0 = time.time()
zs = torch.tensor([z_of(s) for s in range(args.num_noise)])
sel = torch.nonzero(zs.abs() > args.threshold).flatten().tolist()
neg_seeds = [s for s in sel if zs[s] < 0]; pos_seeds = [s for s in sel if zs[s] > 0]
print(f"[{args.model}] projected {args.num_noise} noises in {time.time()-t0:.1f}s; z std {zs.std():.4f}; |z|>{args.threshold}: {len(sel)} (neg {len(neg_seeds)}, pos {len(pos_seeds)}); expected ~{args.num_noise*0.0027:.0f}", flush=True)
torch.save(zs, out / "pc1_projections.pt")
g = torch.Generator(device="cpu").manual_seed(0)
z_single = torch.stack([torch.randn(u1.numel(), generator=g) @ u1 for _ in range(args.num_noise)])
reference = dict(single_stream_std=float(z_single.std()), single_stream_count=int((z_single.abs() > args.threshold).sum()),
                 note="per-seed generators (seed=index) vs one continuous RNG stream")
# random baseline seeds, disjoint from the pool
rng = np.random.default_rng(2026)
rand_seeds = sorted(int(s) for s in rng.choice(np.arange(args.num_noise, 1_000_000), size=len(sel), replace=False))

# ---- 2) generation ----
if args.model == "sdxl":
    from diffusers import StableDiffusionXLPipeline as Pipe
else:
    from diffusers import StableDiffusionPipeline as Pipe
pipe = Pipe.from_pretrained(spec["repo"], torch_dtype=torch.float16, **spec["kwargs"]).to("cuda")
pipe.set_progress_bar_config(disable=True)

def generate(seeds, img_dir, tag):
    recs, tiles = [], []
    seeds = sorted(seeds, key=z_of)
    for i in range(0, len(seeds), spec["batch"]):
        batch = seeds[i:i + spec["batch"]]
        lat = torch.cat([noise(s) for s in batch]).to("cuda", torch.float16)
        with torch.no_grad():
            imgs = pipe(prompt=[args.prompt] * len(batch), latents=lat, height=spec["res"], width=spec["res"],
                        num_inference_steps=steps, guidance_scale=args.cfg).images
        for s, im in zip(batch, imgs):
            z = z_of(s); im.save(img_dir / f"seed{s:06d}_z{z:+.2f}.png")
            gray = sum(im.convert("L").getdata()) / (im.width * im.height) / 255
            recs.append(dict(seed=s, z=z, mean_gray=gray))
            t = im.resize((256, 256)); ImageDraw.Draw(t).text((5, 5), f"seed {s}  z={z:+.2f}", fill=(255, 0, 0)); tiles.append(t)
        print(f"[{args.model}] {tag}: {i+len(batch)}/{len(seeds)}", flush=True)
    cols = 8; rows = (len(tiles) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * 256, rows * 256), "white")
    for k, t in enumerate(tiles): sheet.paste(t, ((k % cols) * 256, (k // cols) * 256))
    return recs, sheet

tail_recs, sheet = generate(sel, out / "images", "tail")
sheet.save(out / "contact_sheet_sorted_by_z.png")
rand_recs, sheet = generate(rand_seeds, out / "baseline_random" / "images", "random")
sheet.save(out / "baseline_random" / "contact_sheet_random.png")
common = dict(model=spec["repo"], prompt=args.prompt, cfg=args.cfg, steps=steps, res=spec["res"], basis=str(basis_path), eigenvalue_pc1=lam1, latent_shape=list(shape))
(out / "summary.json").write_text(json.dumps(dict(num_noise=args.num_noise, threshold=args.threshold, count=len(sel), count_pos=len(pos_seeds), count_neg=len(neg_seeds),
                                                  z_mean=float(zs.mean()), z_std=float(zs.std()), reference=reference, selected=tail_recs, **common), indent=2))
(out / "baseline_random" / "summary.json").write_text(json.dumps(dict(num=len(rand_seeds), seed_sampling=f"numpy default_rng(2026), uniform over [{args.num_noise}, 1e6), disjoint from the pool",
                                                                        selected=rand_recs, **common), indent=2))

# ---- 3) comparison figure ----
neg = [d for d in tail_recs if d["z"] < 0]; pos = [d for d in tail_recs if d["z"] > 0]
groups = [(f"PC1 tail  z < −{args.threshold:g} (n={len(neg)})", neg, out / "images"), (f"random seeds (n={len(rand_recs)})", rand_recs, out / "baseline_random" / "images"),
          (f"PC1 tail  z > +{args.threshold:g} (n={len(pos)})", pos, out / "images")]
fig = plt.figure(figsize=(22, 13))
gs = fig.add_gridspec(2, 3, height_ratios=[1.15, 1], hspace=0.12, wspace=0.08)
for j, (name, recs, d) in enumerate(groups):
    ax = fig.add_subplot(gs[0, j])
    rs = sorted(recs, key=lambda r: r["z"])
    idx = np.linspace(0, len(rs) - 1, min(18, len(rs))).round().astype(int) if rs else []
    mosaic = Image.new("RGB", (6 * 128, 3 * 128), "white")
    for k, ii in enumerate(idx):
        r = rs[ii]; mosaic.paste(Image.open(d / f"seed{r['seed']:06d}_z{r['z']:+.2f}.png").resize((128, 128)), ((k % 6) * 128, (k // 6) * 128))
    ax.imshow(mosaic); ax.set(xticks=[], yticks=[]); ax.set_title(name, fontsize=15)
    if recs: ax.set_xlabel(f"mean gray = {np.mean([r['mean_gray'] for r in recs]):.3f} ± {np.std([r['mean_gray'] for r in recs]):.3f}", fontsize=13)
ax = fig.add_subplot(gs[1, 0:2])
for recs, c, lab in ((rand_recs, "gray", "random seeds"), (neg, "tab:blue", f"tail z<−{args.threshold:g}"), (pos, "tab:orange", f"tail z>+{args.threshold:g}")):
    ax.scatter([r["z"] for r in recs], [r["mean_gray"] for r in recs], c=c, label=lab, s=40)
ax.axvline(-args.threshold, ls="--", c="k", lw=0.8); ax.axvline(args.threshold, ls="--", c="k", lw=0.8)
ax.set_xlabel("z = ⟨initial noise, u₁⟩  (PC1 coordinate of the initial noise)", fontsize=13); ax.set_ylabel("mean gray of generated image", fontsize=13)
ax.set_title(f'{spec["title"]}, prompt "{args.prompt}", CFG {args.cfg}, {steps} steps, {spec["res"]}px', fontsize=14); ax.legend(fontsize=12); ax.grid(alpha=0.3)
ax = fig.add_subplot(gs[1, 2])
data = [[r["mean_gray"] for r in neg], [r["mean_gray"] for r in rand_recs], [r["mean_gray"] for r in pos]]
ax.boxplot(data, tick_labels=[f"z<−{args.threshold:g}", "random", f"z>+{args.threshold:g}"], widths=0.5)
for k, vals in enumerate(data):
    ax.scatter(np.full(len(vals), k + 1) + np.random.default_rng(0).uniform(-0.12, 0.12, len(vals)), vals, s=12, c=["tab:blue", "gray", "tab:orange"][k], alpha=0.7)
ax.set_ylabel("mean gray", fontsize=13); ax.set_title("Image brightness by group", fontsize=14); ax.grid(alpha=0.3, axis="y")
fig.suptitle(f"Initial-noise PC1 coordinate vs. generated brightness ({spec['title']})", fontsize=18, y=0.98)
fig.savefig(out / "comparison_tail_vs_random.png", dpi=110, facecolor="white", bbox_inches="tight")
print("[%s] mean gray: z<-t %.3f | random %.3f | z>+t %.3f" % (args.model, *[np.mean(v) if v else float('nan') for v in data]), flush=True)
print("done", out, flush=True)

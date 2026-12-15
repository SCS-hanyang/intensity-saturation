#!/usr/bin/env python3
"""Sample 10k initial noises for SD2-base, project onto the top eigenvector (PC1) of the
unconditional clean-latent covariance, select |z| > 3, and generate those with CFG 7.5.

z = <eps, u1> with eps ~ N(0, I) and ||u1|| = 1, so z ~ N(0,1) and P(|z|>3) ~ 0.27%.
Initial noise for seed s is exactly torch.randn(1,4,64,64, generator=cpu_generator(s)),
which is what diffusers' StableDiffusionPipeline(generator=...) would draw (PNDM: init_noise_sigma=1).
"""
from __future__ import annotations
import argparse, json, time
from pathlib import Path
import torch
from PIL import Image, ImageDraw

p = argparse.ArgumentParser()
p.add_argument("--num_noise", type=int, default=10_000)
p.add_argument("--threshold", type=float, default=3.0)
p.add_argument("--cfg", type=float, default=7.5)
p.add_argument("--prompt", default="a poodle with very dark background")
p.add_argument("--steps", type=int, default=50)
p.add_argument("--batch", type=int, default=8)
p.add_argument("--basis", default="/path/to/workspace/latent_eigenvectors_multimodel_20260917/results/sd2-base/basis_0-4.pt")
p.add_argument("--outdir", default="/path/to/workspace/latent_eigenvectors_multimodel_20260917/sd2base_pc1_tail_poodle")
args = p.parse_args()
out = Path(args.outdir); (out / "images").mkdir(parents=True, exist_ok=True)

pay = torch.load(args.basis, map_location="cpu", weights_only=False)
u1 = pay["U"][:, 0].float(); shape = tuple(pay["latent_shape"])
assert abs(u1.norm() - 1) < 1e-4

# 1) sample noises & project
t0 = time.time()
zs = torch.empty(args.num_noise)
for s in range(args.num_noise):
    g = torch.Generator(device="cpu").manual_seed(s)
    eps = torch.randn(1, *shape, generator=g)
    zs[s] = eps.reshape(-1) @ u1
sel = torch.nonzero(zs.abs() > args.threshold).flatten().tolist()
print(f"projected {args.num_noise} noises in {time.time()-t0:.1f}s; z mean {zs.mean():.4f} std {zs.std():.4f}; "
      f"|z|>{args.threshold}: {len(sel)} (pos {int((zs[sel]>0).sum())}, neg {int((zs[sel]<0).sum())}); expected ~{args.num_noise*0.0027:.1f}", flush=True)
torch.save(zs, out / "pc1_projections.pt")
# reference: same count from one continuous RNG stream and from a random unit direction (per-seed generators
# with consecutive seeds show a mild MT19937 artifact along near-constant directions: std ~1.07 instead of 1.00)
g = torch.Generator(device="cpu").manual_seed(0)
z_single = torch.stack([torch.randn(u1.numel(), generator=g) @ u1 for _ in range(args.num_noise)])
r = torch.randn(u1.numel(), generator=torch.Generator(device="cpu").manual_seed(12345)); r /= r.norm()
z_rand = torch.stack([torch.randn(u1.numel(), generator=torch.Generator(device="cpu").manual_seed(s)) @ r for s in range(args.num_noise)])
reference = dict(single_stream_std=float(z_single.std()), single_stream_count=int((z_single.abs() > args.threshold).sum()),
                 random_direction_per_seed_std=float(z_rand.std()), random_direction_per_seed_count=int((z_rand.abs() > args.threshold).sum()),
                 note="per-seed generators (seed=index) vs one continuous stream; PC1 is ~spatially constant so consecutive-seed MT19937 correlations inflate its variance")
print("reference:", reference, flush=True)
summary = dict(num_noise=args.num_noise, threshold=args.threshold, count=len(sel), count_pos=int((zs[sel] > 0).sum()), count_neg=int((zs[sel] < 0).sum()),
               z_mean=float(zs.mean()), z_std=float(zs.std()), eigenvalue_pc1=float(pay["eigenvalues"][0]), basis=args.basis,
               prompt=args.prompt, cfg=args.cfg, steps=args.steps, model="sd2-community/stable-diffusion-2-base",
               selected=[dict(seed=s, z=float(zs[s])) for s in sel], reference=reference)

# 2) generate
from diffusers import StableDiffusionPipeline
pipe = StableDiffusionPipeline.from_pretrained("sd2-community/stable-diffusion-2-base", torch_dtype=torch.float16, safety_checker=None, requires_safety_checker=False).to("cuda")
pipe.set_progress_bar_config(disable=True)
sel_sorted = sorted(sel, key=lambda s: float(zs[s]))
tiles = []
for i in range(0, len(sel_sorted), args.batch):
    seeds = sel_sorted[i:i + args.batch]
    lat = torch.cat([torch.randn(1, *shape, generator=torch.Generator(device="cpu").manual_seed(s)) for s in seeds]).to("cuda", torch.float16)
    with torch.no_grad():
        imgs = pipe(prompt=[args.prompt] * len(seeds), latents=lat, num_inference_steps=args.steps, guidance_scale=args.cfg).images
    for s, im in zip(seeds, imgs):
        z = float(zs[s]); im.save(out / f"images/seed{s:05d}_z{z:+.2f}.png")
        gray = sum(im.convert("L").getdata()) / (im.width * im.height) / 255
        summary["selected"][[d["seed"] for d in summary["selected"]].index(s)]["mean_gray"] = gray
        t = im.resize((256, 256)); ImageDraw.Draw(t).text((5, 5), f"seed {s}  z={z:+.2f}", fill=(255, 0, 0)); tiles.append(t)
    print(f"generated {i+len(seeds)}/{len(sel_sorted)}", flush=True)
cols = 8; rows = (len(tiles) + cols - 1) // cols
sheet = Image.new("RGB", (cols * 256, rows * 256), "white")
for k, t in enumerate(tiles): sheet.paste(t, ((k % cols) * 256, (k // cols) * 256))
sheet.save(out / "contact_sheet_sorted_by_z.png")
(out / "summary.json").write_text(json.dumps(summary, indent=2))
print("done", out, flush=True)

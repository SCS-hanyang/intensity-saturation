#!/usr/bin/env python3
"""FD_DINOv2, HSV saturation, ECA@10 for one 50k run in a single GPU pass.

Protocols identical to the rest of the repo:
  FD_DINOv2 : DINOv2 ViT-L/14 CLS (1024-d), torch bicubic antialias 224, FP32,
              EDM2 img512.pkl reference (model_performance_IS_FD_DINO/evaluate_fd_dino_is.py)
  saturation: mean HSV S per image, averaged over images (metrics_common.saturation_contrast)
  ECA@10    : C(p)=1{all ch>=249 or all ch<=6}; f_i=mean_p C; ECA@10=E[max(f_i-0.10,0)]
              (Linear_CFG/eval_50k_eca_v2/compute_clip_v2.py)
Image order: manifest_50k.csv sorted by index.
"""
import argparse, csv, json, os, socket, sys, time
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, "/path/to/workspace/Linear_CFG/edm2")
import metrics_common as mc

HI, LO, TAU = 249, 6, 0.10

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--batch", type=int, default=32); p.add_argument("--workers", type=int, default=6)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument('--stage', choices=['pilot','full'], required=True)
    a = p.parse_args()
    with (a.run / "manifest_50k.csv").open(newline="") as fh:
        rows = sorted(csv.DictReader(fh), key=lambda r: int(r["index"]))
    assert len(rows)==(5000 if a.stage=='pilot' else 50000)
    if a.limit: rows = rows[: a.limit]
    paths = [str(a.run / r["image"]) for r in rows]
    missing = [q for q in paths if not os.path.isfile(q)]
    if missing: sys.exit(f"{len(missing)} images missing, e.g. {missing[0]}")
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = True
    dev = torch.device("cuda"); t0 = time.time()
    # Local source/checkpoint avoids torch.hub network requests in queued jobs.
    cache = Path('~/.cache/dnnlib/torch_hub')
    dino = mc.DINOv2Detector.__new__(mc.DINOv2Detector)
    dino.resize_mode = 'torch'
    dino.model = torch.hub.load(str(cache/'facebookresearch_dinov2_main'),
                               'dinov2_vitl14', source='local', pretrained=False)
    dino.model.load_state_dict(torch.load(cache/'checkpoints/dinov2_vitl14_pretrain.pth',
                                         map_location='cpu', weights_only=True))
    dino.model.eval().requires_grad_(False)
    acc = mc.FeatureAccumulator(mc.DINOv2Detector.feature_dim, dev)
    sat, fext, fwhite, fblack = [], [], [], []
    n = 0
    with torch.inference_mode():
        for b, imgs in enumerate(mc.make_loader(paths, a.batch, a.workers)):
            x = imgs.to(dev, non_blocking=True)  # NHWC uint8
            acc.add(dino(x.permute(0, 3, 1, 2).contiguous()).float())
            s, _ = mc.saturation_contrast(x); sat.append(s.double().cpu())
            w = (x >= HI).all(-1); k = (x <= LO).all(-1)
            fext.append((w | k).flatten(1).double().mean(1).cpu())
            fwhite.append(w.flatten(1).double().mean(1).cpu()); fblack.append(k.flatten(1).double().mean(1).cpu())
            n += x.shape[0]
            if b % 100 == 0 or n == len(paths):
                print(f"{a.run.name}: {n}/{len(paths)} ({n/max(time.time()-t0,1):.1f} img/s)", flush=True)
    assert n == len(paths)
    sat = torch.cat(sat).numpy(); fext = torch.cat(fext).numpy()
    fwhite = torch.cat(fwhite).numpy(); fblack = torch.cat(fblack).numpy()
    mu, sigma = acc.finalize()
    ref = mc.load_reference_stats(mc.IMG512_REF_URL, verbose=False)["fd_dinov2"]
    fd = mc.frechet_distance(mu, sigma, ref["mu"], ref["sigma"])
    a.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out / f"{a.run.name}_per_image.npz", indices=np.array([int(r["index"]) for r in rows]),
                        saturation=sat, f_ext=fext, f_white=fwhite, f_black=fblack, dino_mu=mu, dino_sigma=sigma)
    res = {"run": str(a.run), "method": a.run.name, "n": int(n), "smoke_only": bool(a.limit), "stage": a.stage, "fd_dinov2": fd,
           "saturation": float(sat.mean()), "saturation_std": float(sat.std(ddof=1)),
           "ECA@10": float(np.maximum(fext - TAU, 0).mean()), "CR@10": float((fext > TAU).mean()),
           "ECA_white@10": float(np.maximum(fwhite - TAU, 0).mean()), "ECA_black@10": float(np.maximum(fblack - TAU, 0).mean()),
           "mean_f_ext": float(fext.mean()),
           "env": {"host": socket.gethostname(), "gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
                   "seconds": round(time.time() - t0, 1)}}
    for k in ("fd_dinov2", "saturation", "ECA@10"):
        if not np.isfinite(res[k]): raise RuntimeError(f"non-finite {k}")
    (a.out / f"{a.run.name}.json").write_text(json.dumps(res, indent=2)); print(json.dumps(res), flush=True)

if __name__ == "__main__": main()

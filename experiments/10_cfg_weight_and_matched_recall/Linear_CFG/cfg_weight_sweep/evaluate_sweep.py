"""FID, precision, recall, FD_DINOv2, ECA@10, saturation for one run of the sweep (20k images).
One GPU pass over the PNGs feeds InceptionV3 (FID, P/R), DINOv2 ViT-L/14 (FD) and the pixel
statistics (ECA@10 clipped-pixel fraction, HSV saturation).  Per-image quantities are saved."""
import argparse, csv, json, os, socket, sys, time
from pathlib import Path
import numpy as np, torch
from common import EDM2, EVAL_RUNS, REAL_INCEPTION, STAGE, indices, image_rel, images_root, run_dir, run_name
sys.path.insert(0, str(EDM2))
import metrics_common as mc

HI, LO, TAU = 249, 6, 0.10

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", type=int, required=True, help=f"index into EVAL_RUNS (0..{len(EVAL_RUNS)-1})")
    p.add_argument("--outroot", default=None); p.add_argument("--limit", type=int, default=None)
    p.add_argument("--batch", type=int, default=64); p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    method, w = EVAL_RUNS[a.task]
    src = images_root(method, w); out = run_dir(method, w)
    if a.outroot: src = Path(a.outroot) / run_name(method, w); out = src
    sel = indices()
    if a.limit: sel = sel[:a.limit]
    paths = [str(src / image_rel(i)) for i in sel]
    missing = [q for q in paths if not os.path.isfile(q)]
    if missing: sys.exit(f"{len(missing)} images missing, e.g. {missing[0]}")
    out.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = True
    dev = torch.device("cuda"); t0 = time.time()
    incep = mc.InceptionV3Detector(verbose=False); dino = mc.DINOv2Detector(resize_mode="torch")
    fi, fd_, sat, fext = [], [], [], []
    with torch.inference_mode():
        for b, imgs in enumerate(mc.make_loader(paths, a.batch, a.workers)):
            x = imgs.to(dev, non_blocking=True)                      # NHWC uint8
            nchw = x.permute(0, 3, 1, 2).contiguous()
            fi.append(incep(nchw).float().cpu()); fd_.append(dino(nchw).float().cpu())
            s, _ = mc.saturation_contrast(x); sat.append(s.double().cpu())
            clipped = (x >= HI).all(-1) | (x <= LO).all(-1)
            fext.append(clipped.flatten(1).double().mean(1).cpu())
            if b % 50 == 0: print(f"{run_name(method, w)}: {min((b+1)*a.batch, len(paths))}/{len(paths)}", flush=True)
    fi = torch.cat(fi); fd_ = torch.cat(fd_); sat = torch.cat(sat).numpy(); fext = torch.cat(fext).numpy()
    del incep, dino; torch.cuda.empty_cache()
    ref = mc.load_reference_stats(mc.IMG512_REF_URL, verbose=False)
    def frechet(f, key):
        f = f.numpy().astype(np.float64); mu = f.mean(0); d = f - mu
        return mc.frechet_distance(mu, d.T @ d / (len(f) - 1), ref[key]["mu"], ref[key]["sigma"])
    fid = frechet(fi, "fid"); fd = frechet(fd_, "fd_dinov2")
    rp = torch.load(REAL_INCEPTION, map_location="cpu"); assert rp["n_images"] == 50000
    real = rp["features"].to(dev, torch.float32); fake = fi.to(dev)
    prec, rec = mc.precision_recall(real, fake, k=3, chunk=512)
    np.savez(out / f"features_{STAGE}.npz", indices=np.asarray(sel), inception=fi.numpy(), dinov2=fd_.numpy(),
             saturation=sat, f_ext=fext)
    res = {"method": method, "weight": w, "run": run_name(method, w), "images_root": str(src), "stage": STAGE,
           "n_images": len(sel), "fid": fid, "precision": prec, "recall": rec, "fd_dinov2": fd,
           "eca10": float(np.maximum(fext - TAU, 0).mean()), "cr10": float((fext > TAU).mean()),
           "mean_f_ext": float(fext.mean()), "saturation": float(sat.mean()), "saturation_std": float(sat.std(ddof=1)),
           "protocol": {"fid": "InceptionV3 StyleGAN3 pickle 2048-d vs EDM2 img512 reference",
                        "precision_recall": "Kynkaanniemi k=3 vs 50k real ImageNet-512 Inception features (real set fixed at 50k)",
                        "fd_dinov2": "DINOv2 ViT-L/14 CLS, torch bicubic antialias 224, FP32, EDM2 img512 reference",
                        "eca10": "C(p)=1{all channels>=249 or all<=6}; f_i=mean_p C; ECA@10=E[max(f_i-0.10,0)]",
                        "saturation": "mean HSV S per image (metrics_common.saturation_contrast), averaged over images"},
           "env": {"host": socket.gethostname(), "gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
                   "job_id": os.getenv("SLURM_JOB_ID"), "seconds": round(time.time() - t0, 1)}}
    for k in ("fid", "precision", "recall", "fd_dinov2", "eca10", "saturation"):
        if not np.isfinite(res[k]): raise RuntimeError(f"non-finite {k}")
    (out / f"metrics_{STAGE}.json").write_text(json.dumps(res, indent=2)); print(json.dumps(res), flush=True)

if __name__ == "__main__": main()

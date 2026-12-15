"""Generate one (method, weight) run of the sweep: 20k images, resumable by PNG presence."""
import argparse, csv, hashlib, json, os, socket, sys, time
from pathlib import Path
import numpy as np, PIL.Image, torch
from common import (EDM2, GEN_RUNS, METHODS, PER_CLASS, NUM_CLASSES, PER_CLASS_KEEP, STAGE,
                    indices, image_rel, run_dir, run_name)
os.chdir(EDM2); sys.path.insert(0, str(EDM2))
import generate_50k_variants as gv
from apg_guidance import build_guidance
base = gv.base

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", type=int, required=True, help=f"index into GEN_RUNS (0..{len(GEN_RUNS)-1})")
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--decode-batch", type=int, default=16)
    p.add_argument("--outroot", default=None, help="override output root (smoke tests)")
    p.add_argument("--limit", type=int, default=None, help="generate only the first N selected indices")
    a = p.parse_args()
    method, w = GEN_RUNS[a.task]; z = METHODS[method]
    out = run_dir(method, w) if a.outroot is None else Path(a.outroot) / run_name(method, w)
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    cond = base.load_edm2_model("pretrained/edm2-img512-s-2147483-0.070.pkl", dev, "cond")
    uncond = base.load_edm2_model("pretrained/edm2-img512-s-uncond-2147483-0.070.pkl", dev, "uncond")
    shape = (int(cond.img_channels), int(cond.img_resolution), int(cond.img_resolution))
    schedule = base.build_sigma_schedule(32, 0.002, 80.0, 7.0, device=dev)
    guidance = build_guidance("cfg", weight=w)
    if z is None:
        contraction, active = None, []
    else:
        active = list(range(1, 32))
        contraction = gv.CubicPCDamping("edm2-img512-s-uncond/basis_0-4.pt", z, dev, int(np.prod(shape)), schedule, active)
    encoder = base.load_edm2_encoder(None, None, dev)
    sel = indices()
    if a.limit: sel = sel[:a.limit]
    out.mkdir(parents=True, exist_ok=True)
    cfg_path = out / "config.json"
    config = {
        "experiment": "CFG weight sweep, EDM2-S ImageNet-512, 20k per run",
        "method_name": method, "run_name": run_name(method, w), "status": "running",
        "guidance": guidance.config(),
        "treatment": contraction.config() if contraction else {"kind": "none"},
        "activation": {"steps": active, "n_activations": len(active),
                        "policy": "cubic damping on the state entering each step 1..31, no sigma window (as cfg_cubic_z2 in generated_50k)"},
        "sampler": {"kind": "deterministic Heun, no churn (EDM2 default)", "num_steps": 32, "sigma_min": 0.002,
                     "sigma_max": 80.0, "rho": 7.0, "state_dtype": "float64", "network_dtype": "float32", "tf32": True},
        "model": {"cond": str(EDM2 / "pretrained/edm2-img512-s-2147483-0.070.pkl"),
                   "uncond": str(EDM2 / "pretrained/edm2-img512-s-uncond-2147483-0.070.pkl")},
        "seeds": {"mapping": "class_idx = index // 50, noise_seed = index; kept indices: index % 50 < 20",
                   "num_classes": NUM_CLASSES, "per_class_total": PER_CLASS, "per_class_kept": PER_CLASS_KEEP,
                   "n_images": len(indices()), "shared_across_methods_and_weights": True},
        "code_sha256": {f: sha(EDM2 / f) for f in ("generate_50k_variants.py", "apg_guidance.py", "analyze_black_bg_real_edm2.py")},
        "env": {"torch": torch.__version__, "host": socket.gethostname(), "gpu": torch.cuda.get_device_name(),
                 "job_id": os.getenv("SLURM_JOB_ID"), "started_at": time.strftime("%Y-%m-%d %H:%M:%S")},
    }
    if cfg_path.exists():
        old = json.loads(cfg_path.read_text())
        assert old["guidance"] == config["guidance"] and old["treatment"].get("z_max") == config["treatment"].get("z_max"), "existing run has a different configuration"
        config["env"]["resumed_from"] = old["env"]
    cfg_path.write_text(json.dumps(config, indent=2))
    with open(out / f"manifest_{STAGE}.csv", "w", newline="") as f:
        wr = csv.writer(f); wr.writerow(["index", "noise_seed", "class_idx", "image"])
        for i in indices(): wr.writerow([i, i, i // PER_CLASS, image_rel(i)])
    todo = [i for i in sel if not (out / image_rel(i)).is_file()]
    print(json.dumps({"run": run_name(method, w), "weight": w, "z_max": z, "total": len(sel), "remaining": len(todo),
                      "gpu": torch.cuda.get_device_name()}), flush=True)
    start = time.time(); done = 0; pos = 0; batch = a.batch
    while pos < len(todo):
        chunk = todo[pos:pos + batch]
        try:
            noise = gv.make_initial_noise(chunk, shape, dev)
            lat = gv.sample_batch(cond, uncond, noise, [i // PER_CLASS for i in chunk], schedule, guidance,
                                  frozenset(active), contraction, None, False)
            if not torch.isfinite(lat).all(): raise RuntimeError("non-finite latents")
            imgs = np.concatenate([encoder.decode(x).permute(0, 2, 3, 1).cpu().numpy()
                                   for x in lat.to(torch.float32).split(a.decode_batch)])
        except torch.cuda.OutOfMemoryError:
            if batch == 1: raise
            torch.cuda.empty_cache(); batch = max(1, batch // 2); print(f"OOM: batch -> {batch}", flush=True); continue
        assert imgs.dtype == np.uint8 and imgs.shape[1:] == (512, 512, 3)
        for i, img in zip(chunk, imgs):
            path = out / image_rel(i); path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(f".{os.getpid()}.tmp")
            PIL.Image.fromarray(img, "RGB").save(tmp, format="PNG"); os.replace(tmp, path)
        pos += len(chunk); done += len(chunk); el = time.time() - start
        status = {"done": done, "remaining": len(todo) - pos, "images_per_second": done / el, "elapsed_seconds": el,
                  "eta_hours": (len(todo) - pos) / max(done / el, 1e-9) / 3600}
        if contraction: status["cubic_stats"] = contraction.stats()
        (out / f"progress_{STAGE}.json").write_text(json.dumps(status))
        print(json.dumps(status), flush=True)
    if all((out / image_rel(i)).is_file() for i in indices()):
        config["status"] = "complete"; config["env"]["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        config["env"]["generated_this_run"] = done; config["env"]["seconds_this_run"] = round(time.time() - start, 1)
        if contraction: config["treatment_stats"] = contraction.stats()
        cfg_path.write_text(json.dumps(config, indent=2))
        (out / f"complete_{STAGE}.json").write_text(json.dumps({"n": len(indices()), "finished_at": config["env"]["finished_at"]}))
    print("finished", run_name(method, w), flush=True)

if __name__ == "__main__": main()

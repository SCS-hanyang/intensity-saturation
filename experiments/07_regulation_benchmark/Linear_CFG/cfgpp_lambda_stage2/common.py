"""Stage 2 (approved 2026-09-20): EDM2-S CFG++ lambda 1.22 (CFG omega=4 equivalent) with and without cubic z2,
and DiT-XL/2 CFG++ lambda 0.09 (omega=4 equivalent) with cubic z2. METHODS values: {model, lambda, z}."""
from __future__ import annotations
import csv
import hashlib
import json
import os
from pathlib import Path
import random
import tempfile

HERE = Path('/path/to/workspace/Linear_CFG/cfgpp_lambda_stage2/common.py').parent
WORK = HERE.parents[1]
LINEAR = HERE.parent
METHODS = {"cfgpp_lam1p22": {"model": "edm2-s", "lambda": 1.22, "z": None},
           "cfgpp_lam1p22_cubic_z2": {"model": "edm2-s", "lambda": 1.22, "z": 2.0},
           "cfgpp_lam0p09_cubic_z2": {"model": "dit-xl2", "lambda": 0.09, "z": 2.0}}
MODELS = {
    "edm2-s": {"folder": "generated_50k", "steps": 32,
        "cond": LINEAR / "edm2/pretrained/edm2-img512-s-2147483-0.070.pkl",
        "uncond": LINEAR / "edm2/pretrained/edm2-img512-s-uncond-2147483-0.070.pkl",
        "basis": LINEAR / "edm2/edm2-img512-s-uncond/basis_0-4.pt"},
    "edm2-xxl": {"folder": "generated_50k_edm2-xxl", "steps": 32,
        "cond": LINEAR / "edm2-xxl/pretrained/edm2-img512-xxl-0939524-0.015.pkl",
        "uncond": LINEAR / "edm2-xxl/pretrained/edm2-img512-xs-uncond-2147483-0.015.pkl",
        "basis": LINEAR / "edm2-xxl/uncond_stats/basis_0-4.pt"},
    "dit-xl2": {"folder": "generated_50k_dit-xl2", "steps": 250,
        "model": LINEAR / "dit-xl2/pretrained/DiT-XL-2-512",
        "basis": LINEAR / "dit-xl2/uncond_stats/basis_0-4.pt"},
}

def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()

def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()

def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".pending-", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(value, f, indent=2, sort_keys=True)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp): os.unlink(tmp)

def subset():
    rng = random.Random(20260915)
    return sorted(50 * c + j for c in range(1000) for j in rng.sample(range(50), 8))

def indices(stage):
    return subset() if stage == "8k" else list(range(50000))

def image_rel(i):
    return f"images/class{i // 50:04d}/img{i:08d}.png"

def run_dir(root, model, method):
    return Path(root) / MODELS[model]["folder"] / method

def read_config(root, model, method):
    run = run_dir(root, model, method)
    cfg = json.loads((run / "config.json").read_text())
    if digest(cfg["identity"]) != cfg["config_hash"]:
        raise RuntimeError("Config identity has changed")
    return run, cfg

def valid_record(run, i, config_hash, verify_image=True):
    try:
        r = json.loads((run / "records" / f"{i:08d}.json").read_text())
        if (r["index"], r["class_idx"], r["noise_seed"], r["config_hash"]) != (i, i // 50, i, config_hash):
            return False
        p = run / image_rel(i)
        if not p.is_file() or (verify_image and sha(p) != r["image_sha256"]):
            return False
        return r
    except (OSError, ValueError, KeyError):
        return False

def write_manifest(run, selected, config_hash, stage):
    rows = []
    for i in selected:
        r = valid_record(run, i, config_hash)
        if not r: raise RuntimeError(f"Missing or corrupt completed image {i}")
        rows.append(r)
    path = run / f"manifest_{stage}.csv"
    fd, tmp = tempfile.mkstemp(dir=run, prefix=".manifest-")
    with os.fdopen(fd, "w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)
    return rows

def disable_triton():
    # Eager PyTorch CUDA/cuDNN/cuBLAS and native SDPA only. No torch.compile.
    os.environ["TORCH_COMPILE_DISABLE"] = "1"
    os.environ["TORCHDYNAMO_DISABLE"] = "1"
    os.environ["XFORMERS_DISABLED"] = "1"
    os.environ.setdefault("MPLCONFIGDIR", str(HERE / ".mplcache"))
    import torch
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

def assert_no_triton_kernels():
    # Torch may import Triton availability helpers; importing/executing a JIT
    # kernel is forbidden. A launch guard is installed when Triton is present.
    try:
        import triton.runtime.jit
        def forbidden(*args, **kwargs):
            raise RuntimeError("Triton kernel launch forbidden in this experiment")
        triton.runtime.jit.JITFunction.run = forbidden
        from triton.compiler.compiler import CompiledKernel
        CompiledKernel.__getitem__ = forbidden
    except ImportError:
        pass

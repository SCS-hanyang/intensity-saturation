#!/usr/bin/env python3
"""Standalone DDIM **CFG** + cubic PC damping generator for EDM2-S ImageNet-512.

Origin
------
``/path/to/outputs/generated_50k/cfgpp_cubic_z2`` was produced by
``Linear_CFG/cfgpp_experiment/generate.py`` (``Runtime.sample``, EDM branch) using
``CubicPCDamping`` from ``Linear_CFG/edm2/generate_50k_variants.py``.  That run used

    sampler   : deterministic DDIM CFG++ (lambda = 0.6)
                x_next = D_u + 0.6 (D_c - D_u) + (sigma_next / sigma) (x - D_u)
    schedule  : EDM2 original 32 steps, sigma 80 -> 0.002, rho 7, terminal 0
    state     : float64, network float32 (TF32 on), no torch.compile / Triton
    damping   : top-5 unconditional PC basis, z_max = 2, no sigma window,
                applied once on the state entering every step 1..31 (step 0 skipped)
    seeds     : class_idx = index // 50, noise_seed = index,
                torch.Generator('cpu').manual_seed(index), float32 randn (4, 64, 64)

This file is that code path extracted into one script, with the guidance rule
changed from CFG++ to standard CFG:

    D_g    = D_u + w (D_c - D_u)                       (w = --guidance, default 4.0)
    x_next = D_g + (sigma_next / sigma) (x - D_g)      (deterministic DDIM, eta 0)

``--guidance_kind cfgpp`` restores the original CFG++ update (then ``--guidance`` is
lambda, e.g. 0.6) so the original ``cfgpp_cubic_z2`` images can be reproduced
bit-for-bit for validation.  ``CubicPCDamping`` is copied verbatim.

Output layout matches every other run in ``generated_50k``:
``<outroot>/<run_name>/images/class{c:04d}/img{i:08d}.png``.  PNGs are written
atomically, an existing PNG counts as finished, and ``--shard k --shards n``
handles ``range(50000)[k::n]``.

Usage
-----
    python generate_cfg_cubic.py --method cfg_cubic_z2 --shard 0 --shards 3
    python generate_cfg_cubic.py --method cfg_only --limit 16          # smoke
    python generate_cfg_cubic.py --method cfg_cubic_z2 \
        --guidance_kind cfgpp --guidance 0.6 --run_name cfgpp_cubic_z2_repro --limit 8
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import socket
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

# ---------------------------------------------------------------------------
# Environment: eager PyTorch only (same as cfgpp_experiment/common.disable_triton)
# ---------------------------------------------------------------------------
os.environ["TORCH_COMPILE_DISABLE"] = "1"
os.environ["TORCHDYNAMO_DISABLE"] = "1"
os.environ["XFORMERS_DISABLED"] = "1"

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

torch.set_num_threads(4)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

HERE = Path('/path/to/workspace/generate_cfg_cubic.py').parent
LINEAR = HERE / "Linear_CFG"
EDM2_DIR = LINEAR / "edm2"
# EDM2 pickles reference ``training.*`` / ``torch_utils.*`` and dnnlib; they live in edm2/.
if str(EDM2_DIR) not in sys.path:
    sys.path.insert(0, str(EDM2_DIR))

MODEL = {
    "name": "edm2-s",
    "steps": 32,
    "sigma_min": 0.002,
    "sigma_max": 80.0,
    "rho": 7.0,
    "cond": EDM2_DIR / "pretrained/edm2-img512-s-2147483-0.070.pkl",
    "uncond": EDM2_DIR / "pretrained/edm2-img512-s-uncond-2147483-0.070.pkl",
    "basis": EDM2_DIR / "edm2-img512-s-uncond/basis_0-4.pt",
    "flat_dim": 4 * 64 * 64,
}

# method name -> z_max (None = no damping). Same z grid as the CFG++ experiment.
METHODS: Dict[str, Optional[float]] = {
    "cfg_only": None,
    "cfg_cubic_z1p5": 1.5,
    "cfg_cubic_z2": 2.0,
    "cfg_cubic_z2p5": 2.5,
}
NUM_CLASSES = 1000
PER_CLASS = 50
TOTAL = NUM_CLASSES * PER_CLASS


# ---------------------------------------------------------------------------
# Cubic PC damping (verbatim from edm2/generate_50k_variants.py::CubicPCDamping)
# ---------------------------------------------------------------------------
class CubicPCDamping:
    """``c <- c / sqrt(1 + 2 alpha w_k(sigma) z_k^2)`` per selected PC column.

    The closed-form solution of ``dc/dtau = -(alpha w / s^2) c^3`` over one unit of
    tau, with ``z = c / s`` and ``s^2 = lambda_k + sigma^2``.  Solving the flow
    exactly rather than taking an explicit Euler step keeps the gain in (0, 1] for
    every input, so the operator never flips the sign of a coefficient.

    * Each PC has its own gain, computed from its own ``z_k``.
    * Weights ``omega_k(sigma) = sigma^2 / (lambda_k + sigma^2)^2`` are normalized per
      PC over the active steps so that ``sum_i w_ik s_ref_k^2 / s_ik^2 = 1``; the
      nominal dose is ``T = 2 alpha = 1 / z_max^2``.
    * The reference scale is taken at the lowest active sigma.
    """

    def __init__(
        self,
        basis_path: str,
        z_max: float,
        device: torch.device,
        flat_dim: int,
        schedule: torch.Tensor,
        active_steps: Sequence[int],
    ):
        payload = torch.load(basis_path, map_location="cpu")
        U = payload["U"]
        mean = payload["mean"]
        eigenvalues = payload["eigenvalues"]
        if U.shape[0] != flat_dim or mean.numel() != flat_dim:
            raise ValueError(
                f"basis dimension mismatch: U {tuple(U.shape)}, mean {mean.numel()}, "
                f"expected first dim {flat_dim}"
            )
        if eigenvalues.numel() != U.shape[1]:
            raise ValueError(
                f"basis has {U.shape[1]} columns but {eigenvalues.numel()} "
                "eigenvalues; the weights cannot be derived"
            )
        if not z_max > 0.0:
            raise ValueError(f"z_max must be positive, got {z_max}")
        if not active_steps:
            raise ValueError("cubic damping needs at least one active step")

        self.U = U.to(device, torch.float64).contiguous()
        self.mean = mean.to(device, torch.float64).reshape(-1)
        self.eigenvalues = eigenvalues.to(device, torch.float64).reshape(-1)
        self.z_max = float(z_max)
        self.alpha = 1.0 / (2.0 * self.z_max**2)
        self.selected = list(payload["selected"])
        self.shrink_pcs = payload["shrink_pcs"]
        self.basis_path = os.path.abspath(basis_path)
        self.source_covariance = payload.get("source_covariance")
        self.source_mean = payload.get("source_mean")
        self.active_steps = list(active_steps)

        # Per-step, per-PC weights. sigma is descending over the active steps, so the
        # last row is the lowest sigma and supplies the reference scale.
        sigma = schedule.to(device, torch.float64)[self.active_steps].reshape(-1, 1)
        self.scale_sq = self.eigenvalues[None, :] + sigma.square()
        omega = sigma.square() / self.scale_sq.square()
        self.reference_scale_sq = self.scale_sq[-1:, :]
        denominator = (omega * self.reference_scale_sq / self.scale_sq).sum(
            dim=0, keepdim=True
        )
        self.weights = omega / denominator
        self.two_alpha_w = 2.0 * self.alpha * self.weights
        self.step_row = {step: row for row, step in enumerate(self.active_steps)}
        self.reference_sigma = float(sigma[-1, 0])
        self.reset_stats()

    def reset_stats(self) -> None:
        zeros = torch.zeros_like(self.eigenvalues)
        self._applications = 0
        self._gain_sum = zeros.clone()
        self._low_gain = zeros.clone()
        self._max_z = zeros.clone()

    @torch.no_grad()
    def __call__(self, x: torch.Tensor, step: int) -> torch.Tensor:
        row = self.step_row.get(int(step))
        if row is None:
            return x
        shape = x.shape
        flat = x.reshape(shape[0], -1).to(torch.float64)
        coords = (flat - self.mean[None, :]) @ self.U
        z_sq = coords.square() / self.scale_sq[row][None, :]
        gain = torch.rsqrt(1.0 + self.two_alpha_w[row][None, :] * z_sq)

        self._applications += int(gain.shape[0])
        self._gain_sum += gain.sum(dim=0)
        self._low_gain += (gain < 0.9).sum(dim=0).to(gain.dtype)
        self._max_z = torch.maximum(self._max_z, z_sq.amax(dim=0).sqrt())

        flat = flat + ((gain - 1.0) * coords) @ self.U.T
        return flat.reshape(shape)

    def config(self) -> dict:
        return {
            "kind": "per_step_uncond_pc_cubic_damping",
            "z_max": self.z_max,
            "alpha": self.alpha,
            "W": 1.0,
            "gain": "g = 1 / sqrt(1 + 2 alpha w_k(sigma) z_k^2), z_k = c_k / sqrt(lambda_k + sigma^2)",
            "weight_profile": (
                "omega_k(sigma) = sigma^2 / (lambda_k + sigma^2)^2, proportional to "
                "the product of the signal and noise fractions of the coefficient "
                "variance; peaks at sigma = sqrt(lambda_k), where the two are equal"
            ),
            "weight_normalization": (
                "per PC, sum_i w_ik s_ref_k^2 / s_ik^2 = 1, so the dose is "
                "T = 2 alpha and z_max = 1 / sqrt(2 alpha) regardless of step count"
            ),
            "reference_sigma": self.reference_sigma,
            "eigenvalues": [round(float(v), 6) for v in self.eigenvalues],
            "sigma_peak": [round(float(v) ** 0.5, 6) for v in self.eigenvalues],
            "weights": [[round(float(v), 8) for v in row] for row in self.weights],
            "active_steps": self.active_steps,
            "shrink_pcs": self.shrink_pcs,
            "selected": self.selected,
            "n_eigenvectors": len(self.selected),
            "basis_path": self.basis_path,
            "source_covariance": self.source_covariance,
            "source_mean": self.source_mean,
        }

    def stats(self) -> dict:
        """Realized dose. Unlike a flat ``k**n`` this is not known before the run."""
        if self._applications == 0:
            return {"applications": 0}
        return {
            "kind": "per_step_uncond_pc_cubic_damping",
            "applications": self._applications,
            "note": "per application, not cumulative over the active window",
            "mean_gain_per_pc": [round(float(v), 6) for v in self._gain_sum / self._applications],
            "fraction_gain_below_0.9_per_pc": [round(float(v), 6) for v in self._low_gain / self._applications],
            "max_abs_z_per_pc": [round(float(v), 6) for v in self._max_z],
        }


# ---------------------------------------------------------------------------
# EDM2 pieces (from edm2/analyze_black_bg_real_edm2.py and generate_50k_variants.py)
# ---------------------------------------------------------------------------
def build_sigma_schedule(num_steps, sigma_min, sigma_max, rho, device="cpu") -> torch.Tensor:
    step_idx = torch.arange(num_steps, dtype=torch.float64, device=device)
    t_steps = (
        sigma_max ** (1 / rho)
        + step_idx / (num_steps - 1) * (sigma_min ** (1 / rho) - sigma_max ** (1 / rho))
    ) ** rho
    return torch.cat([t_steps, torch.zeros_like(t_steps[:1])])


def load_edm2_model(path: str, device: torch.device, name="model"):
    import pickle

    if not os.path.isfile(path):
        raise FileNotFoundError(f"Model pickle not found: {path}")
    print(f"  loading {name}: {os.path.basename(path)} ...", flush=True)
    with open(path, "rb") as f:
        data = pickle.load(f)
    if isinstance(data, dict):
        for key in ("ema", "net", "model"):
            if key in data:
                net = data[key]
                break
        else:
            raise KeyError(f"No model in pickle. Keys = {list(data.keys())}")
    else:
        net = data
    return net.to(device).eval().requires_grad_(False)


def make_class_labels(net, class_indices: Sequence[int], device: torch.device):
    label_dim = int(getattr(net, "label_dim", 0))
    if label_dim == 0:
        return None
    idx = torch.as_tensor(list(class_indices), device=device, dtype=torch.long)
    if int(idx.min()) < 0 or int(idx.max()) >= label_dim:
        raise ValueError(f"class index out of range for label_dim={label_dim}")
    labels = torch.zeros(idx.numel(), label_dim, device=device, dtype=torch.float32)
    labels[torch.arange(idx.numel(), device=device), idx] = 1.0
    return labels


def make_uncond_labels(net, batch: int, device: torch.device):
    label_dim = int(getattr(net, "label_dim", 0))
    if label_dim == 0:
        return None
    return torch.zeros(batch, label_dim, device=device, dtype=torch.float32)


def noise_cpu(selected: Sequence[int], shape=(4, 64, 64)) -> torch.Tensor:
    """Same seeds and RNG as every generated_50k run: seed = original index."""
    return torch.stack(
        [
            torch.randn(shape, generator=torch.Generator(device="cpu").manual_seed(i), dtype=torch.float32)
            for i in selected
        ]
    )


# ---------------------------------------------------------------------------
# DDIM updates in VE (sigma) coordinates
# ---------------------------------------------------------------------------
def ddim_cfg_update(x, dc, du, sigma, sigma_next, w):
    """Standard CFG: guided x0, guided renoising.  x_next = D_g + (s'/s)(x - D_g)."""
    du = du.to(x.dtype)
    dc = dc.to(x.dtype)
    dg = du + w * (dc - du)
    return dg + (sigma_next / sigma) * (x - dg)


def ddim_cfgpp_update(x, dc, du, sigma, sigma_next, lam):
    """Original CFG++ (cfgpp_experiment/generate.py::edm_update): guided x0, unconditional renoising."""
    du = du.to(x.dtype)
    dc = dc.to(x.dtype)
    return du + lam * (dc - du) + (sigma_next / sigma) * (x - du)


UPDATES = {"cfg": ddim_cfg_update, "cfgpp": ddim_cfgpp_update}


# ---------------------------------------------------------------------------
# Runtime
# ---------------------------------------------------------------------------
class Runtime:
    def __init__(self, z_max: Optional[float], guidance_kind: str, guidance: float, device="cuda"):
        self.device = torch.device(device)
        self.guidance_kind = guidance_kind
        self.guidance = float(guidance)
        self.update = UPDATES[guidance_kind]
        self.cond = load_edm2_model(str(MODEL["cond"]), self.device, "cond")
        self.uncond = load_edm2_model(str(MODEL["uncond"]), self.device, "uncond")
        self.sigmas = build_sigma_schedule(
            MODEL["steps"], MODEL["sigma_min"], MODEL["sigma_max"], MODEL["rho"], device=self.device
        )
        from training.encoders import StabilityVAEEncoder  # edm2/training

        self.encoder = StabilityVAEEncoder()
        self.encoder.init(self.device)
        self.active_steps = list(range(1, MODEL["steps"]))  # step 0 skipped
        self.cubic = (
            None
            if z_max is None
            else CubicPCDamping(str(MODEL["basis"]), z_max, self.device, MODEL["flat_dim"], self.sigmas, self.active_steps)
        )

    @torch.inference_mode()
    def sample(self, selected: Sequence[int]):
        noise = noise_cpu(selected)
        hashes = [hashlib.sha256(n.numpy().tobytes()).hexdigest() for n in noise]
        x = noise.to(self.device, torch.float64) * self.sigmas[0]
        cl = make_class_labels(self.cond, [i // PER_CLASS for i in selected], self.device)
        ul = make_uncond_labels(self.uncond, len(selected), self.device)
        for step, (sig, nxt) in enumerate(zip(self.sigmas[:-1], self.sigmas[1:])):
            if self.cubic is not None:
                x = self.cubic(x, step)  # identity at step 0 (not in active_steps)
            v = x.float()
            dc = self.cond(v, sig, cl, force_fp32=False)
            du = self.uncond(v, sig, ul, force_fp32=False)
            x = self.update(x, dc, du, sig, nxt, self.guidance)
        if not torch.isfinite(x).all():
            raise RuntimeError("Non-finite generated latents")
        return x, hashes

    @torch.inference_mode()
    def decode(self, latents: torch.Tensor) -> np.ndarray:
        out = torch.cat([self.encoder.decode(x.float()) for x in latents.split(8)])
        return out.permute(0, 2, 3, 1).cpu().numpy()  # uint8 (B, 512, 512, 3)


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------
def atomic_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    with open(tmp, "w") as f:
        json.dump(value, f, indent=2, sort_keys=True)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def image_rel(i: int) -> str:
    return f"images/class{i // PER_CLASS:04d}/img{i:08d}.png"


def file_info(path: Path) -> dict:
    st = os.stat(path)
    return {"path": str(path), "bytes": st.st_size}


def build_config(a, runtime: Runtime, run_name: str) -> dict:
    sig = [float(s) for s in runtime.sigmas]
    cfg = {
        "experiment": "50k comparison, EDM2-S ImageNet-512; DDIM CFG + cubic PC damping",
        "method_name": a.method,
        "run_name": run_name,
        "generator": str(Path('/path/to/workspace/generate_cfg_cubic.py')),
        "derived_from": {
            "run": "/path/to/outputs/generated_50k/cfgpp_cubic_z2",
            "code": [
                str(LINEAR / "cfgpp_experiment/generate.py"),
                str(EDM2_DIR / "generate_50k_variants.py") + "::CubicPCDamping",
            ],
            "change": (
                "guidance rule only: CFG++ (x0 guided with lambda, unconditional renoising) "
                "replaced by standard CFG (x0 guided with w, guided renoising)"
                if a.guidance_kind == "cfg"
                else "none; --guidance_kind cfgpp reproduces the original update"
            ),
        },
        "model": {
            "name": MODEL["name"],
            "cond": file_info(MODEL["cond"]),
            "uncond": file_info(MODEL["uncond"]),
            "img_channels": int(runtime.cond.img_channels),
            "img_resolution": int(runtime.cond.img_resolution),
            "label_dim": int(getattr(runtime.cond, "label_dim", 0)),
        },
        "guidance": {
            "kind": a.guidance_kind,
            "weight": runtime.guidance,
            "update": (
                "D_g = D_u + w (D_c - D_u); x_next = D_g + (sigma_next/sigma) (x - D_g)"
                if a.guidance_kind == "cfg"
                else "x_next = D_u + lambda (D_c - D_u) + (sigma_next/sigma) (x - D_u)"
            ),
        },
        "sampler": {
            "kind": "deterministic DDIM (eta 0), VE sigma coordinates",
            "denoiser_calls_per_image": 2 * MODEL["steps"],
            "num_steps": MODEL["steps"],
            "sigma_min": MODEL["sigma_min"],
            "sigma_max": MODEL["sigma_max"],
            "rho": MODEL["rho"],
            "sigmas": sig,
            "state_dtype": "float64",
            "network_dtype": "float32",
            "tf32": True,
        },
        "treatment": runtime.cubic.config() if runtime.cubic is not None else {"kind": "none"},
        "activation": {
            "policy": "cubic damping once on the state entering each step; step 0 excluded so the initial noise is never modified",
            "sigma_window": "none",
            "steps": runtime.active_steps if runtime.cubic is not None else [],
        },
        "seeds": {
            "index_range": [0, TOTAL],
            "mapping": "class_idx = index // 50, noise_seed = index",
            "noise": "torch.Generator(device='cpu').manual_seed(seed), float32 randn (4,64,64) promoted to float64, multiplied by sigma_max",
            "num_classes": NUM_CLASSES,
            "per_class": PER_CLASS,
            "shared_across_methods": True,
        },
        "output": {
            "layout": "one_directory_per_class",
            "class_directory_pattern": "images/class{class_idx:04d}",
            "image_pattern": "img{index:08d}.png",
        },
        "env": {
            "host": socket.gethostname(),
            "torch": torch.__version__,
            "cuda_visible_devices": os.getenv("CUDA_VISIBLE_DEVICES"),
            "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
        },
        "status": "running",
    }
    return cfg


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--method", choices=list(METHODS), required=True)
    p.add_argument("--guidance_kind", choices=list(UPDATES), default="cfg",
                   help="cfg: standard CFG (default). cfgpp: original CFG++ update for reproduction")
    p.add_argument("--guidance", type=float, default=None,
                   help="CFG weight w (default 4.0) or CFG++ lambda (default 0.6)")
    p.add_argument("--outroot", default="/path/to/outputs/generated_50k_cfg_ddim",
                   help="Kept separate from generated_50k so the CFG++ runs are never overwritten")
    p.add_argument("--run_name", default=None, help="Output folder name (default: --method)")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--batch", type=int, default=48)
    p.add_argument("--limit", type=int, default=None, help="Generate at most this many missing images (smoke test)")
    p.add_argument("--indices", type=str, default=None,
                   help="Comma-separated explicit indices (overrides sharding), e.g. 0,50,100")
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    if a.guidance is None:
        a.guidance = 4.0 if a.guidance_kind == "cfg" else 0.6
    assert 0 <= a.shard < a.shards
    return a


def main() -> None:
    a = parse_args()
    run_name = a.run_name or a.method
    run = Path(a.outroot) / run_name
    run.mkdir(parents=True, exist_ok=True)

    lock = open(run / f"shard_{a.shard}.lock", "w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

    if a.indices:
        selected = sorted({int(t) for t in a.indices.split(",") if t.strip()})
    else:
        selected = list(range(TOTAL))[a.shard :: a.shards]
    todo = [i for i in selected if not (run / image_rel(i)).is_file()]
    if a.limit is not None:
        assert a.limit > 0
        todo = todo[: a.limit]
    print(json.dumps({"method": a.method, "guidance_kind": a.guidance_kind, "guidance": a.guidance,
                      "run": str(run), "shard": a.shard, "shards": a.shards,
                      "remaining": len(todo), "torch": torch.__version__}), flush=True)
    if not todo:
        return

    runtime = Runtime(METHODS[a.method], a.guidance_kind, a.guidance, a.device)
    cfg = build_config(a, runtime, run_name)
    cfg_path = run / "config.json"
    if cfg_path.is_file():
        old = json.loads(cfg_path.read_text())
        for key in ("guidance", "treatment", "sampler", "seeds"):
            if old.get(key) != cfg[key]:
                raise RuntimeError(f"Existing {cfg_path} differs in '{key}'; use a different --run_name")
    atomic_json(cfg_path, cfg)
    if runtime.cubic is not None:
        atomic_json(run / f"cubic_schedule_shard{a.shard}.json", runtime.cubic.config())

    started = time.time()
    done = 0
    pos = 0
    batch = a.batch
    while pos < len(todo):
        chunk = todo[pos : pos + batch]
        try:
            latents, hashes = runtime.sample(chunk)
            images = runtime.decode(latents)
        except torch.cuda.OutOfMemoryError:
            if batch == 1:
                raise
            torch.cuda.empty_cache()
            batch = max(1, batch // 2)
            print(f"OOM: reducing batch to {batch}", flush=True)
            continue
        for i, img, h in zip(chunk, images, hashes):
            path = run / image_rel(i)
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(f".{os.getpid()}.tmp")
            Image.fromarray(img).save(tmp, format="PNG")
            with Image.open(tmp) as check:
                check.load()
                assert check.size == (512, 512) and check.mode == "RGB"
            with open(tmp, "rb") as f:
                os.fsync(f.fileno())
            os.replace(tmp, path)
            atomic_json(run / "records" / f"{i:08d}.json", {
                "index": i, "noise_seed": i, "class_idx": i // PER_CLASS, "image": image_rel(i),
                "noise_sha256": h, "image_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "guidance_kind": a.guidance_kind, "guidance": a.guidance, "method": a.method,
                "host": socket.gethostname(), "job_id": os.getenv("SLURM_JOB_ID"),
                "torch": torch.__version__, "batch_size": len(chunk),
            })
        pos += len(chunk)
        done += len(chunk)
        elapsed = time.time() - started
        status = {"completed_this_invocation": done, "total_shard": len(selected),
                  "remaining": len(todo) - pos, "images_per_second": done / elapsed,
                  "elapsed_seconds": elapsed}
        if runtime.cubic is not None:
            status["cubic_stats"] = runtime.cubic.stats()
        atomic_json(run / f"progress_shard{a.shard}.json", status)
        print(json.dumps(status), flush=True)

    if all((run / image_rel(i)).is_file() for i in range(TOTAL)):
        cfg = json.loads(cfg_path.read_text())
        cfg["status"] = "complete"
        cfg["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        atomic_json(cfg_path, cfg)


if __name__ == "__main__":
    main()

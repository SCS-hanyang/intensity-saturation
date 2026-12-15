#!/usr/bin/env python3
"""Generate 50,000 EDM2-S ImageNet-512 images for one of fourteen sampler variants.

Run from /path/to/workspace/Linear_CFG/edm2.  One process handles one method,
selected by its index, so the grid runs as one process per GPU:

    CUDA_VISIBLE_DEVICES=0 python generate_50k_variants.py 0
    CUDA_VISIBLE_DEVICES=1 python generate_50k_variants.py 1
    ...

    index  name              guidance  treatment
    -----  ----------------  --------  ---------------------------------
    0      cfg_only          CFG w=4   none
    1      apg_only          APG w=4   none
    2      cfg_dt            CFG w=4   dynamic thresholding, p=0.997
    3      cfg_ours_k0.95    CFG w=4   per-step PC contraction, k=0.95
    4      cfg_ours_k0.90    CFG w=4   per-step PC contraction, k=0.90
    5      apg_dt            APG w=4   dynamic thresholding, p=0.997
    6      apg_ours_k0.95    APG w=4   per-step PC contraction, k=0.95
    7      apg_ours_k0.90    APG w=4   per-step PC contraction, k=0.90
    8      cfg_cubic_z2      CFG w=4   per-step PC cubic damping, z_max=2
    9      cfg_cubic_z3      CFG w=4   per-step PC cubic damping, z_max=3
    10     cfg_cubic_z5      CFG w=4   per-step PC cubic damping, z_max=5
    11     apg_cubic_z2      APG w=4   per-step PC cubic damping, z_max=2
    12     apg_cubic_z3      APG w=4   per-step PC cubic damping, z_max=3
    13     apg_cubic_z5      APG w=4   per-step PC cubic damping, z_max=5

Sampler
-------
EDM2's default: deterministic second-order Heun, 32 steps, sigma_max=80,
sigma_min=0.002, rho=7.  State in float64, network calls in float32.

Where the two treatments act, and why they act equally often
------------------------------------------------------------
The contraction acts on the state; dynamic thresholding acts on the denoised
prediction.  They cannot act on the same object, so what is equalized is the step
set and the activation count.  Both fire **once per step**, on the same steps:

* contraction: on the state entering step i, before any denoiser call
* dynamic thresholding: on that step's *predictor* prediction only

The active set is every step whose entering state is still in the linear regime,
``sigma_i > pc_sigma_min``, excluding step 0.  Step 0 is excluded on purpose: its
entering state is the raw initial noise, and contracting that would mean the
`ours` methods no longer start from the same state as the other methods, which is the
premise of the paired comparison.  With the default 32-step schedule this gives
steps 1..11, so 11 activations and a cumulative contraction of k**11.

Consequence to keep in mind: the corrector's prediction is not thresholded, so
Heun averages one clipped and one unclipped derivative and dynamic thresholding
acts at half strength relative to clipping every evaluation.  That is the price
of matching activation counts, and it is a deliberate choice.

Cubic damping (methods 8-13)
----------------------------
Same placement as the contraction, on the state entering the step, but the gain
depends on the coefficient instead of being a constant.  See
``docs/method_cubic_pc_damping.md``.  Two things differ from the contraction and
both matter when reading the config:

* The per-step weights are derived, not chosen, and no parameter enters them.  The
  coefficient variance splits into a signal part ``lambda_k`` and a noise part
  ``sigma^2``; weighting by the product of the two fractions gives ``omega(sigma) =
  sigma^2 / (lambda_k + sigma^2)^2``, which peaks at ``sigma = sqrt(lambda_k)`` where
  they are equal.  Each PC therefore gets its damping concentrated at its own
  crossover, and the weights are normalized per PC so the accumulated dose ``W`` is
  1, which makes ``z_max`` independent of the step count and of the sigma window.
* The dose is not fixed in advance the way ``k**11`` was.  The realized per-PC gain
  statistics are accumulated during the run and written to ``config.json``.

The sigma window is optional and off by default.  ``--pc_sigma_min`` does not apply;
the setting is ``sigma_min`` in the method table, overridable with
``--cubic_sigma_min``, and ``None`` means no window.  The other treatments need one
because they fire at constant strength and would otherwise keep firing at sigma where
the coefficient is already fixed; the derived profile vanishes there on its own, so
the boundary does not have to be drawn by hand.  For lambda_0 the last twelve steps
carry 0.1% of the dose between them, and 99% is spent by sigma = 1.6.

    python generate_50k_variants.py 9                          # no window
    python generate_50k_variants.py 9 --cubic_sigma_min 8.28   # sigma > 8.28

The override writes to ``cfg_cubic_z3_sig8.28`` rather than ``cfg_cubic_z3``, so it
cannot land on top of the canonical run.  ``evaluate_metrics.py --images <dir>``
evaluates it.  A variant meant to be kept belongs in ``METHODS`` with its own index,
not in a flag.

Dropping the window is not only a convenience.  With every step active the lowest
sigma is 0.002, so the reference scale becomes ``s_ref^2 = lambda_k + 0.002^2``,
which is the data variance itself: ``z_max = 3`` then means three data standard
deviations rather than three standard deviations of whatever the schedule happened
to leave at the cut.  The cut at 8.28 was a rounded stand-in for the end of the
linear regime, not a measured boundary, and the per-PC crossover sqrt(lambda_k)
ranges from 9.6 to 16.6, so no single cut fits all five directions anyway.

What this costs is stated in docs/method_cubic_pc_damping.md: the profile is derived
from the linear-regime variance split, and below the crossover that derivation is an
extrapolation.  Step 0 is still excluded, for the same paired-design reason as the
other treatments.

Seeds and classes
-----------------
Index i in [0, num_classes * per_class) maps to ``class_idx = i // per_class`` and
``noise_seed = i``.  With the defaults that is 1000 classes of 50 images each.  All
methods therefore see identical initial noise for identical i, which removes noise
variance from every between-method difference.

The PNG layout mirrors the class split: ``images/class0000`` through
``images/class0999`` each contain exactly 50 images for that class.
"""

import argparse
import csv
import json
import os
import socket
import subprocess
import sys
import time
from typing import Dict, List, Optional, Sequence

import numpy as np
import PIL.Image
import torch

import analyze_black_bg_real_edm2 as base
from apg_guidance import build_guidance

EXPECTED_NUM_CLASSES = 1000
EXPECTED_PER_CLASS = 50

# ---------------------------------------------------------------------------
# The fourteen methods. Index into this list is the command line argument.
# ---------------------------------------------------------------------------

def _method(
    name, guidance, treatment, k=None, percentile=None, z_max=None, sigma_min=None
) -> Dict:
    """``sigma_min`` applies to cubic damping only. ``None`` means no window: every
    step from 1 is active and the weight profile alone decides the placement."""
    return dict(
        name=name,
        guidance=guidance,
        treatment=treatment,
        k=k,
        percentile=percentile,
        z_max=z_max,
        sigma_min=sigma_min,
    )


METHODS: List[Dict] = [
    _method("cfg_only", "cfg", "none"),
    _method("apg_only", "apg", "none"),
    _method("cfg_dt", "cfg", "dt", percentile=0.997),
    _method("cfg_ours_k0.95", "cfg", "ours", k=0.95),
    _method("cfg_ours_k0.90", "cfg", "ours", k=0.90),
    _method("apg_dt", "apg", "dt", percentile=0.997),
    _method("apg_ours_k0.95", "apg", "ours", k=0.95),
    _method("apg_ours_k0.90", "apg", "ours", k=0.90),
    _method("cfg_cubic_z15", "cfg", "cubic", z_max=1.5, sigma_min=None),
    _method("cfg_cubic_z3", "cfg", "cubic", z_max=3.0, sigma_min=None),
    _method("cfg_cubic_z5", "cfg", "cubic", z_max=5.0, sigma_min=None),
    _method("apg_cubic_z15", "apg", "cubic", z_max=1.5, sigma_min=None),
    _method("apg_cubic_z3", "apg", "cubic", z_max=3.0, sigma_min=None),
    _method("apg_cubic_z5", "apg", "cubic", z_max=5.0, sigma_min=None),
]


# ---------------------------------------------------------------------------
# Operators
# ---------------------------------------------------------------------------

def dynamic_threshold(x0_pred: torch.Tensor, percentile: float) -> torch.Tensor:
    """Imagen dynamic thresholding on a latent, per sample over all elements.

    Same formula as ``prevent_local_collapse_edm2.dynamic_threshold``: take the
    per-sample absolute quantile, clamp the scale to at least 1 so in-range
    predictions are untouched, clip to +-s and divide by s.  Quantiles in float32.

    Applying a pixel-range formula in EDM2 latent space is not a claim that
    [-1, 1] is the natural range of the VAE latent. It is the comparison the
    experiment is set up to make.
    """
    abs_flat = x0_pred.reshape(x0_pred.shape[0], -1).detach().abs().float()
    scale = torch.quantile(abs_flat, percentile, dim=1)
    scale = scale.to(x0_pred.device, x0_pred.dtype).clamp_min(1.0)
    scale = scale.reshape([x0_pred.shape[0]] + [1] * (x0_pred.ndim - 1))
    return x0_pred.clamp(-scale, scale) / scale


class PCContraction:
    """``x <- x + (k - 1) U U^T (x - mu)`` on the selected uncond PC columns.

    Same operation as ``analyze_black_bg_real_edm2.shrink_on_pcs``, kept as an
    object so the basis is uploaded to the device once per run.
    """

    def __init__(self, basis_path: str, k: float, device: torch.device, flat_dim: int):
        payload = torch.load(basis_path, map_location="cpu")
        U = payload["U"]
        mean = payload["mean"]
        if U.shape[0] != flat_dim or mean.numel() != flat_dim:
            raise ValueError(
                f"basis dimension mismatch: U {tuple(U.shape)}, mean {mean.numel()}, "
                f"expected first dim {flat_dim}"
            )
        self.U = U.to(device, torch.float64).contiguous()
        self.mean = mean.to(device, torch.float64).reshape(-1)
        self.k = float(k)
        self.selected = list(payload["selected"])
        self.shrink_pcs = payload["shrink_pcs"]
        self.basis_path = os.path.abspath(basis_path)
        self.source_covariance = payload.get("source_covariance")
        self.source_mean = payload.get("source_mean")

    @torch.no_grad()
    def __call__(self, x: torch.Tensor, step: int) -> torch.Tensor:
        """``step`` is accepted for a common interface and ignored: the gain is
        the same constant at every active step."""
        del step
        shape = x.shape
        flat = x.reshape(shape[0], -1).to(torch.float64)
        coords = (flat - self.mean[None, :]) @ self.U
        flat = flat + (self.k - 1.0) * (coords @ self.U.T)
        return flat.reshape(shape)

    def config(self) -> dict:
        return {
            "kind": "per_step_uncond_pc_contraction",
            "k": self.k,
            "shrink_pcs": self.shrink_pcs,
            "selected": self.selected,
            "n_eigenvectors": len(self.selected),
            "basis_path": self.basis_path,
            "source_covariance": self.source_covariance,
            "source_mean": self.source_mean,
        }

    def stats(self) -> dict:
        return {"kind": "per_step_uncond_pc_contraction", "gain": self.k}


class CubicPCDamping:
    """``c <- c / sqrt(1 + 2 alpha w_k(sigma) z_k^2)`` per selected PC column.

    The closed-form solution of ``dc/dtau = -(alpha w / s^2) c^3`` over one unit of
    tau, with ``z = c / s`` and ``s^2 = lambda_k + sigma^2``.  Solving the flow
    exactly rather than taking an explicit Euler step matters: Euler gives
    ``1 - alpha w z^2``, which turns negative at ``z = sqrt(2) z_max`` and flips the
    sign of the coefficient, which is the artifact this operator exists to prevent.
    The closed form keeps the gain in (0, 1] for every input.

    Three properties the caller depends on:

    * There is no setting of ``z_max`` that is the identity, unlike ``k = 1`` for the
      contraction.  The gain tends to 1 as ``z_max`` grows and is exactly 1 only
      where the coefficient is 0, so the old bit-exact self test does not carry over.
    * Each PC has its own gain, computed from its own ``z_k``.  A sample that is
      extreme along one direction is not damped along the others.
    * ``c^-2`` accumulates additively across steps, so the whole active window is
      equivalent to one application with dose ``T = 2 alpha W``.  Normalizing
      ``W = 1`` per PC makes ``z_max = 1 / sqrt(2 alpha)`` the ceiling on the output
      coefficient in units of ``s`` at the reference sigma, independent of how many
      steps the schedule happens to have.

    The reference scale is taken at the lowest active sigma.  With no sigma window
    that is the last schedule step, so ``s_ref^2 = lambda_k + sigma_min^2`` is the
    data variance to four decimal places and ``z_max`` reads as a multiple of the
    data standard deviation.  Under a window it is the scale at the cut instead, so
    the same ``z_max`` means a different ceiling: at sigma > 8.28 the PC0 reference
    rises from 16.56 to 18.52.  It is recorded for that reason, since the physical
    quantity is ``z_max * s_ref``.  Two runs with different windows are comparable
    through the ceiling, not through ``z_max``.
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
            "weights": [
                [round(float(v), 8) for v in row] for row in self.weights
            ],
            "shrink_pcs": self.shrink_pcs,
            "selected": self.selected,
            "n_eigenvectors": len(self.selected),
            "basis_path": self.basis_path,
            "source_covariance": self.source_covariance,
            "source_mean": self.source_mean,
        }

    def stats(self) -> dict:
        """Realized dose. Unlike ``k**11`` this is not known before the run."""
        if self._applications == 0:
            return {"applications": 0}
        return {
            "kind": "per_step_uncond_pc_cubic_damping",
            "applications": self._applications,
            "note": "per application, not cumulative over the active window",
            "mean_gain_per_pc": [
                round(float(v), 6) for v in self._gain_sum / self._applications
            ],
            "fraction_gain_below_0.9_per_pc": [
                round(float(v), 6) for v in self._low_gain / self._applications
            ],
            "max_abs_z_per_pc": [round(float(v), 6) for v in self._max_z],
        }


# ---------------------------------------------------------------------------
# Schedule and active step set
# ---------------------------------------------------------------------------

def resolve_active_steps(schedule: torch.Tensor, pc_sigma_min: float) -> List[int]:
    """Option A step set: one activation per step, step 0 excluded.

    Resolved to explicit indices rather than re-tested against a rounded sigma at
    every step. ``pc_sigma_min=8.28`` sits within 2e-3 of the schedule's own
    sigma_11 = 8.2815822, so the boundary is decided by rounding; recording the
    resolved set is the only way to know later how many times each treatment
    actually fired.
    """
    num_steps = len(schedule) - 1
    return [i for i in range(1, num_steps) if float(schedule[i]) > pc_sigma_min]


# ---------------------------------------------------------------------------
# Labels and noise
# ---------------------------------------------------------------------------

def make_class_labels(net, class_indices: Sequence[int], device: torch.device):
    label_dim = int(getattr(net, "label_dim", 0))
    if label_dim == 0:
        return None
    idx = torch.as_tensor(list(class_indices), device=device, dtype=torch.long)
    if int(idx.min()) < 0 or int(idx.max()) >= label_dim:
        raise ValueError(
            f"class index out of range for label_dim={label_dim}: "
            f"[{int(idx.min())}, {int(idx.max())}]"
        )
    labels = torch.zeros(idx.numel(), label_dim, device=device, dtype=torch.float32)
    labels[torch.arange(idx.numel(), device=device), idx] = 1.0
    return labels


def make_uncond_labels(net, batch: int, device: torch.device):
    label_dim = int(getattr(net, "label_dim", 0))
    if label_dim == 0:
        return None
    return torch.zeros(batch, label_dim, device=device, dtype=torch.float32)


def make_initial_noise(
    seeds: Sequence[int], shape: Sequence[int], device: torch.device
) -> torch.Tensor:
    """Per-seed CPU float32 draw promoted to float64.

    Matches ``prevent_local_collapse_edm2.make_initial_noise`` and the original
    generator, so a seed here means the same noise as in the earlier experiments.
    """
    out = torch.empty((len(seeds), *shape), device=device, dtype=torch.float64)
    for row, seed in enumerate(seeds):
        generator = torch.Generator(device="cpu").manual_seed(int(seed))
        out[row] = torch.randn(tuple(shape), generator=generator).to(
            device=device, dtype=torch.float64
        )
    return out


# ---------------------------------------------------------------------------
# Sampler
# ---------------------------------------------------------------------------

@torch.no_grad()
def sample_batch(
    cond_net,
    uncond_net,
    noise: torch.Tensor,
    class_indices: Sequence[int],
    schedule: torch.Tensor,
    guidance,
    active_steps: frozenset,
    contraction: Optional[PCContraction] = None,
    dt_percentile: Optional[float] = None,
    force_fp32: bool = False,
) -> torch.Tensor:
    """One deterministic Heun trajectory per row. Returns final latents."""
    batch = noise.shape[0]
    device = noise.device
    cond_labels = make_class_labels(cond_net, class_indices, device)
    uncond_labels = make_uncond_labels(uncond_net, batch, device)
    guidance.reset()

    def guided(x: torch.Tensor, sigma: torch.Tensor, advance: bool) -> torch.Tensor:
        x32 = x.to(torch.float32)
        d_cond = cond_net(x32, sigma, cond_labels, force_fp32=force_fp32)
        d_uncond = uncond_net(x32, sigma, uncond_labels, force_fp32=force_fp32)
        return guidance(d_cond, d_uncond, advance=advance)

    x = noise * schedule[0]
    num_steps = len(schedule) - 1

    for step in range(num_steps):
        sigma_cur, sigma_next = schedule[step], schedule[step + 1]
        active = step in active_steps

        if active and contraction is not None:
            x = contraction(x, step)

        denoised = guided(x, sigma_cur, advance=True)
        if active and dt_percentile is not None:
            denoised = dynamic_threshold(denoised, dt_percentile)
        d_cur = (x - denoised) / sigma_cur
        predicted = x + (sigma_next - sigma_cur) * d_cur

        if step < num_steps - 1:
            denoised_next = guided(
                predicted, sigma_next, advance=guidance.advance_on_corrector
            )
            d_prime = (predicted - denoised_next) / sigma_next
            x = x + (sigma_next - sigma_cur) * 0.5 * (d_cur + d_prime)
        else:
            x = predicted

    return x


# ---------------------------------------------------------------------------
# Output layout
# ---------------------------------------------------------------------------

def image_path(outdir: str, index: int, per_class: int) -> str:
    return os.path.join(
        outdir, "images", f"class{index // per_class:04d}",
        f"img{index:08d}.png",
    )


def write_manifest(path: str, total: int, per_class: int) -> None:
    with open(path, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["index", "noise_seed", "class_idx", "image"])
        for index in range(total):
            writer.writerow(
                [
                    index,
                    index,
                    index // per_class,
                    os.path.join(
                        "images", f"class{index // per_class:04d}",
                        f"img{index:08d}.png",
                    ),
                ]
            )


def git_commit() -> Optional[str]:
    try:
        return (
            subprocess.check_output(
                ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL
            )
            .decode()
            .strip()
        )
    except Exception:
        return None


def file_info(path: str) -> dict:
    return {"path": os.path.abspath(path), "bytes": os.path.getsize(path)}


def output_contains_png(outdir: str) -> bool:
    """Return whether a previous generation has left any PNG in outdir."""
    image_root = os.path.join(outdir, "images")
    if not os.path.isdir(image_root):
        return False
    return any(
        name.lower().endswith(".png")
        for _, _, names in os.walk(image_root)
        for name in names
    )


def validate_resume_config(
    outdir: str,
    method_index: int,
    method_name: str,
    total: int,
    num_classes: int,
    per_class: int,
) -> None:
    """Refuse to mix an old class layout into a resumed generation.

    This must run before config.json and manifest.csv are rewritten. A 50-class x
    1000-image run has the same 50,000 filenames as the intended 1000-class x
    50-image run, so filename existence alone cannot make --resume safe.
    """
    config_path = os.path.join(outdir, "config.json")
    if not os.path.isfile(config_path):
        raise RuntimeError(
            f"cannot safely resume {outdir}: PNGs exist but config.json is missing; "
            "use a new output directory or regenerate without --resume"
        )
    with open(config_path) as handle:
        previous = json.load(handle)
    seeds = previous.get("seeds", {})
    expected = {
        "method_index": method_index,
        "method_name": method_name,
        "num_classes": num_classes,
        "per_class": per_class,
        "index_range": [0, total],
        "output_layout": "one_directory_per_class",
    }
    actual = {
        "method_index": previous.get("method_index"),
        "method_name": previous.get("method_name"),
        "num_classes": seeds.get("num_classes"),
        "per_class": seeds.get("per_class"),
        "index_range": seeds.get("index_range"),
        "output_layout": previous.get("output", {}).get("layout"),
    }
    mismatches = [
        f"{key}: existing={actual[key]!r}, requested={value!r}"
        for key, value in expected.items()
        if actual[key] != value
    ]
    if mismatches:
        raise RuntimeError(
            "cannot safely resume because the existing run uses a different "
            "method or class layout: " + "; ".join(mismatches) + ". "
            "Use a new output directory or regenerate without --resume."
        )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate one of fourteen EDM2-S sampler variants.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "method",
        type=int,
        help="method index 0-13; see the module docstring for the mapping",
    )
    parser.add_argument("--outroot", default="/path/to/outputs/generated_50k")
    parser.add_argument("--num_classes", type=int, default=1000)
    parser.add_argument("--per_class", type=int, default=50)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--decode_batch", type=int, default=16)

    parser.add_argument(
        "--cond_pkl", default="pretrained/edm2-img512-s-2147483-0.070.pkl"
    )
    parser.add_argument(
        "--uncond_pkl", default="pretrained/edm2-img512-s-uncond-2147483-0.070.pkl"
    )
    parser.add_argument("--basis", default="edm2-img512-s-uncond/basis_0-4.pt")

    parser.add_argument("--num_steps", type=int, default=32)
    parser.add_argument("--sigma_min", type=float, default=0.002)
    parser.add_argument("--sigma_max", type=float, default=80.0)
    parser.add_argument("--rho", type=float, default=7.0)
    parser.add_argument(
        "--pc_sigma_min",
        type=float,
        default=8.28,
        help="sigma window for the contraction and dynamic thresholding; cubic "
        "damping uses --cubic_sigma_min instead",
    )
    parser.add_argument(
        "--cubic_sigma_min",
        type=float,
        default=None,
        help="restrict cubic damping to sigma above this value. Omit to use the "
        "method's own setting, which for methods 8-13 is no window at all. Passing "
        "it overrides the method and appends a suffix to the output directory, so "
        "an override can never overwrite the canonical run. For a variant you mean "
        "to keep, add a METHODS entry instead of relying on this flag",
    )

    parser.add_argument("--cfg_weight", type=float, default=4.0)
    parser.add_argument("--apg_weight", type=float, default=4.0)
    parser.add_argument("--apg_eta", type=float, default=0.0)
    parser.add_argument("--apg_radius", type=float, default=2.5)
    parser.add_argument("--apg_beta", type=float, default=-0.75)
    parser.add_argument(
        "--apg_momentum_per",
        choices=("eval", "step"),
        default="eval",
        help="see apg_guidance for why eval is the default under Heun",
    )

    parser.add_argument("--vae_name", default=None)
    parser.add_argument("--edm2_repo", default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--force_fp32", action="store_true")
    parser.add_argument(
        "--no_tf32",
        action="store_true",
        help="disable tf32 matmul; must match across all fourteen methods",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="skip indices whose PNG already exists",
    )
    parser.add_argument(
        "--limit", type=int, default=None, help="generate only the first N indices"
    )
    parser.add_argument(
        "--benchmark",
        type=int,
        default=0,
        help="time this many images, print a projection, write nothing",
    )

    args = parser.parse_args()
    if not 0 <= args.method < len(METHODS):
        parser.error(f"method must be in [0, {len(METHODS) - 1}]")
    if args.batch <= 0 or args.per_class <= 0 or args.num_classes <= 0:
        parser.error("--batch, --per_class and --num_classes must be positive")
    if (args.num_classes, args.per_class) != (
        EXPECTED_NUM_CLASSES, EXPECTED_PER_CLASS
    ):
        parser.error(
            "this 50k experiment requires exactly 1000 classes x 50 images "
            "per class; use --limit or --benchmark for a partial test"
        )
    return args


def main() -> None:
    args = parse_args()
    spec = METHODS[args.method]
    device = torch.device(args.device)
    tf32 = not args.no_tf32
    torch.backends.cuda.matmul.allow_tf32 = tf32
    torch.backends.cudnn.allow_tf32 = tf32

    total = args.num_classes * args.per_class
    print(f"method {args.method} = {spec['name']}")
    print(f"  {total} images, {args.per_class} per class over {args.num_classes} classes")

    cond_net = base.load_edm2_model(args.cond_pkl, device, name="cond")
    uncond_net = base.load_edm2_model(args.uncond_pkl, device, name="uncond")
    label_dim = int(getattr(cond_net, "label_dim", 0))
    if args.num_classes > max(label_dim, 1):
        print(
            f"error: --num_classes {args.num_classes} exceeds label_dim {label_dim}",
            file=sys.stderr,
        )
        sys.exit(2)

    channels = int(cond_net.img_channels)
    resolution = int(cond_net.img_resolution)
    latent_shape = (channels, resolution, resolution)
    flat_dim = channels * resolution * resolution

    schedule = base.build_sigma_schedule(
        args.num_steps, args.sigma_min, args.sigma_max, args.rho, device=device
    )
    cubic_sigma_min = None
    run_name = spec["name"]
    if spec["treatment"] == "cubic":
        overridden = args.cubic_sigma_min is not None
        cubic_sigma_min = (
            args.cubic_sigma_min if overridden else spec["sigma_min"]
        )
        if cubic_sigma_min is None:
            # The derived weight profile decides the placement and vanishes on its
            # own as sigma falls, so no boundary is drawn by hand.
            active_steps = list(range(1, args.num_steps))
            window = "none, every step from 1; the weight profile decides the placement"
        else:
            active_steps = resolve_active_steps(schedule, cubic_sigma_min)
            window = f"sigma > cubic_sigma_min = {cubic_sigma_min:g}"
        # A command line override must not land on top of the canonical run.
        if overridden and cubic_sigma_min != spec["sigma_min"]:
            run_name = f"{spec['name']}_sig{cubic_sigma_min:g}"
            print(
                f"  note: --cubic_sigma_min overrides the method setting "
                f"({spec['sigma_min']}), writing to {run_name} instead of "
                f"{spec['name']}"
            )
    else:
        active_steps = resolve_active_steps(schedule, args.pc_sigma_min)
        window = f"sigma > pc_sigma_min = {args.pc_sigma_min:g}"
    if spec["treatment"] != "none" and not active_steps:
        print(
            f"error: no step is active under '{window}'; the treatment would "
            "never fire",
            file=sys.stderr,
        )
        sys.exit(2)
    active_sigmas = [float(schedule[i]) for i in active_steps]
    print(f"  sigma window: {window}")
    print(
        f"  active steps ({len(active_steps)}): {active_steps[0]}..{active_steps[-1]}"
        if active_steps
        else "  active steps: none"
    )
    if active_sigmas:
        print(
            f"  active sigma range: {active_sigmas[-1]:.6f} .. {active_sigmas[0]:.6f}"
        )

    guidance_weight = (
        args.cfg_weight if spec["guidance"] == "cfg" else args.apg_weight
    )
    guidance = build_guidance(
        spec["guidance"],
        weight=guidance_weight,
        eta=args.apg_eta,
        radius=args.apg_radius,
        beta=args.apg_beta,
        momentum_per=args.apg_momentum_per,
    )

    contraction = None
    if spec["treatment"] == "ours":
        contraction = PCContraction(args.basis, spec["k"], device, flat_dim)
        print(
            f"  contraction: k={contraction.k} on PCs {contraction.selected}, "
            f"cumulative k**{len(active_steps)} = "
            f"{contraction.k ** len(active_steps):.6f}"
        )
    elif spec["treatment"] == "cubic":
        contraction = CubicPCDamping(
            args.basis, spec["z_max"], device, flat_dim, schedule, active_steps
        )
        print(
            f"  cubic damping: z_max={contraction.z_max} "
            f"(alpha={contraction.alpha:.6f}, W=1) on PCs {contraction.selected}"
        )
        print(
            f"  sigma of peak weight per PC: "
            f"{[round(float(v) ** 0.5, 2) for v in contraction.eigenvalues]}"
        )
        print(f"  reference sigma: {contraction.reference_sigma:.6f}")
    dt_percentile = spec["percentile"] if spec["treatment"] == "dt" else None
    if dt_percentile is not None:
        print(f"  dynamic thresholding: p={dt_percentile:g} at {len(active_steps)} steps")

    encoder = base.load_edm2_encoder(args.edm2_repo, args.vae_name, device)
    print("  EDM2 VAE decoder loaded")

    # ---------------- benchmark ----------------
    if args.benchmark > 0:
        n = min(args.benchmark, args.batch)
        indices = list(range(n))
        noise = make_initial_noise(indices, latent_shape, device)
        torch.cuda.synchronize() if device.type == "cuda" else None
        start = time.time()
        latents = sample_batch(
            cond_net, uncond_net, noise, [i // args.per_class for i in indices],
            schedule, guidance, frozenset(active_steps), contraction,
            dt_percentile, args.force_fp32,
        )
        images = encoder.decode(latents.to(torch.float32))
        torch.cuda.synchronize() if device.type == "cuda" else None
        elapsed = time.time() - start
        per_image = elapsed / n
        print(
            f"\nbenchmark: {n} images in {elapsed:.2f}s = {per_image:.3f}s/image\n"
            f"  this method, {total} images: {per_image * total / 3600:.2f} GPU-hours\n"
            f"  one method per GPU in parallel: "
            f"{per_image * total / 3600:.2f} wall-clock hours\n"
            f"  decoded image dtype={images.dtype} shape={tuple(images.shape)}"
        )
        return

    # ---------------- output setup ----------------
    outdir = os.path.join(args.outroot, run_name)
    if args.resume and output_contains_png(outdir):
        validate_resume_config(
            outdir, args.method, spec["name"], total,
            args.num_classes, args.per_class,
        )
    os.makedirs(outdir, exist_ok=True)
    for class_idx in range(args.num_classes):
        os.makedirs(
            os.path.join(outdir, "images", f"class{class_idx:04d}"),
            exist_ok=True,
        )

    config = {
        "experiment": "50k metric comparison, EDM2-S ImageNet-512",
        "method_index": args.method,
        "method_name": spec["name"],
        "run_name": run_name,
        "status": "running",
        "model": {
            "cond": file_info(args.cond_pkl),
            "uncond": file_info(args.uncond_pkl),
            "img_channels": channels,
            "img_resolution": resolution,
            "label_dim": label_dim,
            "note": (
                "EMA 0.070 for both branches. The uncond PC basis was computed "
                "from this uncond checkpoint, so changing the EMA would require "
                "recomputing the basis."
            ),
        },
        "guidance": guidance.config(),
        "treatment": (
            contraction.config()
            if contraction is not None
            else (
                {"kind": "dynamic_thresholding", "percentile": dt_percentile}
                if dt_percentile is not None
                else {"kind": "none"}
            )
        ),
        "activation": {
            "policy": (
                "one activation per step; contraction and cubic damping on the state "
                "entering the step, dynamic thresholding on that step's predictor "
                "prediction only; step 0 excluded so the initial noise is never "
                "modified"
            ),
            "sigma_window": window,
            "pc_sigma_min": (
                None if spec["treatment"] == "cubic" else args.pc_sigma_min
            ),
            "cubic_sigma_min": cubic_sigma_min,
            "cubic_sigma_min_source": (
                None
                if spec["treatment"] != "cubic"
                else (
                    "command line override"
                    if args.cubic_sigma_min is not None
                    else "method table"
                )
            ),
            "sigma_window_note": (
                "cubic damping reads cubic_sigma_min, the other treatments read "
                "pc_sigma_min. null cubic_sigma_min means no window: the weight "
                "profile places the dose and vanishes at low sigma on its own"
            ),
            "steps": active_steps,
            "n_activations": len(active_steps),
            "sigmas": active_sigmas,
            "cumulative_gain": (
                contraction.k ** len(active_steps)
                if isinstance(contraction, PCContraction)
                else None
            ),
            "cumulative_gain_note": (
                "null for cubic damping: the gain depends on the sample, so the "
                "realized dose is in treatment_stats rather than known in advance"
            ),
        },
        "sampler": {
            "kind": "deterministic Heun, no churn (EDM2 default)",
            "num_steps": args.num_steps,
            "sigma_min": args.sigma_min,
            "sigma_max": args.sigma_max,
            "rho": args.rho,
            "state_dtype": "float64",
            "network_dtype": "float32",
            "force_fp32": bool(args.force_fp32),
            "tf32": tf32,
            "denoiser_calls_per_image": 2 * (args.num_steps - 1) + 1,
        },
        "output": {
            "layout": "one_directory_per_class",
            "class_directory_pattern": "images/class{class_idx:04d}",
            "images_per_class_directory": args.per_class,
        },
        "seeds": {
            "mapping": "class_idx = index // per_class, noise_seed = index",
            "index_range": [0, total],
            "num_classes": args.num_classes,
            "per_class": args.per_class,
            "noise": (
                "torch.Generator(device='cpu').manual_seed(seed), float32 randn "
                "promoted to float64, multiplied by sigma_max"
            ),
            "shared_across_methods": True,
        },
        "env": {
            "git_commit": git_commit(),
            "torch": torch.__version__,
            "host": socket.gethostname(),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
    }
    config_path = os.path.join(outdir, "config.json")
    with open(config_path, "w") as handle:
        json.dump(config, handle, indent=2)
    write_manifest(os.path.join(outdir, "manifest.csv"), total, args.per_class)

    # ---------------- generation ----------------
    indices = list(range(total if args.limit is None else min(args.limit, total)))
    if args.resume:
        before = len(indices)
        indices = [i for i in indices if not os.path.isfile(image_path(outdir, i, args.per_class))]
        print(f"  resume: {before - len(indices)} already present, {len(indices)} to go")

    active_frozen = frozenset(active_steps)
    start = time.time()
    done = 0
    for a in range(0, len(indices), args.batch):
        chunk = indices[a : a + args.batch]
        noise = make_initial_noise(chunk, latent_shape, device)
        latents = sample_batch(
            cond_net,
            uncond_net,
            noise,
            [i // args.per_class for i in chunk],
            schedule,
            guidance,
            active_frozen,
            contraction,
            dt_percentile,
            args.force_fp32,
        )
        images = latents.to(torch.float32)
        out_uint8 = []
        for b in range(0, images.shape[0], args.decode_batch):
            decoded = encoder.decode(images[b : b + args.decode_batch])
            if decoded.dtype != torch.uint8:
                raise TypeError(
                    f"expected uint8 from the VAE decoder, got {decoded.dtype}"
                )
            out_uint8.append(decoded.permute(0, 2, 3, 1).cpu().numpy())
        out_uint8 = np.concatenate(out_uint8, axis=0)

        for row, index in enumerate(chunk):
            PIL.Image.fromarray(out_uint8[row], "RGB").save(
                image_path(outdir, index, args.per_class)
            )

        done += len(chunk)
        if (a // args.batch) % 20 == 0 or done == len(indices):
            rate = done / max(time.time() - start, 1e-9)
            remaining = (len(indices) - done) / max(rate, 1e-9)
            print(
                f"  {done}/{len(indices)}  {rate:.2f} img/s  "
                f"eta {remaining / 3600:.2f} h",
                flush=True,
            )

    elapsed = time.time() - start
    config["status"] = "complete"
    config["env"]["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    config["env"]["generated_this_run"] = done
    config["env"]["seconds_this_run"] = round(elapsed, 1)
    config["guidance_stats"] = guidance.stats()
    if contraction is not None:
        config["treatment_stats"] = contraction.stats()
    with open(config_path, "w") as handle:
        json.dump(config, handle, indent=2)
    print(f"done: {done} images in {elapsed / 3600:.2f} h -> {outdir}")


if __name__ == "__main__":
    main()

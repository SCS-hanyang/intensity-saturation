#!/usr/bin/env python3
"""
generate_cfg_linear_data_edm2.py
================================

Paired (regular-CFG, linear-CFG) sample generation from the EDM2 latent
ImageNet-512 models, for the CPC / mean-shift study. This is the EDM2 port of
generate_cfg_linear_data.py; the sampling math is unchanged, only the model
loading, precision handling, and output semantics (latent space) differ.

For each class and each CFG weight w, this saves
    - xt_sigma_low : the latent state x_t at sigma ~= sigma_low (default 8.28)
    - cfg_final    : the regular-CFG final latent (sigma -> 0)
    - linear_final : the linear-CFG  final latent (sigma -> 0)

--------------------------------------------------------------------------
Models  (NVlabs/edm2, ImageNet-512 latent, S-config, post-hoc EMA sigma_rel=0.070)
--------------------------------------------------------------------------
    cond   : pretrained/edm2-img512-s-2147483-0.070.pkl          (label_dim = 1000)
    uncond : pretrained/edm2-img512-s-uncond-2147483-0.070.pkl   (label_dim = 0)

Loaded like the released EDM2 pickles: pickle.load -> dict, take data['ema']
(then ['net'] / ['model'] as fallbacks). The EDM2 Precond is callable as
net(x, sigma, class_labels, force_fp32=...) and returns the denoised estimate
D(x; sigma, c) in the *same normalized latent space* as x (4x64x64 for img512).

IMPORTANT: EDM2 pickles reference classes from `training.networks_edm2` and
`torch_utils`; run from the NVlabs/edm2 repo root or put it on PYTHONPATH, else
unpickling fails. EDM2 runs its UNet trunk in fp16 by default; pass
--force_fp32 if you want fully fp32 denoiser evaluations (slower, but cleaner
for covariance / CPC precision). The outer Heun integration is always fp64.

--------------------------------------------------------------------------
Latent space (NOT pixels)
--------------------------------------------------------------------------
xt_sigma_low / cfg_final / linear_final are EDM2-normalized VAE latents of
shape (C, H, W) = (net.img_channels, net.img_resolution, net.img_resolution),
i.e. (4, 64, 64) for img512-s. They are NOT RGB images. To view them or to run
RGB-domain artifact analysis (black background detection, saturation), decode
each latent through the matching Stability VAE encoder used by EDM2
(training.encoders.StabilityVAEEncoder.decode). Decoding is intentionally left
out of this script so the core is self-contained and self-testable without the
VAE; covariance / CPC analysis runs directly on the saved latents.

--------------------------------------------------------------------------
CFG convention
--------------------------------------------------------------------------
The user-specified schedule is on the *score* form
        s_uncond + w * (s_cond - s_uncond).
Because score = (D - x)/sigma^2 is affine in the denoiser output, this is
*exactly equivalent* to combining on the denoiser:
        D_cfg = D_uncond + w * (D_cond - D_uncond).
This is byte-for-byte EDM2's own guidance, which is written as
        ref_denoised.lerp(denoised, guidance) = D_uncond + guidance*(D_cond - D_uncond),
so w here == EDM2's `guidance`.
    w = 0  -> pure unconditional
    w = 1  -> pure conditional (no guidance)
    w > 1  -> guided
Note EDM2 img512-s reaches comparable guidance strength at much lower w than the
EDM ImageNet-64 study (typical EDM2 guidance ~1.2-2.0); push w higher to induce
mean-shift / CPC artifacts.

--------------------------------------------------------------------------
Regular vs linear CFG
--------------------------------------------------------------------------
    regular CFG : weight w at *every* step.
    linear  CFG : weight w while sigma > sigma_low (the high-noise "linear
                  regime"), pure conditional (w = 1) once sigma <= sigma_low.
                  -> matches the deep-model "linear CFG" of Section 4 /
                     footnote 2 in Li, Wang, Qu (NeurIPS 2025).

Let k_low = step index whose schedule sigma is closest to sigma_low.
    xt_sigma_low = state x entering step k_low  (i.e. x at sigma = t_steps[k_low]).
The trajectory for steps 0 .. k_low-1 (all sigma > sigma_low) uses weight w and
is IDENTICAL for both modes, so it is computed once and then forked:
    - regular : steps k_low .. N-1 with weight w
    - linear  : steps k_low .. N-1 with weight 1 (conditional)
Hence xt_sigma_low is byte-identical across the two modes; it is computed once
(shared phase) and written into BOTH mode folders so each (mode, weight) folder
is self-contained.

--------------------------------------------------------------------------
Output layout  (idx is NOT zero-padded: class_0, class_207, class_504)
--------------------------------------------------------------------------
    <outdir>/class_<idx>/<subdir>/
        config.json
        cfg/                       # regular CFG
            w1/   xt_sigma_low.npy  final.npy  meta.json
            w2/   ...
        linear/                    # linear CFG
            w1/   ...
    (cfg/w*/xt_sigma_low.npy == linear/w*/xt_sigma_low.npy by construction)

Multi-GPU: pass a subset of classes to --classes and pin the process to one GPU
(e.g. CUDA_VISIBLE_DEVICES=0 ... --classes 207 504  /  CUDA_VISIBLE_DEVICES=1 ... --classes 817 947).
The 512-s model is far larger than EDM ImageNet-64; reduce --batch_size (e.g. 16-32).

Example
-------
    CUDA_VISIBLE_DEVICES=0 XFORMERS_DISABLED=1 uv run python generate_cfg_linear_data_edm2.py \
        --classes 207 504 817 947 \
        --cond_pkl  pretrained/edm2-img512-s-2147483-0.070.pkl \
        --uncond_pkl pretrained/edm2-img512-s-uncond-2147483-0.070.pkl \
        --outdir /path/to/outputs/Covariance_ImageNetGenerated \
        --n_samples 10000 --batch_size 32 --store_dtype float32 --skip_existing

Self-test (no GPU / no models needed):
    python generate_cfg_linear_data_edm2.py --self_test
"""

import os
import sys
import json
import time
import pickle
import argparse
from typing import Optional, List, Tuple

import numpy as np
import torch


# ===========================================================================
# 1.  EDM sigma schedule (identical to EDM/EDM2; rho=7, sigma_max=80)
# ===========================================================================

def build_sigma_schedule(num_steps: int, sigma_min: float, sigma_max: float,
                         rho: float, round_fn=None,
                         device='cpu') -> torch.Tensor:
    """Karras et al. (2022) eq.5 schedule; returns t_steps of length num_steps+1
    (last entry = 0). Optionally rounds with the network's round_sigma."""
    step_idx = torch.arange(num_steps, dtype=torch.float64, device=device)
    t_steps = (sigma_max ** (1 / rho)
               + step_idx / (num_steps - 1)
               * (sigma_min ** (1 / rho) - sigma_max ** (1 / rho))) ** rho
    if round_fn is not None:
        t_steps = round_fn(t_steps)
    t_steps = torch.cat([t_steps, torch.zeros_like(t_steps[:1])])  # sigma_N = 0
    return t_steps


def nearest_step_to_sigma(t_steps: torch.Tensor, sigma_low: float) -> int:
    """Index k in [0, num_steps] whose schedule sigma is closest to sigma_low.
    We only consider strictly-positive sigmas (exclude the final 0)."""
    sig = t_steps[:-1]  # drop the trailing 0
    k = int(torch.argmin((sig - sigma_low).abs()).item())
    return k


# ===========================================================================
# 2.  Guided denoiser + Heun stepper
# ===========================================================================

@torch.no_grad()
def guided_denoise(x: torch.Tensor, sigma, weight: float,
                   cond_net, uncond_net, labels: Optional[torch.Tensor],
                   force_fp32: bool = False) -> torch.Tensor:
    """D_cfg = D_uncond + w (D_cond - D_uncond), in float64.
    Skips the unneeded forward pass for w == 0 (uncond only) and w == 1 (cond only).
    `force_fp32` is forwarded to the EDM2 Precond so the UNet runs in fp32."""
    x32 = x.to(torch.float32)
    if weight == 0.0:
        return uncond_net(x32, sigma, None, force_fp32=force_fp32).to(torch.float64)
    Dc = cond_net(x32, sigma, labels, force_fp32=force_fp32).to(torch.float64)
    if weight == 1.0:
        return Dc
    Du = uncond_net(x32, sigma, None, force_fp32=force_fp32).to(torch.float64)
    return Du + weight * (Dc - Du)


@torch.no_grad()
def heun_steps(x: torch.Tensor, start: int, end: int, t_steps: torch.Tensor,
               weight: float, cond_net, uncond_net,
               labels: Optional[torch.Tensor], num_steps: int,
               force_fp32: bool = False) -> torch.Tensor:
    """Deterministic EDM Heun (2nd order, no churn). Processes steps [start, end).
    Does NOT mutate the input tensor `x`. The corrector is skipped only on the
    very last global step (i == num_steps-1, where sigma_next = 0)."""
    for i in range(start, end):
        t_cur = t_steps[i]
        t_next = t_steps[i + 1]
        x_cur = x

        denoised = guided_denoise(x_cur, t_cur, weight, cond_net, uncond_net,
                                  labels, force_fp32)
        d_cur = (x_cur - denoised) / t_cur
        x_next = x_cur + (t_next - t_cur) * d_cur

        if i < num_steps - 1:  # 2nd-order correction
            denoised2 = guided_denoise(x_next, t_next, weight, cond_net, uncond_net,
                                       labels, force_fp32)
            d_prime = (x_next - denoised2) / t_next
            x_next = x_cur + (t_next - t_cur) * 0.5 * (d_cur + d_prime)

        x = x_next
    return x


# ===========================================================================
# 3.  Deterministic per-sample initial noise (matches the covariance script)
# ===========================================================================

def make_latents_from_seeds(seeds: List[int], shape, device) -> torch.Tensor:
    """i-th sample uses seed seeds[i], CPU generator -> identical noise across
    models / GPUs / weights / modes (paired comparison)."""
    latents = torch.empty((len(seeds),) + tuple(shape), device=device, dtype=torch.float64)
    for i, s in enumerate(seeds):
        g = torch.Generator(device='cpu').manual_seed(int(s))
        latents[i] = torch.randn(shape, generator=g).to(device=device, dtype=torch.float64)
    return latents


# ===========================================================================
# 4.  Model loading (EDM2)
# ===========================================================================

def load_edm2_model(path: str, device: torch.device):
    if not os.path.isfile(path):
        raise FileNotFoundError(f'Model pickle not found: {path}')
    print(f'  loading {os.path.basename(path)} ...')
    try:
        with open(path, 'rb') as f:
            data = pickle.load(f)
    except (ImportError, ModuleNotFoundError) as e:
        raise RuntimeError(
            f'Cannot unpickle {path}. EDM2 pickles store classes from '
            f'`training.networks_edm2` / `torch_utils`; run from the NVlabs/edm2 '
            f'repo root or put it on PYTHONPATH.\nOriginal error: {e}')
    if isinstance(data, dict):
        for key in ('ema', 'net', 'model'):
            if key in data:
                net = data[key]
                break
        else:
            raise KeyError(f'No model object in pickle. Keys = {list(data.keys())}')
    else:
        net = data
    net = net.to(device).eval().requires_grad_(False)
    print(f'    img_resolution={net.img_resolution}  img_channels={net.img_channels}  '
          f'label_dim={getattr(net, "label_dim", 0)}  (EDM2 latent)')
    return net


# ===========================================================================
# 5.  One (class, weight) generation -> xt + cfg_final + linear_final
# ===========================================================================

@torch.no_grad()
def generate_one_weight(
    cond_net, uncond_net,
    class_idx: int, weight: float,
    seeds: List[int], batch_size: int,
    t_steps: torch.Tensor, k_low: int, num_steps: int,
    device: torch.device, store_dtype: np.dtype,
    do_cfg: bool, do_linear: bool,
    force_fp32: bool = False,
) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
    """Returns (xt, cfg_final or None, linear_final or None) as numpy arrays
    (N, C, H, W) in `store_dtype`."""
    C = int(cond_net.img_channels)
    H = W = int(cond_net.img_resolution)
    label_dim = int(getattr(cond_net, 'label_dim', 0))
    if label_dim > 0 and not (0 <= class_idx < label_dim):
        raise ValueError(f'class_idx={class_idx} out of range for label_dim={label_dim}')

    N = len(seeds)
    xt_out = np.empty((N, C, H, W), dtype=store_dtype)
    cfg_out = np.empty((N, C, H, W), dtype=store_dtype) if do_cfg else None
    lin_out = np.empty((N, C, H, W), dtype=store_dtype) if do_linear else None

    # w == 1 -> cfg and linear are identical everywhere; compute once.
    w1_identical = (weight == 1.0)

    for start in range(0, N, batch_size):
        bs_seeds = seeds[start:start + batch_size]
        bs = len(bs_seeds)
        latents = make_latents_from_seeds(bs_seeds, (C, H, W), device)

        if label_dim > 0:
            labels = torch.zeros(bs, label_dim, device=device, dtype=torch.float32)
            labels[:, class_idx] = 1.0
        else:
            labels = None  # (cond model is expected to be conditional; this is a guard)

        # ---- shared high-sigma phase: steps [0, k_low) with weight w ----
        x0 = latents * t_steps[0]
        xt = heun_steps(x0, 0, k_low, t_steps, weight,
                        cond_net, uncond_net, labels, num_steps, force_fp32)
        xt_out[start:start + bs] = xt.detach().cpu().numpy().astype(store_dtype)

        # ---- forks: steps [k_low, num_steps) ----
        if do_cfg:
            cfg_final = heun_steps(xt, k_low, num_steps, t_steps, weight,
                                   cond_net, uncond_net, labels, num_steps, force_fp32)
            cfg_out[start:start + bs] = cfg_final.detach().cpu().numpy().astype(store_dtype)

        if do_linear:
            if w1_identical and do_cfg:
                lin_out[start:start + bs] = cfg_out[start:start + bs]
            else:
                lin_final = heun_steps(xt, k_low, num_steps, t_steps, 1.0,
                                       cond_net, uncond_net, labels, num_steps, force_fp32)
                lin_out[start:start + bs] = lin_final.detach().cpu().numpy().astype(store_dtype)

    return xt_out, cfg_out, lin_out


# ===========================================================================
# 6.  Driver
# ===========================================================================

def weight_tag(w: float) -> str:
    return f'w{w:g}'


def mode_weight_dir(class_dir: str, mode: str, w: float) -> str:
    """class_dir/<mode>/w<w>/   (mode in {'cfg','linear'})."""
    return os.path.join(class_dir, mode, weight_tag(w))


def files_for(mode_dir: str):
    """Each (mode, weight) folder is self-contained: xt @ sigma_low + final."""
    return {
        'xt':    os.path.join(mode_dir, 'xt_sigma_low.npy'),
        'final': os.path.join(mode_dir, 'final.npy'),
        'meta':  os.path.join(mode_dir, 'meta.json'),
    }


def run(args):
    device = torch.device(args.device)
    store_dtype = np.dtype(args.store_dtype)

    print('=== Loading EDM2 models ===============================')
    cond_net = load_edm2_model(args.cond_pkl, device)
    uncond_net = load_edm2_model(args.uncond_pkl, device)
    if int(getattr(cond_net, 'label_dim', 0)) == 0:
        print('  [warn] cond model reports label_dim=0 (expected 1000 for ImageNet). '
              'Conditional passes will be unconditional!')
    if int(getattr(uncond_net, 'label_dim', 0)) != 0:
        print('  [warn] uncond model reports label_dim!=0; it will be called with '
              'class_labels=None (treated as unconditional).')

    # schedule (rounded with the conditional net, used as the primary)
    round_fn = cond_net.round_sigma if hasattr(cond_net, 'round_sigma') else None
    t_steps = build_sigma_schedule(args.num_steps, args.sigma_min, args.sigma_max,
                                   args.rho, round_fn=round_fn, device=device)
    k_low = nearest_step_to_sigma(t_steps, args.sigma_low)
    sigma_low_actual = float(t_steps[k_low].item())
    print(f'  sigma schedule: {args.num_steps} steps, '
          f'sigma in [{float(t_steps[-2]):.4f}, {float(t_steps[0]):.2f}]')
    print(f'  sigma_low target={args.sigma_low}  ->  step k_low={k_low}  '
          f'sigma_actual={sigma_low_actual:.4f}')
    print(f'  force_fp32 denoiser = {args.force_fp32}')

    seeds = list(range(args.seed_offset, args.seed_offset + args.n_samples))
    do_cfg = args.modes in ('both', 'cfg')
    do_linear = args.modes in ('both', 'linear')

    for class_idx in args.classes:
        class_dir = os.path.join(args.outdir, f'class_{class_idx}', args.subdir)
        os.makedirs(class_dir, exist_ok=True)

        # top-level config for this class
        cfg_doc = {
            'class_idx': class_idx,
            'framework': 'edm2',
            'domain': 'latent (EDM2-normalized VAE latents; NOT RGB)',
            'cond_model': os.path.basename(args.cond_pkl),
            'uncond_model': os.path.basename(args.uncond_pkl),
            'cond_model_path': os.path.abspath(args.cond_pkl),
            'uncond_model_path': os.path.abspath(args.uncond_pkl),
            'sampler': 'edm_heun_2nd_order_deterministic (no churn)',
            'force_fp32_denoiser': bool(args.force_fp32),
            'num_steps': args.num_steps,
            'sigma_min': args.sigma_min, 'sigma_max': args.sigma_max, 'rho': args.rho,
            'sigma_low_target': args.sigma_low,
            'sigma_low_actual': sigma_low_actual,
            'k_low_step_index': k_low,
            'cfg_weights': args.weights,
            'guidance_form': 'D_uncond + w*(D_cond - D_uncond)  (== EDM2 ref.lerp(D_cond, w); == score form s_uncond + w(s_cond - s_uncond))',
            'regular_cfg': 'weight w at every step',
            'linear_cfg': f'weight w for sigma > sigma_low (steps 0..{k_low-1}); '
                          f'conditional (w=1) for sigma <= sigma_low (steps {k_low}..{args.num_steps-1})',
            'xt_note': 'state at sigma=sigma_low (entering step k_low). Saved under '
                       'BOTH cfg/ and linear/ so each (mode,weight) folder is '
                       'self-contained; the two copies are byte-identical because '
                       'sigma>sigma_low steps use weight w in both modes.',
            'n_samples': args.n_samples,
            'seed_offset': args.seed_offset,
            'seeds': {'start': seeds[0], 'end': seeds[-1], 'n': len(seeds)},
            'store_dtype': str(store_dtype),
            'latent_range': 'EDM2-normalized latent; decode via StabilityVAEEncoder.decode for RGB',
            'shape': [args.n_samples, int(cond_net.img_channels),
                      int(cond_net.img_resolution), int(cond_net.img_resolution)],
            'created_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        }
        with open(os.path.join(class_dir, 'config.json'), 'w') as f:
            json.dump(cfg_doc, f, indent=2)

        print(f'\n################  class_{class_idx}  ################')
        for w in args.weights:
            cfg_dir = mode_weight_dir(class_dir, 'cfg', w)
            lin_dir = mode_weight_dir(class_dir, 'linear', w)
            fp_cfg = files_for(cfg_dir)
            fp_lin = files_for(lin_dir)

            # base the skip decision on each mode's final.npy (the expensive output);
            # xt is a free byproduct of the shared high-sigma phase.
            need_cfg = do_cfg and not (args.skip_existing and os.path.exists(fp_cfg['final']))
            need_lin = do_linear and not (args.skip_existing and os.path.exists(fp_lin['final']))
            if not (need_cfg or need_lin):
                print(f'  [skip] {weight_tag(w)} (cfg & linear finals exist)')
                continue

            t0 = time.time()
            xt, cfg_final, lin_final = generate_one_weight(
                cond_net, uncond_net, class_idx, float(w), seeds, args.batch_size,
                t_steps, k_low, args.num_steps, device, store_dtype,
                do_cfg=need_cfg, do_linear=need_lin, force_fp32=args.force_fp32,
            )

            meta_common = {
                'class_idx': class_idx, 'weight': float(w),
                'framework': 'edm2', 'domain': 'latent',
                'sigma_low_actual': sigma_low_actual, 'k_low_step_index': k_low,
                'n_samples': args.n_samples, 'store_dtype': str(store_dtype),
                'force_fp32_denoiser': bool(args.force_fp32),
                'cfg_equals_linear': (float(w) == 1.0),
                'xt_identical_across_modes': True,
                'files': ['xt_sigma_low.npy', 'final.npy'],
            }
            if need_cfg:
                os.makedirs(cfg_dir, exist_ok=True)
                np.save(fp_cfg['xt'], xt)            # xt for regular CFG
                np.save(fp_cfg['final'], cfg_final)
                with open(fp_cfg['meta'], 'w') as f:
                    json.dump({**meta_common, 'mode': 'cfg'}, f, indent=2)
            if need_lin:
                os.makedirs(lin_dir, exist_ok=True)
                np.save(fp_lin['xt'], xt)            # xt for linear CFG (same array)
                np.save(fp_lin['final'], lin_final)
                with open(fp_lin['meta'], 'w') as f:
                    json.dump({**meta_common, 'mode': 'linear'}, f, indent=2)

            dt = time.time() - t0
            print(f'  [done] {weight_tag(w)}  ({dt:.1f}s)  '
                  f"cfg{'OK' if need_cfg else '.'}(xt+final) "
                  f"linear{'OK' if need_lin else '.'}(xt+final)")

    print('\nAll requested classes complete.')


# ===========================================================================
# 7.  Self-test (stub optimal-linear denoisers; no GPU / models required)
# ===========================================================================

class StubDenoiser:
    """Mimics an EDM2 Precond with an optimal *diagonal* linear denoiser
    D(x; sigma, c) = mu + (lam / (lam + sigma^2)) * (x - mu).
    Accepts the EDM2-style force_fp32 kwarg (and ignores any other kwargs)."""
    def __init__(self, res=8, ch=4, label_dim=0, seed=0, mu_scale=0.3, lam_scale=0.6):
        self.img_resolution = res
        self.img_channels = ch
        self.label_dim = label_dim
        D = ch * res * res
        g = torch.Generator().manual_seed(seed)
        self.lam = (torch.rand(D, generator=g) * lam_scale + 0.05).reshape(ch, res, res).double()
        self.mu = (torch.randn(D, generator=g) * mu_scale).reshape(ch, res, res).double()

    def round_sigma(self, s):
        return torch.as_tensor(s, dtype=torch.float64)

    def to(self, *a, **k):
        return self

    def eval(self):
        return self

    def requires_grad_(self, *_):
        return self

    def __call__(self, x, sigma, class_labels=None, force_fp32=False, **kwargs):
        sig = float(sigma)
        coef = self.lam / (self.lam + sig ** 2)
        return (self.mu + coef * (x.double() - self.mu)).to(x.dtype)


def _plain_heun(net, latents, t_steps, num_steps, labels=None):
    """Reference no-guidance Heun for cross-checking."""
    x = latents.double() * t_steps[0]
    for i in range(num_steps):
        t_cur, t_next = t_steps[i], t_steps[i + 1]
        x_cur = x
        den = net(x_cur.float(), t_cur, labels).double()
        d = (x_cur - den) / t_cur
        x_next = x_cur + (t_next - t_cur) * d
        if i < num_steps - 1:
            den2 = net(x_next.float(), t_next, labels).double()
            dp = (x_next - den2) / t_next
            x_next = x_cur + (t_next - t_cur) * 0.5 * (d + dp)
        x = x_next
    return x


def self_test():
    print('=== SELF-TEST (stub EDM2-style denoisers) ===')
    device = torch.device('cpu')
    res, ch, num_steps = 8, 4, 8          # ch=4 to mirror EDM2 latent channels
    sigma_min, sigma_max, rho = 0.002, 80.0, 7.0
    sigma_low = 8.28
    cond = StubDenoiser(res, ch, label_dim=10, seed=1, mu_scale=0.4)
    uncond = StubDenoiser(res, ch, label_dim=0, seed=2, mu_scale=0.1)

    t_steps = build_sigma_schedule(num_steps, sigma_min, sigma_max, rho,
                                   round_fn=cond.round_sigma)
    k_low = nearest_step_to_sigma(t_steps, sigma_low)
    print(f'  schedule sigmas: {[round(float(s),3) for s in t_steps[:-1]]}')
    print(f'  k_low={k_low}  sigma_actual={float(t_steps[k_low]):.4f}')

    # (a) k_low really is the closest step to sigma_low
    diffs = (t_steps[:-1] - sigma_low).abs()
    assert int(diffs.argmin()) == k_low
    assert diffs[k_low] <= diffs.min() + 1e-9
    print('  [a] k_low = argmin |sigma - sigma_low|                         OK')

    N, bs = 12, 4
    seeds = list(range(100, 100 + N))

    # (b) determinism + structural invariants across weights (incl. force_fp32 path)
    for w in [0.0, 1.0, 3.0, 7.0]:
        xt1, cfg1, lin1 = generate_one_weight(cond, uncond, 5, w, seeds, bs,
                                              t_steps, k_low, num_steps, device,
                                              np.float64, True, True, force_fp32=True)
        xt2, cfg2, lin2 = generate_one_weight(cond, uncond, 5, w, seeds, bs,
                                              t_steps, k_low, num_steps, device,
                                              np.float64, True, True, force_fp32=False)
        # determinism (force_fp32 must not change the stub result)
        assert np.allclose(xt1, xt2) and np.allclose(cfg1, cfg2) and np.allclose(lin1, lin2)
        # w==1 -> cfg == linear exactly
        if w == 1.0:
            assert np.allclose(cfg1, lin1), 'w=1 cfg should equal linear'
        # w!=1 -> cfg and linear should differ (guidance vs conditional below sigma_low)
        else:
            assert not np.allclose(cfg1, lin1), f'w={w} cfg and linear should differ below sigma_low'
    print('  [b] determinism; force_fp32 invariant; w=1->cfg==linear; w!=1->differ OK')

    # (c) xt is identical whether we ask for cfg-only or linear-only (shared phase)
    xt_c, cfg_c, _ = generate_one_weight(cond, uncond, 5, 5.0, seeds, bs,
                                         t_steps, k_low, num_steps, device,
                                         np.float64, True, False)
    xt_l, _, lin_l = generate_one_weight(cond, uncond, 5, 5.0, seeds, bs,
                                         t_steps, k_low, num_steps, device,
                                         np.float64, False, True)
    assert np.allclose(xt_c, xt_l), 'xt must be shared/identical across modes'
    print('  [c] xt_sigma_low identical for cfg-only vs linear-only          OK')

    # (d) w=0 regular CFG == pure unconditional Heun (full trajectory)
    xt0, cfg0, lin0 = generate_one_weight(cond, uncond, 5, 0.0, seeds, bs,
                                          t_steps, k_low, num_steps, device,
                                          np.float64, True, True)
    lat = make_latents_from_seeds(seeds, (ch, res, res), device)
    ref_uncond = _plain_heun(uncond, lat, t_steps, num_steps, labels=None).cpu().numpy()
    assert np.allclose(cfg0, ref_uncond, atol=1e-9), 'w=0 cfg should be pure unconditional'
    # and linear w=0 must NOT equal pure uncond (it switches to cond below sigma_low)
    assert not np.allclose(lin0, ref_uncond), 'w=0 linear should diverge below sigma_low'
    print('  [d] w=0 regular == pure unconditional;  w=0 linear diverges     OK')

    # (e) w=1 regular CFG == pure conditional Heun
    labels = torch.zeros(N, cond.label_dim); labels[:, 5] = 1.0
    ref_cond = _plain_heun(cond, lat, t_steps, num_steps, labels=labels).cpu().numpy()
    xt1, cfg1, lin1 = generate_one_weight(cond, uncond, 5, 1.0, seeds, bs,
                                          t_steps, k_low, num_steps, device,
                                          np.float64, True, True)
    assert np.allclose(cfg1, ref_cond, atol=1e-9), 'w=1 cfg should be pure conditional'
    print('  [e] w=1 regular == pure conditional                             OK')

    # (f) full driver write/skip path on tmp dir
    import tempfile, shutil
    tmp = tempfile.mkdtemp()
    try:
        class A: pass
        a = A()
        a.__dict__.update(dict(
            device='cpu', store_dtype='float16', cond_pkl='X', uncond_pkl='Y',
            num_steps=num_steps, sigma_min=sigma_min, sigma_max=sigma_max, rho=rho,
            sigma_low=sigma_low, n_samples=N, seed_offset=100, batch_size=bs,
            weights=[0, 1, 3], modes='both', outdir=tmp, subdir='cfg_samples',
            classes=[5, 9], skip_existing=False, force_fp32=False))
        # monkeypatch loader
        global load_edm2_model
        _orig = load_edm2_model
        load_edm2_model = lambda p, d: (cond if 'X' in p else uncond)
        run(a)
        load_edm2_model = _orig
        # check files + shapes + dtype  (mode-first layout)
        cfg_w3 = os.path.join(tmp, 'class_5', 'cfg_samples', 'cfg', 'w3')
        lin_w3 = os.path.join(tmp, 'class_5', 'cfg_samples', 'linear', 'w3')
        xt_c = np.load(os.path.join(cfg_w3, 'xt_sigma_low.npy'))
        xt_l = np.load(os.path.join(lin_w3, 'xt_sigma_low.npy'))
        assert xt_c.shape == (N, ch, res, res) and xt_c.dtype == np.float16
        assert os.path.exists(os.path.join(cfg_w3, 'final.npy'))
        assert os.path.exists(os.path.join(lin_w3, 'final.npy'))
        assert np.array_equal(xt_c, xt_l), 'xt must be saved+identical under cfg/ and linear/'
        cfg_doc = json.load(open(os.path.join(tmp, 'class_9', 'cfg_samples', 'config.json')))
        assert cfg_doc['framework'] == 'edm2' and 'latent' in cfg_doc['domain']
        # class dir uses NO zero-padding
        assert os.path.isdir(os.path.join(tmp, 'class_9'))
        assert not os.path.isdir(os.path.join(tmp, 'class_09'))
        assert not os.path.isdir(os.path.join(tmp, 'class_009'))
        print('  [f] cfg/ & linear/ each hold xt+final (no pad), xt identical    OK')
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    print('=== ALL SELF-TESTS PASSED ===')


# ===========================================================================
# 8.  CLI
# ===========================================================================

def parse_args():
    p = argparse.ArgumentParser(
        description='Generate paired CFG / linear-CFG latents (xt@sigma_low + final) '
                    'from EDM2 ImageNet-512.',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--self_test', action='store_true', help='Run stub self-test and exit.')

    p.add_argument('--classes', type=int, nargs='+',
                   help='Class indices to generate (subset per GPU/process).')
    p.add_argument('--cond_pkl', type=str, default='pretrained/edm2-img512-s-2147483-0.070.pkl')
    p.add_argument('--uncond_pkl', type=str, default='pretrained/edm2-img512-s-uncond-2147483-0.070.pkl')
    p.add_argument('--outdir', type=str, default='/path/to/outputs/Covariance_ImageNetGenerated')
    p.add_argument('--subdir', type=str, default='cfg_samples',
                   help='Sub-folder under class_<idx>/ (keeps generated samples '
                        'separate from existing mean.pt / covariance.pt).')

    p.add_argument('--weights', type=float, nargs='+',
                   default=[1, 1.4, 2, 2.5, 3, 4, 6, 8],
                   help='CFG weights (== EDM2 guidance == score form s_uncond + w(s_cond - s_uncond)). '
                        'EDM2 reaches strong guidance at lower w than EDM ImageNet-64.')
    p.add_argument('--modes', choices=['both', 'cfg', 'linear'], default='both')

    p.add_argument('--n_samples', type=int, default=10000)
    p.add_argument('--batch_size', type=int, default=32,
                   help='img512-s is large; 16-32 is typical on a single GPU.')
    p.add_argument('--seed_offset', type=int, default=0)

    p.add_argument('--num_steps', type=int, default=32)
    p.add_argument('--sigma_min', type=float, default=0.002)
    p.add_argument('--sigma_max', type=float, default=80.0)
    p.add_argument('--rho', type=float, default=7.0)
    p.add_argument('--sigma_low', type=float, default=8.28,
                   help='xt save point AND linear-CFG guidance cutoff (nearest '
                        'schedule sigma is used).')

    p.add_argument('--store_dtype', type=str, default='float16',
                   choices=['float16', 'float32'],
                   help='Storage dtype for xt & finals. float16 halves disk; '
                        'use float32 if downstream covariance/CPC needs precision.')
    p.add_argument('--force_fp32', action='store_true',
                   help='Run the EDM2 denoiser UNet in fp32 (slower, cleaner for '
                        'covariance/CPC). Heun integration is always fp64.')
    p.add_argument('--device', type=str, default='cuda')
    p.add_argument('--skip_existing', action='store_true')
    return p.parse_args()


def main():
    args = parse_args()
    if args.self_test:
        self_test()
        return
    if not args.classes:
        print('error: --classes is required (or use --self_test)', file=sys.stderr)
        sys.exit(2)
    run(args)


if __name__ == '__main__':
    main()

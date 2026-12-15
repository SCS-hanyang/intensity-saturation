#!/usr/bin/env python3
"""
analyze_black_bg_real_edm2.py
=============================

EDM2 (latent ImageNet-512) port of analyze_black_bg_real.py.

This revision DROPS the pixel-heuristic transforms T1 (global min-max) and T2
(final-latent PC shrink), which are not meaningful on EDM2 latents, and instead
treats T3 as the only mechanism: contract the selected PCs on the xt_sigma_low
latent, then complete the CFG Heun trajectory sigma_low -> 0. T3 is now SWEPT
over multiple contraction factors --ks, so the grid compares
    orig | T3(k_1) | T3(k_2) | ... | T3(k_m)
for the same selected samples, isolating the effect of the contraction strength.
k=1.0 is the no-contraction control (faithful regeneration from xt_sigma_low).

Monotone-background DETECTION (BLACK and/or WHITE) is done in the PIXEL DOMAIN.
The arrays in final.npy are EDM2-normalized VAE *latents* (shape (N, 4, 64, 64)
for img512-s), on which a brightness threshold is meaningless. So when --indices
is not given, the script decodes final.npy through the same Stability VAE the run
used and computes per-image monotone fractions on the decoded RGB:

    black_frac(x) = mean over pixels of [ brightness(pixel) < dark_thresh ]
    white_frac(x) = mean over pixels of [ brightness(pixel) > white_thresh ]

where, in 'max' mode, a pixel is black only if every channel is dark (per-pixel
max over channels < dark_thresh) and white only if every channel is bright
(per-pixel min over channels > white_thresh); in 'luma' mode both use the luma
0.299R + 0.587G + 0.114B. The two masks are disjoint, so they describe the two
luminance extremes a flat background can take.

--detect chooses which artifact selects a sample:
    black -> black_frac >= tau
    white -> white_frac >= tau
    both  -> max(black_frac, white_frac) >= tau   (the dominant monotone fraction)

Decoding requires pointing the script at your edm2 checkout
(--edm2_repo ... [--vae_name ...]); it loads training.encoders.StabilityVAEEncoder.
If you would rather hand-pick the offending samples, pass --indices, which
OVERRIDES detection entirely and needs no decoder.

The same decoder also renders the RGB grid transforms.png (orig | T3(k) ...).
T3 contracts the selected PCs; since black and white backgrounds sit on opposite
ends of the same top-PC (luminance) axis, the same contraction pulls both extremes
back toward the class mean, so black and white selections can share one T3 sweep.

Everything that is latent-native is unchanged in spirit:

TASK 1  Project selected vs all samples onto the top PCs of the class latent
        covariance (covariance.pt, SVD tuple). Per PC: grey KDE (all) + red KDE
        and rug (selected). Files pc_dist_centered_all.png / pc_dist_raw_all.png.

TASK 2  On the selected indices, the T3 k-sweep:
    T3(k)  shrink selected-PC centered components on xt_sigma_low latent by k,
           then CFG Heun (D_uncond + w(D_cond-D_uncond)) from sigma_low -> 0,
           using the SAME schedule tail that generated the data (read from
           config.json/meta.json so the continuation is faithful).
    -> transforms_latents.npz always (orig + T3 per k);
       transforms.png whenever a decoder is available;
       t3_sweep_summary.csv always: per-k projection of the T3 final latents onto
       the class PCs (mean/std per PC) for a quantitative contraction comparison.

TASK 3  config.json with every resolved hyperparameter + selection summary.

Models (defaults):
    cond   : pretrained/edm2-img512-s-2147483-0.070.pkl
    uncond : pretrained/edm2-img512-s-uncond-2147483-0.070.pkl

Self-test (no GPU / models / cluster data; stub cond/uncond + stub decoder):
    python analyze_black_bg_real_edm2.py --self_test
"""

import os
import sys
import csv
import json
import glob
import time
import pickle
import argparse
from typing import List, Optional, Callable

import numpy as np
import torch

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

try:
    from scipy.stats import gaussian_kde
    _HAVE_KDE = True
except Exception:
    _HAVE_KDE = False


# ===========================================================================
# 1.  EDM2 utilities (schedule + guided Heun, force_fp32 aware)
# ===========================================================================

def build_sigma_schedule(num_steps, sigma_min, sigma_max, rho, round_fn=None,
                         device='cpu') -> torch.Tensor:
    step_idx = torch.arange(num_steps, dtype=torch.float64, device=device)
    t_steps = (sigma_max ** (1 / rho)
               + step_idx / (num_steps - 1)
               * (sigma_min ** (1 / rho) - sigma_max ** (1 / rho))) ** rho
    if round_fn is not None:
        t_steps = round_fn(t_steps)
    return torch.cat([t_steps, torch.zeros_like(t_steps[:1])])


def nearest_step_to_sigma(t_steps, sigma_low) -> int:
    return int(torch.argmin((t_steps[:-1] - sigma_low).abs()).item())


def load_edm2_model(path: str, device: torch.device, name='model'):
    if not os.path.isfile(path):
        raise FileNotFoundError(f'Model pickle not found: {path}')
    print(f'  loading {name}: {os.path.basename(path)} ...')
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
            raise KeyError(f'No model in pickle. Keys = {list(data.keys())}')
    else:
        net = data
    net = net.to(device).eval().requires_grad_(False)
    print(f'    img_resolution={net.img_resolution}  img_channels={net.img_channels}  '
          f'label_dim={getattr(net, "label_dim", 0)}  (EDM2 latent)')
    return net


@torch.no_grad()
def heun_cfg_step(cond_net, uncond_net, cond_labels, uncond_labels,
                  x, sub_sched, w, force_fp32=False):
    """Deterministic 2nd-order Heun with CFG.
    D_cfg(x,t) = D_uncond + w*(D_cond - D_uncond). w=0 uncond, w=1 cond, w>1 guided.
    force_fp32 forwards to the EDM2 Precond (UNet trunk in fp32)."""
    def Dcfg(xx, t):
        Dc = cond_net(xx.to(torch.float32), t, cond_labels,
                      force_fp32=force_fp32).to(torch.float64)
        Du = uncond_net(xx.to(torch.float32), t, uncond_labels,
                        force_fp32=force_fp32).to(torch.float64)
        return Du + w * (Dc - Du)

    N2 = len(sub_sched)
    for i in range(N2 - 1):
        t_cur, t_next = sub_sched[i], sub_sched[i + 1]
        D = Dcfg(x, t_cur)
        d_cur = (x - D) / t_cur
        x_pred = x + (t_next - t_cur) * d_cur
        if i < N2 - 2:
            D2 = Dcfg(x_pred, t_next)
            d_pr = (x_pred - D2) / t_next
            x = x + (t_next - t_cur) * 0.5 * (d_cur + d_pr)
        else:
            x = x_pred
    return x


# ===========================================================================
# 2.  Covariance / mean loaders (general SVD tuple)
# ===========================================================================

def _resolve_file(path, kind):
    if not os.path.isdir(path):
        return path
    if kind == 'cov':
        cands = ['covariance.pt', 'cov.pt', 'covariance_svd.pt', 'cov_svd.pt']
        globs = ['*cov*.pt', '*svd*.pt']
    else:
        cands = ['mean.pt', 'mu.pt']
        globs = ['*mean*.pt', 'mu*.pt']
    for c in cands:
        fp = os.path.join(path, c)
        if os.path.isfile(fp):
            return fp
    hits = []
    for gpat in globs:
        hits += sorted(glob.glob(os.path.join(path, gpat)))
    if hits:
        return hits[0]
    raise FileNotFoundError(f'{kind}: "{path}" dir has no recognizable file.')


def _as_U_S_Vh(obj):
    if isinstance(obj, dict):
        U = obj.get('U', obj.get('u'))
        S = obj.get('S', obj.get('s', obj.get('lam', obj.get('eigenvalues'))))
        Vh = obj.get('Vh', obj.get('vh', obj.get('V', obj.get('v'))))
        if U is None or S is None:
            raise KeyError(f'SVD dict needs U and S; got {list(obj.keys())}')
        return U, S, Vh
    if isinstance(obj, (tuple, list)):
        if len(obj) == 2:
            return obj[0], obj[1], None
        if len(obj) >= 3:
            return obj[0], obj[1], obj[2]
        raise ValueError(f'SVD tuple unexpected length {len(obj)}')
    if torch.is_tensor(obj):
        if obj.ndim == 2 and obj.shape[0] == obj.shape[1]:
            return None, None, None
        raise ValueError(f'Unexpected covariance tensor shape {tuple(obj.shape)}')
    raise TypeError(f'Unsupported covariance object type {type(obj)}')


def load_svd_basis(path, n_cols, device, dtype=torch.float32,
                   eigval_mode='direct', svd_n=1, name='cov'):
    path = _resolve_file(path, 'cov')
    print(f'  loading {name}: {os.path.basename(path)} ...')
    obj = torch.load(path, map_location='cpu')
    U, S, Vh = _as_U_S_Vh(obj)
    if U is None:
        M = 0.5 * (obj.to(torch.float64) + obj.to(torch.float64).T)
        lam, U = torch.linalg.eigh(M)
        lam, U = lam.flip(0), U.flip(1)
    else:
        U = U.to(torch.float64)
        S = S.to(torch.float64).reshape(-1)
        lam = (S ** 2 / float(svd_n)) if eigval_mode == 's2_over_n' else S
        if lam.numel() > 1 and (lam[1:] - lam[:-1]).max() > 1e-9 * lam.abs().max():
            order = torch.argsort(lam, descending=True)
            lam, U = lam[order], U[:, order]
    lam = lam.clamp_min(0)
    d, r = U.shape
    if n_cols > r:
        raise ValueError(f'{name}: requested {n_cols} PCs but rank r={r}')
    nc = min(r, 8)
    off = (U[:, :nc].T @ U[:, :nc] - torch.eye(nc, dtype=U.dtype)).abs().max().item()
    print(f'    {name}: d={d} rank r={r} lam[top5]='
          f'{[round(float(x),3) for x in lam[:5]]} ortho_err(<=8)={off:.2e}'
          + ('  [WARN non-orthonormal U]' if off > 1e-3 else ''))
    U_cols = U[:, :n_cols].contiguous().to(device, dtype)
    return U_cols, lam[:n_cols].to(device, dtype)


def load_mean(path, device, d, dtype=torch.float32, name='mean'):
    path = _resolve_file(path, 'mean')
    print(f'  loading {name}: {os.path.basename(path)} ...')
    mu = torch.load(path, map_location='cpu')
    if isinstance(mu, dict):
        for k in ('mean', 'mu', 'mean_good_cond', 'mean_cond'):
            if k in mu:
                mu = mu[k]
                break
    mu = mu.reshape(-1).to(torch.float64)
    assert mu.numel() == d, f'{name}: numel={mu.numel()} != d={d}'
    return mu.to(device, dtype)


# ===========================================================================
# 3.  PC-axis spec / index spec / k-sweep parsing
# ===========================================================================

def parse_eig_spec(spec: str, r: int) -> List[int]:
    spec = (spec or 'all').strip().lower()
    if spec in ('all', '*', ''):
        return list(range(r))
    out = set()
    for tok in spec.replace(' ', '').split(','):
        if not tok:
            continue
        if '-' in tok:
            a, b = tok.split('-')
            for k in range(int(a), min(int(b), r - 1) + 1):
                out.add(k)
        else:
            k = int(tok)
            if 0 <= k < r:
                out.add(k)
    return sorted(out)


def parse_index_spec(spec: Optional[str], N: int) -> List[int]:
    """'3,7,11' | '0-4,9' | 'all' -> sorted valid sample indices in [0, N)."""
    if spec is None:
        return []
    spec = spec.strip().lower()
    if spec in ('all', '*'):
        return list(range(N))
    out = set()
    for tok in spec.replace(' ', '').split(','):
        if not tok:
            continue
        if '-' in tok:
            a, b = tok.split('-')
            for k in range(int(a), int(b) + 1):
                if 0 <= k < N:
                    out.add(k)
        else:
            k = int(tok)
            if 0 <= k < N:
                out.add(k)
    return sorted(out)


def parse_ks(ks_list) -> List[float]:
    """Dedupe contraction factors while preserving the user-provided order.

    This order is used directly for the T3 sweep, transforms_latents.npz,
    t3_sweep_summary.csv, and the RGB transforms.png columns.
    """
    if ks_list is None:
        return []

    out = []
    seen = set()
    for k in ks_list:
        kk = round(float(k), 6)
        if kk in seen:
            continue
        seen.add(kk)
        out.append(kk)
    return out

# ===========================================================================
# 4.  Projection / detector / shrink
# ===========================================================================

def project(X_flat, U_cols, mu_c=None, chunk=2048):
    N = X_flat.shape[0]
    out = torch.empty((N, U_cols.shape[1]), dtype=U_cols.dtype, device=U_cols.device)
    for a in range(0, N, chunk):
        b = min(a + chunk, N)
        xb = X_flat[a:b].to(U_cols.device, U_cols.dtype)
        if mu_c is not None:
            xb = xb - mu_c[None, :]
        out[a:b] = xb @ U_cols
    return out


def background_fracs_pixel(imgs, dark_thresh=0.1, white_thresh=0.9, mode='max'):
    """Per-image fractions of BLACK and WHITE pixels on decoded RGB ([0,1]).

    imgs : np.ndarray (N, H, W, 3) (or (H, W, 3)) in [0, 1].
    mode : 'max'  -> strict. A pixel is black only when EVERY channel is dark
                     (per-pixel max over channels < dark_thresh) and white only
                     when EVERY channel is bright (per-pixel min over channels
                     > white_thresh). The two masks are disjoint.
           'luma' -> brightness = 0.299 R + 0.587 G + 0.114 B; black if
                     < dark_thresh, white if > white_thresh.
    Returns (black_frac (N,), white_frac (N,)) in [0, 1].
    """
    a = np.asarray(imgs, dtype=np.float32)
    if a.ndim == 3:                       # (H, W, 3) -> (1, H, W, 3)
        a = a[None]
    if mode == 'luma':
        w = np.array([0.299, 0.587, 0.114], dtype=np.float32)
        bright = a @ w
        black = bright < dark_thresh
        white = bright > white_thresh
    else:                                  # 'max'
        black = a.max(axis=-1) < dark_thresh
        white = a.min(axis=-1) > white_thresh
    return (black.mean(axis=(1, 2)).astype(np.float32),
            white.mean(axis=(1, 2)).astype(np.float32))


def select_metric(black, white, detect='both'):
    """Per-sample scalar thresholded against tau.
    'black'/'white' use that fraction; 'both' uses the dominant monotone
    fraction max(black, white) so a sample is selected if it has a large black
    OR a large white region."""
    if detect == 'black':
        return np.asarray(black, dtype=np.float32)
    if detect == 'white':
        return np.asarray(white, dtype=np.float32)
    return np.maximum(np.asarray(black, dtype=np.float32),
                      np.asarray(white, dtype=np.float32))


def decode_and_bg_fracs(final_flat, idxs, C, H, W, decode_fn,
                        dark_thresh, white_thresh, mode='max', chunk=32):
    """Decode the given latent indices to RGB through the VAE and return their
    pixel-domain (black_frac, white_frac). Decoding is done in chunks so only
    `chunk` full-resolution RGB images are held at once; only the scalar
    fractions are retained."""
    idxs = np.asarray(idxs, dtype=np.int64)
    blk = np.empty(len(idxs), dtype=np.float32)
    wht = np.empty(len(idxs), dtype=np.float32)
    for a in range(0, len(idxs), chunk):
        b = min(a + chunk, len(idxs))
        lat = final_flat[idxs[a:b]].reshape(-1, C, H, W)
        imgs = decode_fn(lat)              # (n, Hr, Wr, 3) in [0,1]
        bb, ww = background_fracs_pixel(imgs, dark_thresh, white_thresh, mode)
        blk[a:b] = bb
        wht[a:b] = ww
    return blk, wht


def shrink_on_pcs(X_flat, U_sel, mu_c, k):
    c = (X_flat - mu_c[None, :]) @ U_sel
    return X_flat + (k - 1.0) * (c @ U_sel.T)


# ===========================================================================
# 5.  Decoding (optional) — EDM2 Stability VAE
# ===========================================================================

def load_edm2_encoder(edm2_repo, vae_name, device):
    """Load training.encoders.StabilityVAEEncoder from the edm2 checkout.
    The exact constructor/decode API can differ between edm2 revisions; verify
    against your checkout. Returns an object exposing .decode(latents)."""
    if edm2_repo and edm2_repo not in sys.path:
        sys.path.insert(0, edm2_repo)
    from training.encoders import StabilityVAEEncoder  # noqa: E402
    enc = StabilityVAEEncoder(vae_name=vae_name) if vae_name else StabilityVAEEncoder()
    if hasattr(enc, 'init'):
        try:
            enc.init(device)
        except Exception:
            pass
    return enc


def make_decode_fn(encoder, device, batch=8) -> Callable:
    """Returns decode_fn(lat_NCHW_float) -> np.ndarray (N, Hr, Wr, 3) in [0,1].
    Assumes encoder.decode takes model-normalized latents and returns either
    uint8 [0,255] or float images, (N, 3, Hr, Wr)."""
    def decode_fn(lat):
        outs = []
        for a in range(0, len(lat), batch):
            xb = lat[a:a + batch].to(device).to(torch.float32)
            img = encoder.decode(xb)
            if not torch.is_tensor(img):
                img = torch.as_tensor(np.asarray(img))
            img = img.float()
            img = (img / 255.0) if img.max() > 1.5 else img.clamp(0, 1)
            outs.append(img.permute(0, 2, 3, 1).detach().cpu().numpy())
        return np.concatenate(outs, 0)
    return decode_fn


# ===========================================================================
# 6.  Plot helpers
# ===========================================================================

def _kde_curve(samples, xs):
    samples = np.asarray(samples, dtype=np.float64)
    if samples.size < 2 or np.allclose(samples.std(), 0.0) or not _HAVE_KDE:
        h, edges = np.histogram(samples, bins=40, density=True)
        centers = 0.5 * (edges[:-1] + edges[1:])
        return np.interp(xs, centers, h, left=0.0, right=0.0)
    try:
        return gaussian_kde(samples)(xs)
    except Exception:
        h, edges = np.histogram(samples, bins=40, density=True)
        centers = 0.5 * (edges[:-1] + edges[1:])
        return np.interp(xs, centers, h, left=0.0, right=0.0)


def plot_pc_distributions_single(coords_all, coords_sel, pcs, lam, title, out_png):
    n = len(pcs)
    fig, axes = plt.subplots(n, 1, figsize=(8, 2.2 * n), squeeze=False)
    axes = axes[:, 0]
    for row, k in enumerate(pcs):
        ax = axes[row]
        allv = coords_all[:, row]
        lo, hi = np.percentile(allv, 0.5), np.percentile(allv, 99.5)
        pad = 0.08 * (hi - lo + 1e-9)
        xs = np.linspace(lo - pad, hi + pad, 400)

        y_all = _kde_curve(allv, xs)
        ax.plot(xs, y_all, color='0.45', ls='-', lw=1.6,
                label='all samples' if row == 0 else None)
        if coords_sel is not None and len(coords_sel) >= 2:
            y_sel = _kde_curve(coords_sel[:, row], xs)
            ax.plot(xs, y_sel, color='tab:red', ls='-', lw=1.6,
                    label='selected subset' if row == 0 else None)
        ymax = ax.get_ylim()[1]
        if coords_sel is not None and len(coords_sel):
            ax.plot(coords_sel[:, row], np.full(len(coords_sel), -0.03 * ymax),
                    '|', color='tab:red', ms=8, mew=1.0, alpha=0.6,
                    label='selected (rug)' if row == 0 else None)
        ax.set_ylabel(f'PC{k}\nlam={float(lam[k]):.1f}', fontsize=8)
        ax.set_yticks([])
        ax.tick_params(labelsize=7)
        if row == 0:
            ax.legend(fontsize=7, loc='upper right')
    fig.suptitle(title, fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.985])
    fig.savefig(out_png, dpi=130)
    plt.close(fig)
    print(f'    wrote {out_png}')


def plot_t3_sweep_grid_rgb(rows, ks, C, H, W, decode_fn, title, out_png):
    """rows: list of dict(idx, orig, t3={k: flat latent}).
    Columns: orig + one per k. Decodes each column to RGB via decode_fn, then
    renders [orig | T3(k_1) | ... | T3(k_m)]."""
    col_specs = [('orig', 'orig (selected)')] + \
                [(k, f'T3 k={k:g}') for k in ks]
    ncol = len(col_specs)
    nr = len(rows)
    # decode column-wise (one batched decode per column)
    dec = []
    for spec, _ in col_specs:
        if spec == 'orig':
            lat = torch.stack([r['orig'].reshape(C, H, W) for r in rows], 0)
        else:
            lat = torch.stack([r['t3'][spec].reshape(C, H, W) for r in rows], 0)
        dec.append(decode_fn(lat.to(torch.float64)))  # (nr, Hr, Wr, 3) in [0,1]
    fig, axes = plt.subplots(nr, ncol, figsize=(2.2 * ncol, 2.2 * nr), squeeze=False)
    for r in range(nr):
        for c, (_, cname) in enumerate(col_specs):
            ax = axes[r][c]
            ax.imshow(np.clip(dec[c][r], 0, 1))
            ax.set_xticks([]); ax.set_yticks([])
            if r == 0:
                ax.set_title(cname, fontsize=9)
            if c == 0:
                ax.set_ylabel(f'idx {rows[r]["idx"]}', fontsize=8)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(out_png, dpi=130)
    plt.close(fig)
    print(f'    wrote {out_png}')


# ===========================================================================
# 7.  Path / schedule resolution
# ===========================================================================

def cfg_data_dir(args, idx):
    return os.path.join(args.cfg_data_dir, args.class_fmt.format(idx=idx),
                        args.cfg_subdir, args.w_fmt.format(w=args.gamma))


def cov_dir_for(args, idx):
    if not args.use_uncond:
        return os.path.join(args.cov_root, args.class_fmt.format(idx=idx))
    return os.path.join(args.cov_root, 'uncond')


def _find_config_json(data_dir, max_up=4):
    """Walk up from the w<gamma> folder to find the generator's config.json
    (written at <class>/<subdir>/config.json by generate_cfg_linear_data_edm2)."""
    probe = data_dir
    for _ in range(max_up):
        cp = os.path.join(probe, 'config.json')
        if os.path.isfile(cp):
            try:
                with open(cp) as f:
                    return json.load(f), cp
            except Exception:
                return {}, None
        probe = os.path.dirname(probe)
    return {}, None


def resolve_schedule(args, data_dir, net, device):
    """Schedule priority: meta.json (in w folder) + config.json (upward) > CLI.
    EDM2 meta.json carries sigma_low_actual/force_fp32; config.json carries
    num_steps/sigma_min/sigma_max/rho. Returns (t_steps, k_low, info, force_fp32)."""
    meta = {}
    mp = os.path.join(data_dir, 'meta.json')
    if os.path.isfile(mp):
        with open(mp) as f:
            meta = json.load(f)
    cfgj, cfgp = _find_config_json(data_dir)
    if not meta and not cfgj:
        print(f'    [warn] no meta.json/config.json under {data_dir}; using CLI '
              f'schedule. For a faithful T3 the schedule MUST match generation.')

    def pick(key, default):
        if key in meta:
            return meta[key]
        if key in cfgj:
            return cfgj[key]
        return default

    num_steps = int(pick('num_steps', args.num_steps))
    sigma_min = float(pick('sigma_min', args.sigma_min))
    sigma_max = float(pick('sigma_max', args.sigma_max))
    rho = float(pick('rho', args.rho))
    sigma_low = float(meta.get('sigma_low_actual',
                      cfgj.get('sigma_low_actual',
                      meta.get('sigma_low',
                      cfgj.get('sigma_low_target', args.sigma_low)))))
    data_fp32 = bool(meta.get('force_fp32_denoiser',
                              cfgj.get('force_fp32_denoiser', False)))
    force_fp32 = bool(args.force_fp32) or data_fp32

    round_fn = net.round_sigma if (net is not None and hasattr(net, 'round_sigma')) else None
    t_steps = build_sigma_schedule(num_steps, sigma_min, sigma_max, rho,
                                   round_fn=round_fn, device=device).to(torch.float64)
    k_low = nearest_step_to_sigma(t_steps, sigma_low)
    src = 'meta+config' if (meta or cfgj) else 'cli_args'
    info = dict(source=src, config_json=cfgp,
                num_steps=num_steps, sigma_min=sigma_min, sigma_max=sigma_max,
                rho=rho, sigma_low_target=sigma_low,
                sigma_low_step=k_low, sigma_at_step=float(t_steps[k_low]),
                n_steps_remaining=int(len(t_steps) - k_low),
                force_fp32=force_fp32)
    print(f'    schedule[{src}]: num_steps={num_steps} sigma_low~{sigma_low:g} '
          f'-> step {k_low} (sigma={info["sigma_at_step"]:.4f}), force_fp32={force_fp32}')
    return t_steps, k_low, info, force_fp32


# ===========================================================================
# 8.  T3 k-sweep on the selected samples
# ===========================================================================

def generate_t3_sweep(args, cond_net, uncond_net, class_idx, sel_idx,
                      final_flat, xt_flat, U_sel, sel_pcs, mu_c, ks,
                      t_steps, k_low, force_fp32, N, C, H, W, d, device):
    """For each contraction factor k in ks: contract the selected PCs of the
    xt_sigma_low latent by k, then run CFG Heun sigma_low -> 0. k=1.0 is the
    no-contraction control. Returns rows=[dict(idx, orig, t3={k: latent})]."""
    sel = np.asarray(sel_idx, dtype=np.int64)[:args.n_show]
    n_sel = len(sel)
    orig = final_flat[sel].to(device)
    xt_sel = xt_flat[sel].to(device)
    sub_sched = t_steps[k_low:].clone()

    cfg_w = float(args.cfg_weight if args.cfg_weight is not None else args.gamma)

    cl = int(getattr(cond_net, 'label_dim', 0))
    cond_labels = None
    if cl > 0:
        cond_labels = torch.zeros(n_sel, cl, device=device, dtype=torch.float32)
        cond_labels[:, class_idx] = 1.0
    ul = int(getattr(uncond_net, 'label_dim', 0))
    uncond_labels = None
    if ul > 0:
        uncond_labels = torch.zeros(n_sel, ul, device=device, dtype=torch.float32)

    t3_by_k = {}
    for k in ks:
        xt_shrunk = (shrink_on_pcs(xt_sel, U_sel, mu_c, k)
                     if len(sel_pcs) else xt_sel.clone())
        xt_img = xt_shrunk.reshape(n_sel, C, H, W).to(torch.float64)
        T3 = heun_cfg_step(cond_net, uncond_net, cond_labels, uncond_labels,
                           xt_img, sub_sched, cfg_w, force_fp32).reshape(n_sel, d)
        t3_by_k[k] = T3
        print(f'    T3 sweep: k={k:g} done')

    rows = [dict(idx=int(sel[r]), orig=orig[r],
                 t3={k: t3_by_k[k][r] for k in ks})
            for r in range(n_sel)]
    return rows, cfg_w


# ===========================================================================
# 9.  Per-(class, gamma) driver
# ===========================================================================

def process_class(args, cond_net, uncond_net, class_idx, decode_fn=None):
    device = torch.device(args.device)
    print(f'\n################  class_{class_idx}  w={args.gamma}  ################')

    ks = parse_ks(args.ks)
    if not ks:
        raise ValueError('--ks resolved empty; provide at least one contraction factor.')

    data_dir = cfg_data_dir(args, class_idx)
    final_fp = os.path.join(data_dir, 'final.npy')
    xt_fp = os.path.join(data_dir, 'xt_sigma_low.npy')
    if not os.path.isfile(final_fp):
        raise FileNotFoundError(f'final.npy not found: {final_fp}')

    arr = np.load(final_fp).astype(np.float32)
    N, C, H, W = arr.shape
    d = C * H * W
    final_flat = torch.from_numpy(arr.reshape(N, d))
    del arr

    # ---- PC basis + mean (latent covariance) ----------------------------
    sel_pcs = parse_eig_spec(args.shrink_pcs, d)
    n_need = max(args.n_pcs_plot, (max(sel_pcs) + 1) if sel_pcs else 0)
    cov_dir = cov_dir_for(args, class_idx)
    U_cols, lam = load_svd_basis(cov_dir, n_need, device, name='class_cov')
    mu_c = load_mean(cov_dir, device, d, name='class_mean')
    U_plot = U_cols[:, :args.n_pcs_plot]
    U_sel = U_cols[:, sel_pcs] if sel_pcs else U_cols[:, :0]
    pcs_plot = list(range(args.n_pcs_plot))

    # ---- selected subset: manual --indices (primary) or PIXEL detection -
    # Detection is done in pixel space: decode final.npy through the VAE and
    # threshold the per-image black/white fraction (see --detect). Manual
    # --indices overrides this and needs no decoder. bg_record maps each
    # recorded index -> (black_frac, white_frac).
    manual = parse_index_spec(args.indices, N)
    if manual:
        sel_idx = manual
        sel_source = 'manual_indices'
        print(f'  selected (manual --indices): {sel_idx}')
        if decode_fn is not None and len(sel_idx):
            bf, wf = decode_and_bg_fracs(
                final_flat, sel_idx, C, H, W, decode_fn,
                args.dark_thresh, args.white_thresh, args.dark_mode,
                chunk=args.detect_chunk)
            bg_record = {int(i): (float(b), float(w))
                         for i, b, w in zip(sel_idx, bf, wf)}
        else:
            bg_record = {int(i): (float('nan'), float('nan')) for i in sel_idx}
    else:
        if decode_fn is None:
            raise RuntimeError(
                'Auto-detection requires the EDM2 VAE decoder to map final.npy '
                'latents to pixels. Provide --edm2_repo (and --vae_name) so the '
                'StabilityVAEEncoder can be loaded, or pass --indices to select '
                'the monotone-background samples by hand.')
        print(f'  decoding {N} latents -> pixels for {args.detect} background '
              f'detection (dark<{args.dark_thresh:g}, white>{args.white_thresh:g}, '
              f'mode={args.dark_mode}, tau={args.tau:g}) ...')
        bf, wf = decode_and_bg_fracs(
            final_flat, list(range(N)), C, H, W, decode_fn,
            args.dark_thresh, args.white_thresh, args.dark_mode,
            chunk=args.detect_chunk)
        metric = select_metric(bf, wf, args.detect)
        sel_idx = np.nonzero(metric >= args.tau)[0].tolist()
        sel_source = f'bg_frac_pixel_threshold[{args.detect}]'
        bg_record = {int(i): (float(bf[i]), float(wf[i])) for i in range(N)}
        n_black = int((bf >= args.tau).sum())
        n_white = int((wf >= args.tau).sum())
        print(f'  {args.detect}: {len(sel_idx)}/{N} selected '
              f'(black>=tau: {n_black}, white>=tau: {n_white})')

    outdir = os.path.join(args.outdir, args.class_fmt.format(idx=class_idx),
                          args.w_fmt.format(w=args.gamma))
    os.makedirs(outdir, exist_ok=True)

    # ---- Task1: PC distributions (latent space; always available) -------
    coords_c = project(final_flat, U_plot, mu_c).cpu().numpy()
    coords_r = project(final_flat, U_plot, None).cpu().numpy()
    gi = np.asarray(sel_idx, dtype=np.int64)
    coords_c_sel = coords_c[gi] if len(gi) else None
    coords_r_sel = coords_r[gi] if len(gi) else None
    base = (f'class_{class_idx} w={args.gamma:g}  '
            f'(selected n={len(gi)}/{N}, src={sel_source})')
    plot_pc_distributions_single(
        coords_c, coords_c_sel, pcs_plot, lam,
        base + '  [centered: u^T(x-mu_c)]',
        os.path.join(outdir, 'pc_dist_centered_all.png'))
    plot_pc_distributions_single(
        coords_r, coords_r_sel, pcs_plot, lam,
        base + '  [raw: u^T x]',
        os.path.join(outdir, 'pc_dist_raw_all.png'))

    # ---- selected index CSV (pixel-domain black/white fractions) --------
    with open(os.path.join(outdir, 'selected_indices.csv'), 'w', newline='') as f:
        wtr = csv.writer(f)
        wtr.writerow(['index', 'black_frac_pixel', 'white_frac_pixel', 'dominant'])
        for i in gi:
            b, w = bg_record.get(int(i), (float('nan'), float('nan')))
            if np.isnan(b) or np.isnan(w):
                dom = 'unknown'
            else:
                dom = 'black' if b >= w else 'white'
            wtr.writerow([int(i), b, w, dom])

    # ---- Task2: T3 k-sweep ---------------------------------------------
    sched_info = None
    n_transformed = 0
    cfg_w_used = None
    if len(gi) == 0:
        print('  [warn] empty selection; T3 sweep skipped.')
    elif args.n_show > 0 and cond_net is not None and uncond_net is not None:
        if not os.path.isfile(xt_fp):
            raise FileNotFoundError(f'xt_sigma_low.npy needed for T3: {xt_fp}')
        xt_arr = np.load(xt_fp).astype(np.float32)
        assert xt_arr.shape[0] == N, f'xt N={xt_arr.shape[0]} != final N={N}'
        xt_flat = torch.from_numpy(xt_arr.reshape(N, d))
        del xt_arr

        t_steps, k_low, sched_info, force_fp32 = resolve_schedule(
            args, data_dir, cond_net, device)
        rows, cfg_w_used = generate_t3_sweep(
            args, cond_net, uncond_net, class_idx, sel_idx,
            final_flat, xt_flat, U_sel, sel_pcs, mu_c, ks,
            t_steps, k_low, force_fp32, N, C, H, W, d, device)
        n_transformed = len(rows)

        # always: save orig + per-k T3 LATENTS for external decoding
        orig_stack = torch.stack([r['orig'] for r in rows]).reshape(-1, C, H, W).cpu().numpy()
        t3_stack = np.stack([
            torch.stack([r['t3'][k] for r in rows]).reshape(-1, C, H, W).cpu().numpy()
            for k in ks], axis=0)  # (n_k, n_sel, C, H, W)
        npz_path = os.path.join(outdir, 'transforms_latents.npz')
        np.savez_compressed(
            npz_path,
            indices=np.array([r['idx'] for r in rows], dtype=np.int64),
            ks=np.array(ks, dtype=np.float32),
            orig=orig_stack,
            T3=t3_stack,
            cfg_weight=np.float32(cfg_w_used),
            shrink_pcs=np.array(sel_pcs, dtype=np.int64))
        print(f'    wrote {npz_path}  (orig + T3 over {len(ks)} k; decode externally)')

        # always: quantitative contraction comparison (project onto class PCs)
        _write_t3_sweep_summary(
            os.path.join(outdir, 't3_sweep_summary.csv'),
            rows, ks, U_plot, mu_c, args.n_pcs_plot, C, H, W, d, device)

        # optional: RGB grid if a decoder is available
        if decode_fn is not None:
            plot_t3_sweep_grid_rgb(
                rows, ks, C, H, W, decode_fn,
                f'class_{class_idx} w={args.gamma:g}  T3 k-sweep  '
                f'(PCs="{args.shrink_pcs}", T3 cfg_weight={cfg_w_used:g})',
                os.path.join(outdir, 'transforms.png'))
        else:
            print('    [info] no decoder: RGB grid skipped; '
                  'use transforms_latents.npz with your VAE to view.')
        del xt_flat
    else:
        print('  [info] n_show=0 or models not loaded; T3 sweep skipped.')

    # ---- Task3: config.json --------------------------------------------
    config = {
        'framework': 'edm2', 'domain': 'latent',
        'hyperparameters': {
            'class_idx': class_idx,
            'gamma_folder_w': args.gamma,
            'cfg_weight_T3': cfg_w_used,
            'n_pcs_plot': args.n_pcs_plot,
            'shrink_pcs': args.shrink_pcs,
            'shrink_pcs_resolved': sel_pcs,
            'ks': ks,
            'selection_source': sel_source,
            'indices_arg': args.indices,
            'detection_domain': 'pixel',
            'detect': args.detect,
            'dark_thresh': args.dark_thresh,
            'white_thresh': args.white_thresh,
            'dark_mode': args.dark_mode,
            'detect_chunk': args.detect_chunk,
            'tau': args.tau,
            'n_show': args.n_show,
            'device': args.device,
            'force_fp32_arg': bool(args.force_fp32),
        },
        'schedule_resolved': sched_info,
        'paths': {
            'cov_root': os.path.abspath(args.cov_root),
            'cov_dir': os.path.abspath(cov_dir),
            'data_dir': os.path.abspath(data_dir),
            'final_npy': os.path.abspath(final_fp),
            'xt_sigma_low_npy': os.path.abspath(xt_fp),
            'cond_pkl': args.cond_pkl, 'uncond_pkl': args.uncond_pkl,
            'edm2_repo': args.edm2_repo, 'vae_name': args.vae_name,
            'outdir': os.path.abspath(args.outdir),
        },
        'data': {
            'N': int(N), 'C': int(C), 'H': int(H), 'W': int(W), 'd': int(d),
            'rank_r_used_cols': int(U_cols.shape[1]),
            'lam_topk': [float(x) for x in lam[:args.n_pcs_plot].tolist()],
        },
        'selection_summary': {
            'n_selected': int(len(gi)),
            'selected_indices': [int(i) for i in gi],
            'n_total': int(N),
            'n_transformed': int(n_transformed),
            'selected_indices_csv': 'selected_indices.csv',
            'transforms_latents_npz': 'transforms_latents.npz',
            't3_sweep_summary_csv': 't3_sweep_summary.csv',
        },
        'transform_defs': {
            'T3': 'shrink selected-PC centered components on xt_sigma_low latent by k, '
                  'then CFG EDM2 Heun (D_uncond + w*(D_cond-D_uncond)) sigma_low -> 0; '
                  'swept over multiple k (k=1.0 is the no-contraction control)',
            'ks': ks,
            'cfg_formula': 'D_cfg = D_uncond + cfg_weight * (D_cond - D_uncond)',
            'centering': 'mu_c (cached class latent-cov mean)',
            'detection': 'decode final.npy through the StabilityVAE, then per-image '
                         'black_frac = mean[brightness < dark_thresh] and '
                         'white_frac = mean[brightness > white_thresh] '
                         f'(mode={args.dark_mode}); select via --detect={args.detect} '
                         '(black|white|both) thresholded at tau (unless --indices given)',
            'summary': 't3_sweep_summary.csv: per-k projection of T3 final latents onto '
                       'the class PCs (centered mean/std per PC) over the selected subset',
        },
        'created_at': time.strftime('%Y-%m-%d %H:%M:%S'),
    }
    with open(os.path.join(outdir, 'config.json'), 'w') as f:
        json.dump(config, f, indent=2)
    print(f'  wrote {os.path.join(outdir, "config.json")}')
    del final_flat


def _write_t3_sweep_summary(out_csv, rows, ks, U_plot, mu_c, n_pcs, C, H, W, d, device):
    """Project orig and each T3(k) final latent onto the class PCs (centered),
    then write per-PC mean/std across the selected subset. This quantifies how
    contraction strength k pulls the top-PC coordinates back toward the mean."""
    def stats_for(stack_flat):
        coords = project(stack_flat.to(device), U_plot, mu_c).cpu().numpy()  # (n_sel, n_pcs)
        return coords.mean(axis=0), coords.std(axis=0)

    npc = U_plot.shape[1]
    header = ['set'] + [f'PC{j}_mean' for j in range(npc)] + [f'PC{j}_std' for j in range(npc)]
    body = []

    orig_stack = torch.stack([r['orig'] for r in rows]).reshape(len(rows), d)
    m, s = stats_for(orig_stack)
    body.append(['orig'] + [f'{v:.6g}' for v in m] + [f'{v:.6g}' for v in s])

    for k in ks:
        t3_stack = torch.stack([r['t3'][k] for r in rows]).reshape(len(rows), d)
        m, s = stats_for(t3_stack)
        body.append([f'k={k:g}'] + [f'{v:.6g}' for v in m] + [f'{v:.6g}' for v in s])

    with open(out_csv, 'w', newline='') as f:
        wtr = csv.writer(f)
        wtr.writerow(header)
        wtr.writerows(body)
    print(f'    wrote {out_csv}')


def run(args):
    need_model = args.n_show > 0
    cond_net = uncond_net = None
    if need_model:
        dev = torch.device(args.device)
        cond_net = load_edm2_model(args.cond_pkl, dev, name='cond')
        uncond_net = load_edm2_model(args.uncond_pkl, dev, name='uncond')

    # The VAE decoder is needed for: (a) pixel-domain black/white detection
    # whenever --indices is NOT given, and (b) the optional RGB transforms grid.
    auto_detect = (args.indices is None)
    decode_fn = None
    if args.decode or auto_detect:
        try:
            enc = load_edm2_encoder(args.edm2_repo, args.vae_name,
                                    torch.device(args.device))
            decode_fn = make_decode_fn(enc, torch.device(args.device),
                                       batch=args.decode_batch)
            print('  EDM2 VAE decoder loaded.')
        except Exception as e:
            if auto_detect:
                raise RuntimeError(
                    'Auto-detection needs the EDM2 VAE to decode final.npy to '
                    'pixels, but the encoder failed to load. Provide --edm2_repo '
                    '(and --vae_name), or pass --indices to select manually.\n'
                    f'Original error: {e}')
            print(f'  [warn] --decode requested but encoder load failed: {e}\n'
                  f'         RGB grids skipped; transforms_latents.npz still saved.')
            decode_fn = None

    for cidx in args.classes:
        process_class(args, cond_net, uncond_net, cidx, decode_fn=decode_fn)
    print('\nAll requested classes complete.')


# ===========================================================================
# 10.  Self-test
# ===========================================================================

class StubGaussDenoiser:
    """Optimal denoiser of N(mu, Sigma), Sigma=U diag(lam) U^T. Accepts force_fp32."""
    def __init__(self, U, lam, mu, res, ch, label_dim=0):
        self.U = U.double(); self.lam = lam.double(); self.mu = mu.double()
        self.img_resolution = res; self.img_channels = ch
        self.label_dim = label_dim; self._d = ch * res * res

    def round_sigma(self, s):
        return torch.as_tensor(s, dtype=torch.float64)

    def to(self, *a, **k): return self
    def eval(self): return self
    def requires_grad_(self, *_): return self

    def __call__(self, x, sigma, class_labels=None, force_fp32=False, **kw):
        assert x.ndim == 4 and x.shape[1] == self.img_channels \
            and x.shape[2] == self.img_resolution and x.shape[3] == self.img_resolution, \
            f'denoiser expects (N,{self.img_channels},{self.img_resolution},' \
            f'{self.img_resolution}); got {tuple(x.shape)}'
        sig = float(sigma); b = x.shape[0]
        xf = x.double().reshape(b, self._d)
        coef = self.lam / (self.lam + sig ** 2)
        return (self.mu + ((xf - self.mu) @ self.U * coef) @ self.U.T).reshape(x.shape).to(x.dtype)


def _rand_svd_cov(d, r, seed, scale=1.0):
    g = torch.Generator().manual_seed(seed)
    Q, _ = torch.linalg.qr(torch.randn(d, d, generator=g, dtype=torch.float64))
    U = Q[:, :r].contiguous()
    S = torch.sort(torch.rand(r, generator=g, dtype=torch.float64) * scale + 0.05,
                   descending=True).values
    return U, S


def _stub_decode_fn(lat):
    """Map (N,4,h,w) latent -> (N,h,w,3) in [0,1] (channels 0..2, per-image norm)."""
    x = lat.detach().cpu().float().numpy()[:, :3]          # (N,3,h,w)
    x = np.transpose(x, (0, 2, 3, 1))                       # (N,h,w,3)
    mn = x.min(axis=(1, 2, 3), keepdims=True)
    mx = x.max(axis=(1, 2, 3), keepdims=True)
    return np.clip((x - mn) / np.maximum(mx - mn, 1e-8), 0, 1)


def _stub_decode_bg(lat):
    """Deterministic 'VAE' for the detection test. Reads a target black fraction
    fb = clamp(latent.flatten()[0]) and white fraction fw = clamp(flatten()[1]),
    then returns an RGB image (mid-gray background) whose top round(fb*Hr) rows
    are black (0) and bottom round(fw*Hr) rows are white (1). So
    background_fracs_pixel(decode(lat)) ~= (fb, fw), letting the test assert
    exactly which indices each --detect mode selects."""
    x = lat.detach().cpu().float()
    N = x.shape[0]
    Hr = Wr = 16
    imgs = np.full((N, Hr, Wr, 3), 0.5, dtype=np.float32)   # gray (neither)
    for i in range(N):
        flat = x[i].reshape(-1)
        fb = float(np.clip(flat[0].item(), 0.0, 1.0))
        fw = float(np.clip(flat[1].item(), 0.0, 1.0))
        nb = int(round(fb * Hr))
        nw = int(round(fw * Hr))
        if nb > 0:
            imgs[i, :nb] = 0.0
        if nw > 0:
            imgs[i, Hr - nw:] = 1.0
    return imgs


# ===========================================================================
# 11.  CLI
# ===========================================================================

def parse_args():
    p = argparse.ArgumentParser(
        description='EDM2 latent monotone-background analysis. Detection runs in '
                    'the PIXEL domain: decode final.npy through the StabilityVAE '
                    'and threshold the per-image BLACK and/or WHITE fraction '
                    '(see --detect), unless --indices is given. Task1 PC-location '
                    'of selected samples, Task2 T3 k-sweep (contract xt_sigma_low '
                    'PCs by each k, then CFG Heun; latents always, RGB grid when a '
                    'decoder is available, per-k PC summary csv), Task3 config.json.',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--self_test', action='store_true')
    p.add_argument('--classes', type=int, nargs='+')
    p.add_argument('--gamma', type=float, default=3.0,
                   help='CFG weight identifying the data folder w<gamma> (the '
                        'weight that GENERATED these samples).')
    p.add_argument('--cov_root', type=str,
                   default='/path/to/outputs/Covariance_ImageNetGenerated')
    p.add_argument('--cfg_data_dir', type=str,
                   default='./Covariance_ImageNetGenerated')
    p.add_argument('--use_uncond', action='store_true',
                   help='use cov_root/uncond covariance+mean instead of class cov.')
    p.add_argument('--class_fmt', type=str, default='class_{idx}')
    p.add_argument('--cfg_subdir', type=str, default='cfg_samples/cfg',
                   help='subdir under class_<idx> holding the w<gamma> folders.')
    p.add_argument('--w_fmt', type=str, default='w{w:g}')

    p.add_argument('--cond_pkl', type=str,
                   default='pretrained/edm2-img512-s-2147483-0.070.pkl')
    p.add_argument('--uncond_pkl', type=str,
                   default='pretrained/edm2-img512-s-uncond-2147483-0.070.pkl')
    p.add_argument('--cfg_weight', type=float, default=None,
                   help='CFG weight for T3 REGENERATION. Default None -> use --gamma '
                        '(faithful counterfactual at the generation weight).')
    p.add_argument('--force_fp32', action='store_true',
                   help='Run EDM2 denoiser UNet in fp32 for T3 (ORed with the '
                        'value recorded in the data meta/config).')

    p.add_argument('--n_pcs_plot', type=int, default=10)
    p.add_argument('--shrink_pcs', type=str, default='0-9',
                   help="PCs for T3 contraction: 'all' | '0-9' | '0,3,5'.")
    p.add_argument('--ks', type=float, nargs='+',
                   default=[1.0, 0.9, 0.8, 0.7, 0.6],
                   help='contraction factors for the T3 sweep, e.g. --ks 1.0 0.9 0.7 0.5. '
                        'Deduped and sorted descending; k=1.0 is the no-contraction control '
                        '(0.6 -> 40%% shrink along selected PCs).')

    # selection
    p.add_argument('--indices', type=str, default=None,
                   help="hand-picked sample indices to treat as the selected "
                        "(monotone-background) subset, e.g. '3,7,11' or '0-4,9'. "
                        "OVERRIDES pixel detection and needs no decoder. If omitted, "
                        "the script decodes final.npy through the VAE and detects in "
                        "pixel space.")
    p.add_argument('--detect', type=str, default='both',
                   choices=['black', 'white', 'both'],
                   help="which monotone background selects a sample: black "
                        "(black_frac>=tau), white (white_frac>=tau), or both "
                        "(max(black_frac,white_frac)>=tau).")
    p.add_argument('--dark_thresh', type=float, default=0.1,
                   help='[pixel detection] a pixel is BLACK when its brightness '
                        '(see --dark_mode) is below this, on decoded RGB in [0,1].')
    p.add_argument('--white_thresh', type=float, default=0.9,
                   help='[pixel detection] a pixel is WHITE when its brightness '
                        'is above this, on decoded RGB in [0,1].')
    p.add_argument('--dark_mode', type=str, default='max', choices=['max', 'luma'],
                   help="[pixel detection] 'max' = strict (black needs every "
                        "channel < dark_thresh via per-pixel max; white needs every "
                        "channel > white_thresh via per-pixel min); 'luma' = use "
                        "0.299R+0.587G+0.114B for both tests.")
    p.add_argument('--tau', type=float, default=0.10,
                   help='[pixel detection] select a sample when its monotone '
                        'fraction (per --detect) is >= tau.')
    p.add_argument('--detect_chunk', type=int, default=32,
                   help='number of latents decoded at once during detection '
                        '(bounds peak RGB memory; only scalar fractions are kept).')
    p.add_argument('--n_show', type=int, default=8,
                   help='max selected samples to transform (0 -> skip model loading).')

    # decoding (VAE) — required for pixel detection and the RGB grid
    p.add_argument('--decode', action='store_true',
                   help='force-load the EDM2 StabilityVAEEncoder (also auto-loaded '
                        'whenever --indices is absent, since detection needs it). '
                        'Used to render RGB transforms.png and to detect in pixel space.')
    p.add_argument('--edm2_repo', type=str, default=None,
                   help='path to your NVlabs/edm2 checkout (added to sys.path for '
                        'training.encoders).')
    p.add_argument('--vae_name', type=str, default=None,
                   help='VAE name passed to StabilityVAEEncoder (e.g. '
                        'stabilityai/sd-vae-ft-mse); None -> encoder default.')
    p.add_argument('--decode_batch', type=int, default=8)

    # schedule fallback (used only if config.json/meta.json missing)
    p.add_argument('--num_steps', type=int, default=32,
                   help='EDM2 schedule steps (fallback; auto-read from config.json).')
    p.add_argument('--sigma_min', type=float, default=0.002)
    p.add_argument('--sigma_max', type=float, default=80.0)
    p.add_argument('--rho', type=float, default=7.0)
    p.add_argument('--sigma_low', type=float, default=8.28)

    p.add_argument('--outdir', type=str, default='./black_bg_real_edm2_analysis')
    p.add_argument('--device', type=str, default='cuda')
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

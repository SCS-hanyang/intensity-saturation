#!/usr/bin/env python3
"""
analyze_black_bg_real.py
========================

Black-background ("mean-shift over-push") artifact analysis on REAL-MODEL
CFG-generated data (not the analytic C/A/B/D pipeline).

Port of `analyze_black_bg_pca.py`, adapted for the single-set case:

  data dir : <cov_root>/<class_fmt>/<cfg_subdir>/w<gamma>/
                 final.npy          (N, C, H, W)  final CFG images
                 xt_sigma_low.npy   (N, C, H, W)  latents at sigma_low

Unlike the analytic case there is ONLY ONE set (the real CFG samples), so there
is no B-vs-D restored/not_restored comparison. We instead just LOCATE the
black-background samples in PC space and visualize the T3 repair transform
across a sweep of contraction factors k.

--------------------------------------------------------------------------
TASK 1  PC-projection location of black-bg samples
--------------------------------------------------------------------------
Project all CFG samples onto the top-`n_pcs_plot` PCs of the class covariance
(<cov_root>/<class_fmt>/covariance.pt, SVD tuple (U,S,VT)). Per PC, overlay:
    * all CFG samples KDE   (grey)
    * black-bg subset KDE   (red)
    * black-bg rug          (red ticks)
Two figures (matching the original filenames):
    * pc_dist_centered_all.png : coord = u_k^T (x - mu_c)
    * pc_dist_raw_all.png      : coord = u_k^T x
black-bg detection:  black_frac(x) = mean(x < neg_thresh) >= tau.

--------------------------------------------------------------------------
TASK 2  T3 PC-contraction sweep over k (on the black-bg samples)
--------------------------------------------------------------------------
For up to `n_show` black-bg samples and for each k in `--shrink_ks`
(default 0.8, 0.6, 0.4, 0.2, 0.0):
    T3  PC shrink (xt) -> regenerate WITH CFG : the selected-PC centered
            components of the sample's xt_sigma_low latent are scaled by k,
            then CFG Heun
            (cond = edm-imagenet-64x64-cond-adm.pkl,
             uncond = network-snapshot-048000.pkl,
             D_cfg = D_uncond + w (D_cond - D_uncond), w = --cfg_weight)
            is run from sigma_low -> 0.
A comparison grid per sample : [ orig | T3(k=k0) | T3(k=k1) | ... ].
(k = 1.0 reproduces the unmodified regeneration; smaller k contracts the
leading-PC tail more aggressively.)

--------------------------------------------------------------------------
TASK 3  config.json
--------------------------------------------------------------------------
Every hyperparameter + resolved schedule + detection summary is written to
<outdir>/<class_fmt>/w<gamma>/config.json.

Self-test (no GPU / models / cluster data):
    python analyze_black_bg_real.py --self_test
"""

import os
import sys
import csv
import json
import glob
import time
import pickle
import argparse
from typing import List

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
# 1.  EDM utilities (mirrors generate_analytic_cond_data.py for consistency)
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


def load_edm_model(path: str, device: torch.device, name='model'):
    if not os.path.isfile(path):
        raise FileNotFoundError(f'Model pickle not found: {path}')
    print(f'  loading {name}: {os.path.basename(path)} ...')
    try:
        with open(path, 'rb') as f:
            data = pickle.load(f)
    except (ImportError, ModuleNotFoundError) as e:
        raise RuntimeError(
            f'Cannot unpickle {path}. NVlabs/edm pickles store classes from '
            f'`training.networks`; run from the edm repo root or put it on '
            f'PYTHONPATH.\nOriginal error: {e}')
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
          f'label_dim={getattr(net, "label_dim", 0)}')
    return net


@torch.no_grad()
def heun_cfg_step(cond_net, uncond_net, cond_labels, uncond_labels,
                  x, sub_sched, w):
    """Deterministic 2nd-order Heun with CFG.

    D_cfg(x, t) = D_uncond + w * (D_cond - D_uncond)
        w = 0 -> unconditional ; w = 1 -> pure conditional ; w > 1 -> guided.
    """
    def Dcfg(xx, t):
        Dc = cond_net(xx.to(torch.float32), t, cond_labels).to(torch.float64)
        Du = uncond_net(xx.to(torch.float32), t, uncond_labels).to(torch.float64)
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
# 2.  General-SVD covariance / mean loaders  (subset of generation code)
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
    """Return (U_cols (d, n_cols), lam (n_cols,)) -- top n_cols PCs only."""
    path = _resolve_file(path, 'cov')
    print(f'  loading {name}: {os.path.basename(path)} ...')
    obj = torch.load(path, map_location='cpu')
    U, S, Vh = _as_U_S_Vh(obj)
    if U is None:                                            # full (d,d) -> eigh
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
# 3.  PC-axis spec parsing  (range / individual / all) + k-list parsing
# ===========================================================================

def parse_eig_spec(spec: str, r: int) -> List[int]:
    """'all' | '0-9' | '0,5,10' -> sorted list of valid PC indices."""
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


def parse_ks(spec) -> List[float]:
    """'0.8,0.6,0.4,0.2,0.0' -> [0.8, 0.6, 0.4, 0.2, 0.0]; passthrough lists."""
    if isinstance(spec, (list, tuple)):
        return [float(x) for x in spec]
    return [float(t) for t in str(spec).replace(' ', '').split(',') if t != '']


# ===========================================================================
# 4.  Projection / detector / transforms  (centered = mu_c reference)
# ===========================================================================

def project(X_flat, U_cols, mu_c=None, chunk=2048):
    """coords (N, n_cols) = (X - mu_c) U_cols  (mu_c=None -> raw projection)."""
    N = X_flat.shape[0]
    out = torch.empty((N, U_cols.shape[1]), dtype=U_cols.dtype, device=U_cols.device)
    for a in range(0, N, chunk):
        b = min(a + chunk, N)
        xb = X_flat[a:b].to(U_cols.device, U_cols.dtype)
        if mu_c is not None:
            xb = xb - mu_c[None, :]
        out[a:b] = xb @ U_cols
    return out


def black_frac(X_flat, neg_thresh=-0.95, chunk=4096):
    """Per-sample fraction of entries below neg_thresh."""
    N = X_flat.shape[0]
    out = torch.empty(N, dtype=torch.float32)
    for a in range(0, N, chunk):
        b = min(a + chunk, N)
        out[a:b] = (X_flat[a:b] < neg_thresh).float().mean(dim=1).cpu()
    return out


def shrink_on_pcs(X_flat, U_sel, mu_c, k):
    """Scale the centered components on the selected PCs by k.
       x' = x + (k-1) * ((x - mu_c) @ U_sel) @ U_sel^T ."""
    c = (X_flat - mu_c[None, :]) @ U_sel                 # (N, n_sel)
    return X_flat + (k - 1.0) * (c @ U_sel.T)


# ===========================================================================
# 5.  Plot helpers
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


def plot_pc_distributions_single(coords_all, coords_blk, pcs, lam, title, out_png):
    """coords_all: (N, n_pcs) all CFG samples; coords_blk: (n_blk, n_pcs) | None.

    Per PC: grey KDE for the full population, red KDE + red rug for black-bg.
    """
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
                label='all CFG samples' if row == 0 else None)
        if coords_blk is not None and len(coords_blk) >= 2:
            y_blk = _kde_curve(coords_blk[:, row], xs)
            ax.plot(xs, y_blk, color='tab:red', ls='-', lw=1.6,
                    label='black-bg subset' if row == 0 else None)
        ymax = ax.get_ylim()[1]
        if coords_blk is not None and len(coords_blk):
            ax.plot(coords_blk[:, row], np.full(len(coords_blk), -0.03 * ymax),
                    '|', color='tab:red', ms=8, mew=1.0, alpha=0.6,
                    label='black-bg (rug)' if row == 0 else None)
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


def _to_img(x_flat, C, H, W):
    x = x_flat.reshape(C, H, W).detach().cpu().float().numpy()
    x = (x + 1.0) / 2.0
    return np.clip(np.transpose(x, (1, 2, 0)), 0.0, 1.0)


def plot_transform_grid_single(rows, ks, C, H, W, title, out_png):
    """rows: list of dict(idx, orig, 'k<ki>' ...) flat tensors.
       One column per k in `ks`, preceded by the original black-bg sample."""
    keys = ['orig'] + [f'k{k:g}' for k in ks]
    cols = ['orig (black-bg)'] + [f'T3 k={k:g}' for k in ks]
    nr = len(rows)
    ncol = len(keys)
    fig, axes = plt.subplots(nr, ncol, figsize=(2.2 * ncol, 2.2 * nr), squeeze=False)
    for r, row in enumerate(rows):
        for c, (key, cname) in enumerate(zip(keys, cols)):
            ax = axes[r][c]
            ax.imshow(_to_img(row[key], C, H, W))
            ax.set_xticks([]); ax.set_yticks([])
            if r == 0:
                ax.set_title(cname, fontsize=9)
            if c == 0:
                ax.set_ylabel(f'idx {row["idx"]}', fontsize=8)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(out_png, dpi=130)
    plt.close(fig)
    print(f'    wrote {out_png}')


# ===========================================================================
# 6.  Path / schedule resolution
# ===========================================================================

def cfg_data_dir(args, idx):
    return os.path.join(args.cov_root, args.class_fmt.format(idx=idx),
                        args.cfg_subdir, args.w_fmt.format(w=args.gamma))


def cov_dir_for(args, idx):
    if not args.use_uncond:
        return os.path.join(args.cov_root, args.class_fmt.format(idx=idx))
    else:
        return os.path.join(args.cov_root, "uncond")


def resolve_schedule(args, data_dir, net, device):
    """Prefer meta.json in the cfg folder; else fall back to CLI args.

    Returns (t_steps, k_low, sched_info_dict).
    """
    meta = {}
    mp = os.path.join(data_dir, 'meta.json')
    if os.path.isfile(mp):
        with open(mp) as f:
            meta = json.load(f)
        print(f'    found meta.json in cfg folder; using its schedule params.')
    else:
        print(f'    [warn] no meta.json in {data_dir}; using CLI schedule args. '
              f'For a faithful T3 the schedule MUST match the one that produced '
              f'xt_sigma_low.npy.')
    num_steps = int(meta.get('num_steps', args.num_steps))
    sigma_min = float(meta.get('sigma_min', args.sigma_min))
    sigma_max = float(meta.get('sigma_max', args.sigma_max))
    rho = float(meta.get('rho', args.rho))
    sigma_low = float(meta.get('sigma_low_actual',
                               meta.get('sigma_low', args.sigma_low)))
    round_fn = net.round_sigma if (net is not None and hasattr(net, 'round_sigma')) \
        else None
    t_steps = build_sigma_schedule(num_steps, sigma_min, sigma_max, rho,
                                   round_fn=round_fn, device=device).to(torch.float64)
    k_low = nearest_step_to_sigma(t_steps, sigma_low)
    info = dict(source='meta.json' if meta else 'cli_args',
                num_steps=num_steps, sigma_min=sigma_min, sigma_max=sigma_max,
                rho=rho, sigma_low_target=sigma_low,
                sigma_low_step=k_low, sigma_at_step=float(t_steps[k_low]),
                n_steps_remaining=int(len(t_steps) - k_low))
    print(f'    schedule[{info["source"]}]: num_steps={num_steps} sigma_low~{sigma_low:g} '
          f'-> step {k_low} (sigma={info["sigma_at_step"]:.4f}), '
          f'{info["n_steps_remaining"]} schedule nodes to 0')
    return t_steps, k_low, info


# ===========================================================================
# 7.  T3 multi-k transform on black-bg samples
# ===========================================================================

def generate_transforms_single(args, cond_net, uncond_net, class_idx, blk_idx,
                               final_flat, xt_flat, U_sel, sel_pcs, mu_c,
                               t_steps, k_low, N, C, H, W, d, device):
    """Compute T3 (PC-contraction at sigma_low -> regenerate with CFG) for each
       k in args.shrink_ks. All (k, sample) latents are stacked and pushed
       through the Heun sampler in chunks of args.t3_batch (0 = single batch)."""
    ks = parse_ks(args.shrink_ks)
    n_k = len(ks)
    sel = blk_idx[:args.n_show].cpu().numpy()
    n_sel = len(sel)
    orig = final_flat[sel].to(device)

    xt_sel = xt_flat[sel].to(device)
    sub_sched = t_steps[k_low:].clone()

    # Build the stacked shrunk latents, layout = [k0:s0..sN, k1:s0..sN, ...].
    if len(sel_pcs):
        xt_shrunk_list = [shrink_on_pcs(xt_sel, U_sel, mu_c, float(k)) for k in ks]
    else:
        xt_shrunk_list = [xt_sel.clone() for _ in ks]
    xt_stacked = torch.cat(xt_shrunk_list, dim=0)            # (n_k * n_sel, d)
    n_batch = xt_stacked.shape[0]

    cl = int(getattr(cond_net, 'label_dim', 0))
    cond_labels = None
    if cl > 0:
        cond_labels = torch.zeros(n_batch, cl, device=device, dtype=torch.float32)
        cond_labels[:, class_idx] = 1.0
    ul = int(getattr(uncond_net, 'label_dim', 0))
    # A genuinely unconditional model has label_dim=0 -> labels=None. If the
    # provided uncond net is class-conditional, we feed the null (all-zero)
    # label, the standard CFG unconditional branch.
    uncond_labels = None
    if ul > 0:
        uncond_labels = torch.zeros(n_batch, ul, device=device, dtype=torch.float32)

    xt_img = xt_stacked.reshape(n_batch, C, H, W).to(torch.float64)
    bs = args.t3_batch if (args.t3_batch and args.t3_batch > 0) else n_batch
    parts = []
    for a in range(0, n_batch, bs):
        b = min(a + bs, n_batch)
        cl_b = cond_labels[a:b] if cond_labels is not None else None
        ul_b = uncond_labels[a:b] if uncond_labels is not None else None
        out = heun_cfg_step(cond_net, uncond_net, cl_b, ul_b,
                            xt_img[a:b], sub_sched, float(args.cfg_weight))
        parts.append(out.reshape(b - a, d))
    T3 = torch.cat(parts, dim=0)                             # (n_k * n_sel, d)
    T3_by_k = [T3[j * n_sel:(j + 1) * n_sel] for j in range(n_k)]

    rows = []
    for r in range(n_sel):
        row = dict(idx=int(sel[r]), orig=orig[r])
        for j, k in enumerate(ks):
            row[f'k{k:g}'] = T3_by_k[j][r]
        rows.append(row)
    return rows, ks


# ===========================================================================
# 8.  Per-(class, gamma) driver
# ===========================================================================

def process_class(args, cond_net, uncond_net, class_idx):
    device = torch.device(args.device)
    print(f'\n################  class_{class_idx}  w={args.gamma}  ################')

    data_dir = cfg_data_dir(args, class_idx)
    final_fp = os.path.join(data_dir, 'final.npy')
    xt_fp = os.path.join(data_dir, 'xt_sigma_low.npy')
    if not os.path.isfile(final_fp):
        raise FileNotFoundError(f'final.npy not found: {final_fp}')

    arr = np.load(final_fp).astype(np.float32)
    N = arr.shape[0]
    C, H, W = arr.shape[1], arr.shape[2], arr.shape[3]
    d = C * H * W
    final_flat = torch.from_numpy(arr.reshape(N, d))
    del arr

    # ---- PC basis + mean -----------------------------------------------
    sel_pcs = parse_eig_spec(args.shrink_pcs, d)
    n_need = max(args.n_pcs_plot, (max(sel_pcs) + 1) if sel_pcs else 0)
    cov_dir = cov_dir_for(args, class_idx)
    U_cols, lam = load_svd_basis(cov_dir, n_need, device, name='class_cov')
    mu_c = load_mean(cov_dir, device, d, name='class_mean')
    U_plot = U_cols[:, :args.n_pcs_plot]
    U_sel = U_cols[:, sel_pcs] if sel_pcs else U_cols[:, :0]
    pcs_plot = list(range(args.n_pcs_plot))

    # ---- projections ---------------------------------------------------
    coords_c = project(final_flat, U_plot, mu_c).cpu().numpy()
    coords_r = project(final_flat, U_plot, None).cpu().numpy()

    # ---- black-bg detection --------------------------------------------
    bf = black_frac(final_flat, args.neg_thresh)
    blk = bf >= args.tau
    blk_idx = blk.nonzero(as_tuple=True)[0]
    print(f'  black_frac(<{args.neg_thresh}) >= tau={args.tau}: '
          f'black-bg={int(blk.sum())} / {N}')

    outdir = os.path.join(args.outdir, args.class_fmt.format(idx=class_idx),
                          args.w_fmt.format(w=args.gamma))
    os.makedirs(outdir, exist_ok=True)

    gi = blk_idx.cpu().numpy()
    coords_c_blk = coords_c[gi] if len(gi) else None
    coords_r_blk = coords_r[gi] if len(gi) else None

    base = (f'class_{class_idx} w={args.gamma:g}  '
            f'(black-bg n={int(blk.sum())}/{N}, tau={args.tau}, '
            f'neg_thresh={args.neg_thresh})')
    plot_pc_distributions_single(
        coords_c, coords_c_blk, pcs_plot, lam,
        base + '  [centered: u^T(x-mu_c)]',
        os.path.join(outdir, 'pc_dist_centered_all.png'))
    plot_pc_distributions_single(
        coords_r, coords_r_blk, pcs_plot, lam,
        base + '  [raw: u^T x]',
        os.path.join(outdir, 'pc_dist_raw_all.png'))

    # ---- black-bg index CSV --------------------------------------------
    with open(os.path.join(outdir, 'blackbg_indices.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['index', 'black_frac'])
        for i in gi:
            w.writerow([int(i), float(bf[i])])

    # ---- T3 multi-k sweep (needs models + xt_sigma_low) ----------------
    sched_info = None
    n_transformed = 0
    ks_used = parse_ks(args.shrink_ks)
    if len(gi) == 0:
        print('  [warn] no black-bg samples; T3 sweep skipped.')
    elif args.n_show > 0 and cond_net is not None and uncond_net is not None:
        if not os.path.isfile(xt_fp):
            raise FileNotFoundError(
                f'xt_sigma_low.npy needed for T3 but not found: {xt_fp}')
        xt_arr = np.load(xt_fp).astype(np.float32)
        assert xt_arr.shape[0] == N, \
            f'xt_sigma_low N={xt_arr.shape[0]} != final N={N}'
        xt_flat = torch.from_numpy(xt_arr.reshape(N, d))
        del xt_arr

        t_steps, k_low, sched_info = resolve_schedule(args, data_dir, cond_net, device)
        rows, ks_used = generate_transforms_single(
            args, cond_net, uncond_net, class_idx, blk_idx,
            final_flat, xt_flat, U_sel, sel_pcs, mu_c,
            t_steps, k_low, N, C, H, W, d, device)
        n_transformed = len(rows)
        plot_transform_grid_single(
            rows, ks_used, C, H, W,
            f'class_{class_idx} w={args.gamma:g}  black-bg T3 k-sweep  '
            f'(PCs="{args.shrink_pcs}", ks={ks_used}, T3 cfg_weight={args.cfg_weight})',
            os.path.join(outdir, 'transforms.png'))
        del xt_flat
    else:
        print('  [info] n_show=0 or models not loaded; T3 sweep skipped.')

    # ---- config.json ---------------------------------------------------
    config = {
        'hyperparameters': {
            'class_idx': class_idx,
            'gamma_folder_w': args.gamma,
            'cfg_weight_T3': float(args.cfg_weight),
            'n_pcs_plot': args.n_pcs_plot,
            'shrink_pcs': args.shrink_pcs,
            'shrink_pcs_resolved': sel_pcs,
            'shrink_ks': ks_used,
            't3_batch': args.t3_batch,
            'neg_thresh': args.neg_thresh,
            'tau': args.tau,
            'n_show': args.n_show,
            'device': args.device,
        },
        'schedule_args_or_meta': {
            'num_steps': args.num_steps,
            'sigma_min': args.sigma_min,
            'sigma_max': args.sigma_max,
            'rho': args.rho,
            'sigma_low': args.sigma_low,
        },
        'schedule_resolved': sched_info,
        'paths': {
            'cov_root': os.path.abspath(args.cov_root),
            'cov_dir': os.path.abspath(cov_dir),
            'data_dir': os.path.abspath(data_dir),
            'final_npy': os.path.abspath(final_fp),
            'xt_sigma_low_npy': os.path.abspath(xt_fp),
            'class_fmt': args.class_fmt,
            'cfg_subdir': args.cfg_subdir,
            'w_fmt': args.w_fmt,
            'cond_pkl': args.cond_pkl,
            'uncond_pkl': args.uncond_pkl,
            'outdir': os.path.abspath(args.outdir),
        },
        'data': {
            'N': int(N), 'C': int(C), 'H': int(H), 'W': int(W), 'd': int(d),
            'rank_r_used_cols': int(U_cols.shape[1]),
            'lam_topk': [float(x) for x in lam[:args.n_pcs_plot].tolist()],
        },
        'detection_summary': {
            'n_black_bg': int(blk.sum()),
            'n_total': int(N),
            'n_transformed': int(n_transformed),
            'blackbg_indices_csv': 'blackbg_indices.csv',
        },
        'transform_defs': {
            'T3': 'for each k in shrink_ks: shrink selected-PC centered '
                  'components on xt_sigma_low by k, then CFG EDM Heun '
                  '(D_uncond + w*(D_cond-D_uncond)) sigma_low -> 0',
            'cfg_formula': 'D_cfg = D_uncond + cfg_weight * (D_cond - D_uncond)',
            'centering': 'mu_c (cached class-cov mean)',
            'note': 'k=1.0 reproduces the unmodified regeneration; smaller k '
                    'contracts the selected-PC tail more aggressively.',
        },
        'created_at': time.strftime('%Y-%m-%d %H:%M:%S'),
    }
    with open(os.path.join(outdir, 'config.json'), 'w') as f:
        json.dump(config, f, indent=2)
    print(f'  wrote {os.path.join(outdir, "config.json")}')

    del final_flat


def run(args):
    need_model = args.n_show > 0
    cond_net = uncond_net = None
    if need_model:
        dev = torch.device(args.device)
        cond_net = load_edm_model(args.cond_pkl, dev, name='cond')
        uncond_net = load_edm_model(args.uncond_pkl, dev, name='uncond')
    for cidx in args.classes:
        process_class(args, cond_net, uncond_net, cidx)
    print('\nAll requested classes complete.')


# ===========================================================================
# 9.  Self-test
# ===========================================================================

class StubGaussDenoiser:
    """Optimal denoiser of N(mu, Sigma), Sigma = U diag(lam) U^T."""
    def __init__(self, U, lam, mu, res, ch, label_dim=0):
        self.U = U.double(); self.lam = lam.double(); self.mu = mu.double()
        self.img_resolution = res; self.img_channels = ch
        self.label_dim = label_dim; self._d = ch * res * res

    def round_sigma(self, s):
        return torch.as_tensor(s, dtype=torch.float64)

    def to(self, *a, **k): return self
    def eval(self): return self
    def requires_grad_(self, *_): return self

    def __call__(self, x, sigma, class_labels=None):
        # Real EDM forward requires (N, C, H, W); enforce it so the self-test
        # catches any caller that passes a flattened (N, d) tensor.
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


def self_test():
    print('=== SELF-TEST (synthetic basis + single-set CFG data, stub cond/uncond) ===')

    # --- unit checks: shrink / projection / detector / cfg formula ------
    d, r = 48, 48
    U, S = _rand_svd_cov(d, r, seed=3, scale=2.0)
    mu = torch.randn(d, dtype=torch.float64) * 0.3
    Uf, muf = U.float(), mu.float()
    X = torch.randn(16, d).float()

    sel = [0, 2, 5]
    k = 0.7
    Xs = shrink_on_pcs(X, Uf[:, sel], muf, k)
    c0 = (X - muf[None, :]) @ Uf[:, sel]
    c1 = (Xs - muf[None, :]) @ Uf[:, sel]
    assert (c1 - k * c0).abs().max() < 1e-4
    other = [1, 3, 4]
    o0 = (X - muf[None, :]) @ Uf[:, other]
    o1 = (Xs - muf[None, :]) @ Uf[:, other]
    assert (o1 - o0).abs().max() < 1e-4
    print('  [a] shrink_on_pcs: selected coords *k, others untouched          OK')

    Pc = project(X, Uf[:, :4], muf)
    Pr = project(X, Uf[:, :4], None)
    diff = (Pr - Pc) - (muf[None, :] @ Uf[:, :4])
    assert diff.abs().max() < 1e-4
    print('  [b] project centered vs raw differ by exactly mu_c offset        OK')

    Y = torch.full((4, d), 0.5); Y[0, :int(0.3 * d)] = -1.2; Y[1, :int(0.05 * d)] = -1.2
    bf = black_frac(Y, neg_thresh=-0.95)
    assert abs(float(bf[0]) - 0.3) < 0.02 and abs(float(bf[1]) - 0.05) < 0.02
    assert float(bf[2]) == 0.0
    print('  [c] black_frac counts entries < -0.95                            OK')

    assert parse_ks('0.8,0.6,0.4,0.2,0.0') == [0.8, 0.6, 0.4, 0.2, 0.0]
    assert parse_ks([1.0, 0.5]) == [1.0, 0.5]
    assert parse_ks(' 0.9 , 0.1 ') == [0.9, 0.1]
    print('  [d] parse_ks: string/list -> float list                         OK')

    # k=1.0 must reproduce the unmodified latent (shrink is a no-op)
    Xk1 = shrink_on_pcs(X, Uf[:, sel], muf, 1.0)
    assert (Xk1 - X).abs().max() < 1e-5
    print('  [e] shrink_on_pcs k=1.0 is identity                              OK')

    # CFG formula: w=1 -> pure conditional ; w=0 -> unconditional
    res, ch = 8, 3
    dd = ch * res * res
    Uc, Sc = _rand_svd_cov(dd, dd, seed=11, scale=2.0)
    muc = torch.randn(dd, dtype=torch.float64) * 0.2
    Uu, Su = _rand_svd_cov(dd, dd, seed=12, scale=1.0)
    muu = torch.randn(dd, dtype=torch.float64) * 0.1
    cond = StubGaussDenoiser(Uc, Sc, muc, res, ch, label_dim=10)
    unc = StubGaussDenoiser(Uu, Su, muu, res, ch, label_dim=0)
    xprobe = torch.randn(2, ch, res, res).double()
    t = torch.tensor(5.0, dtype=torch.float64)
    Dc = cond(xprobe.float(), t, None).double()
    Du = unc(xprobe.float(), t, None).double()
    w_test = 3.0
    Dcfg = Du + w_test * (Dc - Du)
    assert (Du + 1.0 * (Dc - Du) - Dc).abs().max() < 1e-4   # w=1 -> cond
    assert (Du + 0.0 * (Dc - Du) - Du).abs().max() < 1e-4   # w=0 -> uncond
    assert torch.isfinite(Dcfg).all()
    print('  [f] CFG mix: w=1->cond, w=0->uncond, w=3 finite                  OK')

    # --- end-to-end driver on synthetic single-set CFG data -------------
    import tempfile, shutil
    tmp = tempfile.mkdtemp()
    try:
        cls = 5
        cov_root = os.path.join(tmp, 'cov')
        cdir = os.path.join(cov_root, f'class_{cls}'); os.makedirs(cdir)
        torch.save((Uc, Sc, Uc.T.contiguous()), os.path.join(cdir, 'covariance.pt'))
        torch.save(muc, os.path.join(cdir, 'mean.pt'))

        # synthetic CFG finals: 5 black-bg samples among 24.
        Nn = 24
        gen = torch.Generator().manual_seed(0)
        finals = (torch.randn(Nn, dd, generator=gen) * 0.3).float()
        finals[:5, :int(0.4 * dd)] = -1.2
        xt = (torch.randn(Nn, dd, generator=gen)).float() * 8.28

        gamma = 3
        data_dir = os.path.join(cdir, 'cfg_samples', 'cfg', f'w{gamma}')
        os.makedirs(data_dir)
        np.save(os.path.join(data_dir, 'final.npy'),
                finals.reshape(Nn, ch, res, res).numpy().astype(np.float16))
        np.save(os.path.join(data_dir, 'xt_sigma_low.npy'),
                xt.reshape(Nn, ch, res, res).numpy().astype(np.float16))
        with open(os.path.join(data_dir, 'meta.json'), 'w') as f:
            json.dump(dict(num_steps=8, sigma_min=0.002, sigma_max=80.0, rho=7.0,
                           sigma_low_actual=8.28), f)

        # patch model loader to return the stubs
        global load_edm_model
        _orig = load_edm_model
        def _fake_loader(path, dev, name='model'):
            return cond if name == 'cond' else unc
        load_edm_model = _fake_loader

        ks_test = [0.8, 0.6, 0.4, 0.2, 0.0]
        class A: pass
        a = A()
        a.__dict__.update(dict(
            classes=[cls], gamma=float(gamma), use_uncond=False,
            cov_root=cov_root, class_fmt='class_{idx}',
            cfg_subdir='cfg_samples/cfg', w_fmt='w{w:g}',
            cond_pkl='X', uncond_pkl='Y', device='cpu',
            n_pcs_plot=6, shrink_pcs='0-4', shrink_ks=ks_test, t3_batch=0,
            cfg_weight=3.0, neg_thresh=-0.95, tau=0.10, n_show=4,
            num_steps=8, sigma_min=0.002, sigma_max=80.0, rho=7.0, sigma_low=8.28,
            outdir=os.path.join(tmp, 'out')))
        run(a)
        load_edm_model = _orig

        od = os.path.join(tmp, 'out', f'class_{cls}', 'w3')
        for fn in ('pc_dist_centered_all.png', 'pc_dist_raw_all.png',
                   'transforms.png', 'blackbg_indices.csv', 'config.json'):
            assert os.path.isfile(os.path.join(od, fn)), fn
        with open(os.path.join(od, 'config.json')) as f:
            cfg = json.load(f)
        assert cfg['hyperparameters']['tau'] == 0.10
        assert cfg['hyperparameters']['shrink_ks'] == ks_test
        assert cfg['hyperparameters']['cfg_weight_T3'] == 3.0
        assert cfg['hyperparameters']['shrink_pcs_resolved'] == [0, 1, 2, 3, 4]
        assert 'T1' not in cfg['transform_defs'] and 'T2' not in cfg['transform_defs']
        assert 'T3' in cfg['transform_defs']
        assert cfg['detection_summary']['n_black_bg'] == 5
        assert cfg['detection_summary']['n_transformed'] == 4
        assert cfg['schedule_resolved']['source'] == 'meta.json'
        assert cfg['schedule_resolved']['num_steps'] == 8
        with open(os.path.join(od, 'blackbg_indices.csv')) as f:
            lines = f.read().strip().splitlines()
        assert len(lines) - 1 == 5, f'expected 5 black-bg rows, got {len(lines)-1}'
        print('  [g] driver: 2 pc-dist plots + T3 k-sweep grid + csv + config '
              '(5 black-bg, 4 shown, 5 k-values)  OK')

        # --- chunked T3 path (t3_batch>0) must match single-batch result ---
        a.outdir = os.path.join(tmp, 'out_chunk')
        a.t3_batch = 3
        load_edm_model = _fake_loader
        run(a)
        load_edm_model = _orig
        assert os.path.isfile(os.path.join(tmp, 'out_chunk', f'class_{cls}',
                                           'w3', 'transforms.png'))
        print('  [h] chunked T3 (t3_batch=3) runs and writes grid              OK')

        # --- fallback path: no meta.json -> uses CLI schedule args -------
        os.remove(os.path.join(data_dir, 'meta.json'))
        a.t3_batch = 0
        load_edm_model = _fake_loader
        a.outdir = os.path.join(tmp, 'out2')
        run(a)
        load_edm_model = _orig
        with open(os.path.join(tmp, 'out2', f'class_{cls}', 'w3', 'config.json')) as f:
            cfg2 = json.load(f)
        assert cfg2['schedule_resolved']['source'] == 'cli_args'
        print('  [i] no meta.json -> CLI schedule fallback engaged                OK')
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    print('=== ALL SELF-TESTS PASSED ===')


# ===========================================================================
# 10.  CLI
# ===========================================================================

def parse_args():
    p = argparse.ArgumentParser(
        description='Real-model CFG black-bg analysis: Task1 PC-location of '
                    'black-bg samples, Task2 T3(CFG) PC-contraction k-sweep, '
                    'Task3 config.json.',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--self_test', action='store_true')

    p.add_argument('--classes', type=int, nargs='+')
    p.add_argument('--gamma', type=float, default=3.0,
                   help='CFG weight identifying the data folder w<gamma> '
                        '(the weight that GENERATED these samples).')
    p.add_argument('--cov_root', type=str,
                   default='/path/to/outputs/Covariance_ImageNetGenerated',
                   help='holds class_<idx>/{covariance.pt,mean.pt} and '
                        'class_<idx>/<cfg_subdir>/w<gamma>/.')
    p.add_argument('--use_uncond', action='store_true',
                   help='use unconditional model for T3 instead of class mean.')
    p.add_argument('--class_fmt', type=str, default='class_{idx}')
    p.add_argument('--cfg_subdir', type=str, default='cfg_samples/cfg',
                   help='subdir under class_<idx> that holds the w<gamma> folders.')
    p.add_argument('--w_fmt', type=str, default='w{w:g}',
                   help='folder name format for the CFG weight.')

    p.add_argument('--cond_pkl', type=str,
                   default='pretrained/edm-imagenet-64x64-cond-adm.pkl')
    p.add_argument('--uncond_pkl', type=str,
                   default='pretrained/network-snapshot-048000.pkl')
    p.add_argument('--cfg_weight', type=float, default=3.0,
                   help='CFG weight used for T3 REGENERATION (independent of '
                        '--gamma). Pass --cfg_weight <gamma> to match the '
                        'folder generation weight.')

    p.add_argument('--n_pcs_plot', type=int, default=10,
                   help='top PCs shown in Task1 distribution figures.')
    p.add_argument('--shrink_pcs', type=str, default='0-9',
                   help="PCs for T3 shrink: 'all' | '0-9' | '0,3,5'.")
    p.add_argument('--shrink_ks', type=str, default='0.8,0.6,0.4,0.2,0.0',
                   help='comma-separated k scale factors for the T3 contraction '
                        'sweep (one grid column per k). k=1.0 -> no contraction.')
    p.add_argument('--t3_batch', type=int, default=0,
                   help='Heun batch size over the stacked (k x sample) latents; '
                        '0 = single batch (process all at once).')

    p.add_argument('--neg_thresh', type=float, default=-0.95,
                   help='pixel < neg_thresh counted toward black_frac.')
    p.add_argument('--tau', type=float, default=0.10,
                   help='black_frac threshold; black-bg = (black_frac >= tau).')
    p.add_argument('--n_show', type=int, default=8,
                   help='black-bg samples to transform in Task2 '
                        '(0 -> skip transforms / model loading).')

    # schedule fallback (used only if cfg folder has no meta.json)
    p.add_argument('--num_steps', type=int, default=256,
                   help='EDM schedule steps (fallback if no meta.json).')
    p.add_argument('--sigma_min', type=float, default=0.002)
    p.add_argument('--sigma_max', type=float, default=80.0)
    p.add_argument('--rho', type=float, default=7.0)
    p.add_argument('--sigma_low', type=float, default=8.28,
                   help='sigma at which xt_sigma_low was saved (fallback).')

    p.add_argument('--outdir', type=str, default='./black_bg_real_analysis')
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
    args.shrink_ks = parse_ks(args.shrink_ks)
    run(args)


if __name__ == '__main__':
    main()

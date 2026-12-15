#!/usr/bin/env python3
"""
Visualize top positive / negative CPC eigenvectors for an EDM2 *latent*
covariance, mapped to image space through the model's own VAE decoder.

This is the latent-space analog of the pixel-space Figure 4(b) / Figs 19-20
visualizer. The key difference from pixel space:

    A latent eigenvector v of (Sigma_c - Sigma_Y) is a *direction* in the
    4x64x64 latent space, not an RGB image and not a valid latent. Feeding v
    (or its min-max image) straight into the VAE produces out-of-distribution
    garbage. Instead we anchor at the class mean mu_c and decode a perturbation
    pair:

        I+  = decode(mu_c + alpha * v_k)
        I-  = decode(mu_c - alpha * v_k)

    The "image-space PC" is the difference  dI_k = I+ - I-. To first order
    dI_k ~= 2*alpha * J_D(mu_c) v_k  (J_D = VAE decoder Jacobian), i.e. the
    linearized image of the latent direction v_k anchored at mu_c. mu_c cancels
    in the difference, leaving the pure directional content. We also keep the
    two endpoint decodes I+/I- for interpretation (what the CPC actually does
    to a real class sample: saturation, texture, background, etc.).

Scaling (alpha) modes:
    classvar (default): alpha_k = k * sqrt(v_k^T Sigma_c v_k)  -> a k-sigma
        traversal along the *class* distribution. Keeps the perturbation
        in-distribution and makes magnitudes comparable across PCs.
    eig:                alpha_k = k * sqrt(|lambda_k|)
    fixed:              alpha_k = alpha  (same for every PC)

VAE: loaded from the EDM2 network pickle (data['encoder'], a
StabilityVAEEncoder for img512 models) so the exact same VAE + latent
normalization the model uses is applied. Requires the edm2 repo importable
(dnnlib / training.encoders) and the cached sd-vae-ft-mse. Use --mock for a
dry run without the VAE.

Usage (real run):
    python visualize_cpcs_edm2_latent.py \
        --stats_dir   /path/to/outputs/Covariance_ImageNetGenerated \
        --out_dir     ./out \
        --class_idx   207 \
        --net_pkl     pretrained/edm2-img512-s-2147483-0.070.pkl \
        --n_show 25 --scale_mode classvar --k 3.0

Self-test (no cluster data, no VAE; needs only torch + matplotlib):
    python visualize_cpcs_edm2_latent.py --selftest
"""
import os
import sys
import time
import argparse
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


# --------------------------------------------------------------------------- #
# eigendecomposition
# --------------------------------------------------------------------------- #
def safe_eigh(M, device, dtype=torch.float32):
    """Symmetric eigendecomposition, returned in DESCENDING eigenvalue order.

    Defaults to float32: on Blackwell GPUs fp64 is throttled (~1/64 of fp32),
    so eigh on an fp32-cast symmetric PSD/indefinite matrix is the practical
    choice for 16384x16384 covariance differences.
    """
    sym = 0.5 * (M + M.T)
    try:
        evals, evecs = torch.linalg.eigh(sym.to(device, dtype))
    except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
        torch.cuda.empty_cache()
        print(f'    [fallback to CPU] {str(e)[:80]}')
        evals, evecs = torch.linalg.eigh(sym.to('cpu', dtype))
    return evals.flip(0), evecs.flip(1)   # ascending -> descending


def load_cov(path, device, dtype):
    """Load an (U, S, Vh) tuple and reconstruct the full covariance on device.

    cov = U diag(S) Vh. Stored as float32 per the covariance cache convention.
    """
    U, S, Vh = torch.load(path, map_location='cpu')
    U = U.to(device, dtype)
    S = S.to(device, dtype)
    Vh = Vh.to(device, dtype)
    return (U * S.unsqueeze(0)) @ Vh   # [d,d]


def load_mean(path, device, dtype):
    mu = torch.load(path, map_location='cpu')
    if isinstance(mu, (tuple, list)):
        mu = mu[0]
    return mu.reshape(-1).to(device, dtype)


# --------------------------------------------------------------------------- #
# VAE decoding
# --------------------------------------------------------------------------- #
def get_decoder(net_pkl, device, batch_size=4):
    """Return the EDM2 encoder object (provides .decode: final latents -> uint8
    pixels). Loaded from the network pickle so the model's own VAE +
    normalization is used. Falls back to constructing a StabilityVAEEncoder.
    """
    import pickle
    import dnnlib  # noqa: requires edm2 repo on PYTHONPATH

    with dnnlib.util.open_url(net_pkl, verbose=True) as f:
        data = pickle.load(f)
    encoder = data.get('encoder', None)
    if encoder is None:
        print('  [decoder] no encoder in pkl; constructing StabilityVAEEncoder')
        encoder = dnnlib.util.construct_class_by_name(
            class_name='training.encoders.StabilityVAEEncoder')
    encoder.init(device)
    if hasattr(encoder, 'batch_size'):
        encoder.batch_size = batch_size
    return encoder


class MockEncoder:
    """Deterministic stand-in for the VAE (self-test / --mock). Maps a
    [N,C,H,W] latent to a [N,3,sH,sW] uint8 image via a fixed linear projection
    + nearest upsample. Locally linear, so it exercises the perturbation /
    difference path exactly like the real decoder's linear regime.
    """
    def __init__(self, in_ch=4, scale=8, seed=0):
        g = torch.Generator().manual_seed(seed)
        self.W = torch.randn(3, in_ch, generator=g) * 0.3   # [3, C]
        self.scale = scale

    def init(self, device):
        self.W = self.W.to(device)

    @torch.no_grad()
    def decode(self, x):                       # x: [N,C,H,W] final latents
        x = x.to(self.W.device, torch.float32)
        img = torch.einsum('oc,nchw->nohw', self.W, x)   # [N,3,H,W]
        img = torch.nn.functional.interpolate(
            img, scale_factor=self.scale, mode='nearest')  # [N,3,sH,sW]
        img = torch.sigmoid(img)               # squash to (0,1)
        return img.clamp(0, 1).mul(255).to(torch.uint8)


@torch.no_grad()
def decode_latents(encoder, latents, device, batch=4):
    """Decode [N,C,H,W] final latents -> float images [N,H',W',3] in [0,1]."""
    outs = []
    for i in range(0, latents.shape[0], batch):
        chunk = latents[i:i + batch].to(device)
        img = encoder.decode(chunk)            # uint8 [b,3,H',W']
        img = img.to(torch.float32).div(255.0).permute(0, 2, 3, 1).cpu()
        outs.append(img)
    return torch.cat(outs, dim=0)              # [N,H',W',3]


# --------------------------------------------------------------------------- #
# display
# --------------------------------------------------------------------------- #
def per_tile_minmax(img):
    """Per-tile min-max normalize a [H,W,3] (or [H,W]) float array to [0,1]."""
    lo, hi = float(img.min()), float(img.max())
    return ((img - lo) / (hi - lo + 1e-12)).clip(0, 1)


def plot_grid(imgs, vals, title, out_path, normalize=True):
    """Tile pre-rendered images. imgs: [n,H,W,3] float (any range)."""
    n = imgs.shape[0]
    cols = int(np.ceil(np.sqrt(n)))
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.6, rows * 1.8))
    axes = np.array(axes).reshape(rows, cols)
    for k in range(rows * cols):
        ax = axes[k // cols, k % cols]
        ax.axis('off')
        if k < n:
            tile = per_tile_minmax(imgs[k]) if normalize else imgs[k].clip(0, 1)
            ax.imshow(tile)
            ax.set_title(f'#{k+1}\n$\\lambda$={float(vals[k]):+.3f}', fontsize=8)
    fig.suptitle(title, fontsize=11)
    plt.tight_layout(rect=(0, 0, 1, 0.97))
    plt.savefig(out_path, dpi=130, bbox_inches='tight')
    plt.close()


# --------------------------------------------------------------------------- #
# core
# --------------------------------------------------------------------------- #
def compute_alpha(scale_mode, Vsel, cov_c, evals_sel, k, alpha_const):
    """Per-PC perturbation magnitude. Vsel: [d,n]."""
    if scale_mode == 'classvar':
        SV = cov_c @ Vsel                          # [d,n]
        var = (SV * Vsel).sum(dim=0)               # v^T Sigma_c v, [n]
        return k * var.clamp_min(1e-12).sqrt()
    if scale_mode == 'eig':
        return k * evals_sel.abs().clamp_min(1e-12).sqrt()
    if scale_mode == 'fixed':
        return torch.full((Vsel.shape[1],), float(alpha_const),
                          device=Vsel.device, dtype=Vsel.dtype)
    raise ValueError(scale_mode)


def build_perturbations(mu, Vsel, alpha, C, H, W):
    """mu:[d]  Vsel:[d,n]  alpha:[n] -> (plus, minus) each [n,C,H,W]."""
    n = Vsel.shape[1]
    mu_ = mu.reshape(1, C, H, W)
    V_chw = Vsel.t().reshape(n, C, H, W)
    a = alpha.reshape(n, 1, 1, 1)
    return mu_ + a * V_chw, mu_ - a * V_chw


def run(args, encoder):
    device = torch.device(args.device if (torch.cuda.is_available()
                          or args.device == 'cpu') else 'cpu')
    dtype = torch.float64 if args.dtype == 'float64' else torch.float32
    C, H, W = args.img_c, args.img_h, args.img_w
    d = C * H * W

    out_dir = os.path.join(args.out_dir, f'class_{args.class_idx}',
                           'cpc_visualization_latent')
    cond_dir = os.path.join(args.stats_dir, f'class_{args.class_idx}')
    uncond_dir = os.path.join(args.stats_dir, 'uncond')
    os.makedirs(out_dir, exist_ok=True)

    print('Loading covariances and means ...')
    cov_c = load_cov(os.path.join(cond_dir, 'covariance.pt'), device, dtype)
    cov_uc = load_cov(os.path.join(uncond_dir, 'covariance.pt'), device, dtype)
    mu_c = load_mean(os.path.join(cond_dir, 'mean.pt'), device, dtype)
    mu_uc = (load_mean(os.path.join(uncond_dir, 'mean.pt'), device, dtype)
             if args.neg_anchor == 'uncond' else None)

    assert cov_c.shape[0] == d, (
        f'covariance dim {cov_c.shape[0]} != C*H*W = {d}')

    name = 'CFG_vs_uc'
    print(f'\n=== {name} : eigendecomp of (Sigma_c - Sigma_uncond) ===')
    t0 = time.time()
    diff = cov_c - cov_uc
    evals, evecs = safe_eigh(diff, device, dtype)
    del diff
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    print(f'  eigh done in {time.time()-t0:.1f}s')

    n_pos = int((evals > 0).sum())
    n_neg = int((evals < 0).sum())
    print(f'  total: {n_pos} positive, {n_neg} negative CPCs')

    N = args.n_show
    pos_vecs, pos_vals = evecs[:, :N], evals[:N]
    neg_vecs = evecs[:, -N:].flip(1)           # #1 = most negative
    neg_vals = evals[-N:].flip(0)
    print(f'  top + lambda: {float(pos_vals[0]):+.3f} ... {float(pos_vals[-1]):+.3f}')
    print(f'  top - lambda: {float(neg_vals[0]):+.3f} ... {float(neg_vals[-1]):+.3f}')

    saved = {'eigvals': evals.cpu(),
             'top_positive_eigvecs': pos_vecs.cpu(),
             'top_positive_eigvals': pos_vals.cpu(),
             'top_negative_eigvecs': neg_vecs.cpu(),
             'top_negative_eigvals': neg_vals.cpu(),
             'n_positive_total': n_pos, 'n_negative_total': n_neg}

    for tag, vecs, vals, anchor in [
            ('positive', pos_vecs, pos_vals, mu_c),
            ('negative', neg_vecs, neg_vals,
             mu_uc if mu_uc is not None else mu_c)]:
        print(f'\n  -- decoding {tag} CPCs ({args.scale_mode}, k={args.k}) --')
        alpha = compute_alpha(args.scale_mode, vecs, cov_c, vals,
                              args.k, args.alpha)
        plus, minus = build_perturbations(anchor, vecs, alpha, C, H, W)

        I_plus = decode_latents(encoder, plus, device, args.decode_batch).numpy()
        I_minus = decode_latents(encoder, minus, device, args.decode_batch).numpy()
        I_diff = I_plus - I_minus              # image-space PC (signed)

        total = n_pos if tag == 'positive' else n_neg
        plot_grid(I_diff, vals,
                  f'top {N} {tag.upper()} CPC  ->  image-space PC '
                  f'(decode(mu+a v) - decode(mu-a v))   '
                  f'({total} {tag} eigvals total)',
                  os.path.join(out_dir, f'{name}_{tag}_diff.png'),
                  normalize=True)
        print(f'    wrote {name}_{tag}_diff.png')

        if args.save_endpoints:
            plot_grid(I_plus, vals,
                      f'top {N} {tag.upper()} CPC  ->  decode(mu + a v)',
                      os.path.join(out_dir, f'{name}_{tag}_plus.png'),
                      normalize=False)
            plot_grid(I_minus, vals,
                      f'top {N} {tag.upper()} CPC  ->  decode(mu - a v)',
                      os.path.join(out_dir, f'{name}_{tag}_minus.png'),
                      normalize=False)
            print(f'    wrote {name}_{tag}_plus.png / _minus.png')

        np.savez_compressed(
            os.path.join(out_dir, f'{name}_{tag}_decoded.npz'),
            I_plus=I_plus, I_minus=I_minus, I_diff=I_diff,
            alpha=alpha.cpu().numpy(), eigvals=vals.cpu().numpy())
        saved[f'{tag}_alpha'] = alpha.cpu()

    #torch.save(saved, os.path.join(out_dir, f'{name}_eigenpairs.pt'))
    #print(f'\nDone. Outputs in:\n  {out_dir}')
    return out_dir


# --------------------------------------------------------------------------- #
# self-test
# --------------------------------------------------------------------------- #
def selftest():
    """End-to-end run on synthetic stats with a MockEncoder. No cluster data,
    no VAE. Verifies eigendecomp ordering, k-sigma scaling, perturbation /
    difference construction, decoding shapes, and grid output.
    """
    import tempfile
    print('=== SELF-TEST ===')
    dev = torch.device('cpu')
    C, H, W = 4, 8, 8                          # tiny latent: d = 256
    d = C * H * W
    g = torch.Generator().manual_seed(0)

    tmp = tempfile.mkdtemp()
    stats = os.path.join(tmp, 'stats')
    for sub in (f'class_5', 'uncond'):
        os.makedirs(os.path.join(stats, sub), exist_ok=True)

    def fake_cov(scale):
        A = torch.randn(d, d, generator=g) * scale
        cov = A @ A.t() / d + torch.eye(d)
        U, S, Vh = torch.linalg.svd(cov)
        return U.float(), S.float(), Vh.float()

    torch.save(fake_cov(1.3), os.path.join(stats, 'class_5', 'covariance.pt'))
    torch.save(fake_cov(0.7), os.path.join(stats, 'uncond', 'covariance.pt'))
    torch.save(torch.randn(d, generator=g).float(),
               os.path.join(stats, 'class_5', 'mean.pt'))
    torch.save(torch.randn(d, generator=g).float(),
               os.path.join(stats, 'uncond', 'mean.pt'))

    args = argparse.Namespace(
        stats_dir=stats, out_dir=os.path.join(tmp, 'out'), class_idx=5,
        n_show=4, img_c=C, img_h=H, img_w=W, device='cpu', dtype='float32',
        scale_mode='classvar', k=3.0, alpha=10.0, neg_anchor='cond',
        decode_batch=4, save_endpoints=True, net_pkl=None, mock=True)

    enc = MockEncoder(in_ch=C, scale=8)
    enc.init(dev)
    out_dir = run(args, enc)

    # assertions
    pe = torch.load(os.path.join(out_dir, 'CFG_vs_uc_eigenpairs.pt'))
    ev = pe['eigvals']
    assert torch.all(ev[:-1] >= ev[1:] - 1e-4), 'eigvals not descending'
    assert torch.allclose(pe['top_positive_eigvals'], ev[:4])
    assert torch.allclose(pe['top_negative_eigvals'], ev[-4:].flip(0))
    assert (pe['positive_alpha'] > 0).all(), 'non-positive alpha'

    z = np.load(os.path.join(out_dir, 'CFG_vs_uc_positive_decoded.npz'))
    assert z['I_plus'].shape == (4, H * 8, W * 8, 3), z['I_plus'].shape
    assert np.allclose(z['I_diff'], z['I_plus'] - z['I_minus'])
    for f in ['CFG_vs_uc_positive_diff.png', 'CFG_vs_uc_negative_diff.png',
              'CFG_vs_uc_positive_plus.png', 'CFG_vs_uc_positive_minus.png']:
        assert os.path.exists(os.path.join(out_dir, f)), f
    print('\nALL SELF-TEST ASSERTIONS PASSED')
    print(f'(artifacts in {out_dir})')


# --------------------------------------------------------------------------- #
def build_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--selftest', action='store_true',
                    help='run synthetic end-to-end test (no cluster data/VAE)')
    ap.add_argument('--stats_dir',
                    help='dir containing class_{idx}/ and uncond/ stats')
    ap.add_argument('--out_dir')
    ap.add_argument('--class_idx', type=int)
    ap.add_argument('--net_pkl',
                    help='EDM2 network pkl providing the VAE (data["encoder"])')
    ap.add_argument('--mock', action='store_true',
                    help='use MockEncoder instead of the real VAE')
    ap.add_argument('--n_show', type=int, default=25)
    # latent geometry for edm2-img512-s: 4 x 64 x 64
    ap.add_argument('--img_c', type=int, default=4)
    ap.add_argument('--img_h', type=int, default=64)
    ap.add_argument('--img_w', type=int, default=64)
    # perturbation scaling
    ap.add_argument('--scale_mode', default='classvar',
                    choices=['classvar', 'eig', 'fixed'])
    ap.add_argument('--k', type=float, default=3.0,
                    help='sigma multiple for classvar / eig modes')
    ap.add_argument('--alpha', type=float, default=10.0,
                    help='fixed perturbation magnitude for scale_mode=fixed')
    ap.add_argument('--neg_anchor', default='cond', choices=['cond', 'uncond'],
                    help='anchor mean for negative CPC decoding')
    ap.add_argument('--save_endpoints', action='store_true',
                    help='also write decode(mu+av) and decode(mu-av) grids')
    ap.add_argument('--decode_batch', type=int, default=4)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--dtype', default='float32',
                    choices=['float32', 'float64'])
    return ap.parse_args()


def main():
    args = build_args()
    if args.selftest:
        selftest()
        return
    for req in ('stats_dir', 'out_dir', 'class_idx'):
        if getattr(args, req) is None:
            sys.exit(f'--{req} is required (or use --selftest)')

    device = torch.device(args.device if (torch.cuda.is_available()
                          or args.device == 'cpu') else 'cpu')
    if args.mock or args.net_pkl is None:
        print('[decoder] using MockEncoder (--mock or no --net_pkl). '
              'Outputs will NOT be real VAE images.')
        encoder = MockEncoder(in_ch=args.img_c)
        encoder.init(device)
    else:
        encoder = get_decoder(args.net_pkl, device, args.decode_batch)
    run(args, encoder)


if __name__ == '__main__':
    main()

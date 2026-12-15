"""Generate same-sign RGB RIS counts for one missing class/mode pair.

Uses the original centered initial-state intervention and EDM sampler. Outputs
are rounded to float16 before measuring, matching stored ablation images.
"""
import argparse
import json
import sys
import time
from pathlib import Path
import numpy as np
import torch

SOURCE = Path('/path/to/workspace/Linear_CFG/local-collapse-linear-regime/paper/figures/app3/source/generate_missing_ablation_counts.py').parent
EDM = SOURCE.parents[4] / 'edm'
sys.path.insert(0, str(EDM / 'centered_eigenmode_ablation'))
import generate as g


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--task', type=int, required=True)
    p.add_argument('--batch-size', type=int, default=128)
    a = p.parse_args()
    cid, rank = [(c, r) for c in (534, 535, 555) for r in range(1, 6)][a.task]
    root = SOURCE / 'same_sign_ris_50classes/generated_counts'
    root.mkdir(parents=True, exist_ok=True)
    target = root / f'class_{cid:03d}_u{rank}.npz'
    if target.exists():
        return
    torch.set_num_threads(4)
    device = torch.device('cuda')
    net = g.load_model(EDM / 'pretrained/edm-imagenet-64x64-cond-adm.pkl', EDM, device)
    sigmas = g.sigma_schedule(num_steps=32, sigma_min=.002, sigma_max=80., rho=7., round_sigma=net.round_sigma, device=device)
    basis, _, _, _ = g.load_top5_basis(EDM / f'ris_and_initial_noise_correlation/results/cache/class_{cid:03d}_top25.npz')
    mean = g.load_mean(Path(f'/path/to/outputs/Covariance_ImageNetGenerated/class_{cid}/mean.pt'))
    u = torch.as_tensor(basis[:, rank - 1], device=device)
    mu = torch.as_tensor(mean, device=device)
    counts = np.zeros((10000, 3), dtype=np.int64)
    checkpoint = target.with_suffix('.partial.npz')
    begin = 0
    if checkpoint.exists():
        with np.load(checkpoint) as saved:
            begin = int(saved['completed'])
            counts[:] = saved['counts']
    started = time.monotonic()
    for start in range(begin, 10000, a.batch_size):
        stop = min(start + a.batch_size, 10000)
        flat = (g.make_latents(list(range(start, stop)), device) * sigmas[0]).flatten(1)
        centered = flat - ((flat - mu) @ u)[:, None] * u[None, :]
        assert float(((centered - mu) @ u).abs().max()) < 1e-8
        labels = g.class_labels(net, cid, stop - start, device)
        result = g.conditional_heun(centered.reshape(-1, 3, 64, 64), net, labels, sigmas)
        image = result.cpu().numpy().astype(np.float16).astype(np.float32)
        assert np.isfinite(image).all()
        white, black = (image >= .95).all(1), (image <= -.95).all(1)
        counts[start:stop] = np.stack([m.sum((1, 2)) for m in (white | black, white, black)], axis=1)
        np.savez_compressed(checkpoint, completed=stop, counts=counts)
        print(f'class={cid} rank={rank} {stop}/10000 elapsed={time.monotonic()-started:.1f}s', flush=True)
    np.testing.assert_array_equal(counts[:, 0], counts[:, 1:].sum(1))
    np.savez_compressed(target, counts=counts, class_idx=cid, rank=rank, seed_values=np.arange(10000),
                        alpha=.95, definition='all RGB>=0.95 OR all RGB<=-0.95',
                        config=json.dumps(dict(num_steps=32,sigma_min=.002,sigma_max=80.,rho=7.,store_dtype='float16',
                        source='user confirmed same generation setup as other 47 classes; first 8 seeds replay verified')))
    checkpoint.unlink()

if __name__ == '__main__':
    main()

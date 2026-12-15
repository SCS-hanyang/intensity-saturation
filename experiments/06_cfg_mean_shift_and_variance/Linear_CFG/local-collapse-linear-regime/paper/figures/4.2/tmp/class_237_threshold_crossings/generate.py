"""Export class 237 w1-to-w2 saturation threshold crossings."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

OUT = Path('/path/to/workspace/Linear_CFG/local-collapse-linear-regime/paper/figures/4.2/tmp/class_237_threshold_crossings/generate.py').parent
ROOT = next(p for p in OUT.parents if (p / 'Linear_CFG/edm').is_dir())
RESULTS = ROOT / 'Linear_CFG/edm/ris_and_initial_noise_correlation/results'
IMAGES = Path('/path/to/outputs/Covariance_ImageNetGenerated/class_237/cfg_samples')


def display(image):
    return np.clip((image.transpose(1, 2, 0).astype(float) + 1) / 2, 0, 1)


def main():
    with np.load(RESULTS / 'raw/class_237.npz') as p:
        rank = int(np.flatnonzero(p['top_ranks'] == 1)[0])
        z = p['z_top'][:, rank].astype(float) - p['mu_projection_top'][rank] / float(p['sigma_t'])
        seeds = p['seed_values'].copy()
    with np.load(RESULTS / 'cfg_ris/cfg_ris_mask_prediction/raw/class_237.npz') as p:
        np.testing.assert_array_equal(seeds, p['seeds'])
        alpha = int(np.flatnonzero(np.isclose(p['ris_thresholds'], .95))[0])
        areas = [p['actual_count'][int(np.flatnonzero(p['weights'] == w)[0]), alpha].astype(float) / 4096 for w in (1, 2)]
    config = json.loads((IMAGES / 'config.json').read_text())
    np.testing.assert_array_equal(seeds, np.arange(config['seeds']['start'], config['seeds']['end'] + 1))
    arrays = [np.load(IMAGES / f'cfg/w{w}/final.npy', mmap_mode='r') for w in (1, 2)]
    a, b = areas
    groups = [('left_decreased', (z < -1.5) & (a > .1) & (b < .1), a-b),
              ('right_increased', (z > 1.5) & (a < .1) & (b > .1), b-a)]
    rows, counts = [], []
    for group, mask, change in groups:
        candidates = np.flatnonzero(mask)
        selected = candidates[np.lexsort((seeds[candidates], -change[candidates]))[:10]]
        print(group, 'eligible:', len(candidates), 'selected:', len(selected), flush=True)
        if len(selected) != 10:
            raise ValueError(f'{group}: fewer than 10 eligible samples')
        counts.append(dict(group=group, eligible=len(candidates), selected=len(selected)))
        folder = OUT / group
        folder.mkdir(exist_ok=True)
        overview, grid = plt.subplots(5, 4, figsize=(12, 15))
        for rank, idx in enumerate(selected, 1):
            images = [np.asarray(arr[idx], dtype=np.float32) for arr in arrays]
            for image, area in zip(images, areas):
                np.testing.assert_allclose(np.all(np.abs(image) > .95, axis=0).mean(), area[idx], rtol=0, atol=0)
            name = f'{rank:02d}_seed_{int(seeds[idx]):05d}.png'
            fig, axes = plt.subplots(1, 2, figsize=(5.2, 3.05))
            for j, (ax, image) in enumerate(zip(axes, images)):
                ax.imshow(display(image), interpolation='nearest')
                ax.set_title(f'w = {j+1}\nSatu. Area: {areas[j][idx]:.2%}')
                ax.axis('off')
                tile = grid[(rank-1)//2, ((rank-1)%2)*2+j]
                tile.imshow(display(image), interpolation='nearest')
                tile.set_title(f'#{rank} seed {seeds[idx]} | z={z[idx]:+.3f}\nw={j+1} | area={areas[j][idx]:.2%}', fontsize=9)
                tile.axis('off')
            fig.suptitle(f'Miniature pinscher (237) | seed {seeds[idx]} | z = {z[idx]:+.3f}', fontsize=10)
            fig.tight_layout(rect=(0, 0, 1, .93))
            fig.savefig(folder / name, dpi=160, bbox_inches='tight')
            plt.close(fig)
            rows.append(dict(group=group, rank=rank, class_idx=237, seed=int(seeds[idx]), sample_index=int(idx), z_centered=float(z[idx]), satu_area_w1=float(a[idx]), satu_area_w2=float(b[idx]), area_change=float(b[idx]-a[idx]), alpha=.95, area_threshold=.1, figure=str(folder / name)))
        overview.suptitle(f'Class 237: {group.replace("_", " ")} | w=1 to w=2', fontsize=15)
        overview.tight_layout(rect=(0, 0, 1, .97))
        overview.savefig(OUT / f'{group}_overview.png', dpi=150, bbox_inches='tight')
        plt.close(overview)
    with (OUT / 'samples.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (OUT / 'counts.json').write_text(json.dumps(counts, indent=2) + '\n')
    (OUT / 'README.md').write_text('''# Class 237: miniature pinscher

Comparison: w=1 to w=2, same seed, existing cfg/final.npy outputs.
Left: z < -1.5, area(w1) > 10%, area(w2) < 10%.
Right: z > 1.5, area(w1) < 10%, area(w2) > 10%.
z = z_top[:, rank1] - mu_projection_top[rank1] / sigma_t.
Area: fraction of pixels with all three RGB channels satisfying abs(raw) > 0.95.
Select the 10 largest area changes in each requested direction; break ties by seed.
Seed ordering and selected raw-image saturation counts are verified exactly.
Display: clip((raw + 1) / 2, 0, 1), nearest-neighbor interpolation.
samples.csv records the selections. counts.json records eligible sample counts.
Each group folder contains 10 paired PNGs. Overview PNGs show all pairs.
Reproduce with the workspace .venv/bin/python and this generate.py script.
''')


if __name__ == '__main__':
    main()

"""Plot exact black/white saturation masks of the four selected CFG images."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

FIGURE_DIR = Path('/path/to/workspace/Linear_CFG/local-collapse-linear-regime/paper/figures/4.2/source/plot_example_saturation_regions.py').parents[1]
SELECTION_DIR = Path('/path/to/workspace/tmp_images')
NAMES = ['b.png', 'bandw2.png', 'bandw3.png', 'w.png']
BLACK_COLOR = np.array([255, 0, 0], dtype=np.uint8)
WHITE_COLOR = np.array([0, 0, 255], dtype=np.uint8)
BLACK_ALPHA = .25
WHITE_ALPHA = .20


def main():
    selected = json.loads((SELECTION_DIR/'manifest.json').read_text())['samples']
    fig, axes = plt.subplots(2, 4, figsize=(10, 5.8))
    fig.subplots_adjust(left=.09, right=.99, top=.86, bottom=.12, wspace=.08, hspace=.19)
    records = []
    for col, name in enumerate(NAMES):
        with Image.open(FIGURE_DIR/name) as image:
            original = np.asarray(image.convert('RGB'))
        matches = []
        for candidate in selected:
            with Image.open(SELECTION_DIR/candidate['file']) as image:
                if np.array_equal(original, np.asarray(image.convert('RGB'))):
                    matches.append(candidate)
        assert len(matches) == 1, (name, len(matches))
        record = matches[0]
        raw = np.asarray(np.load(record['source'], mmap_mode='r')[record['row_index']], dtype=np.float32)
        quantized = (raw.transpose(1, 2, 0)*127.5+128).clip(0, 255).astype(np.uint8)
        np.testing.assert_array_equal(quantized, original)
        black = np.all(raw < -.95, axis=0)
        white = np.all(raw > .95, axis=0)
        assert not (black & white).any()
        assert int(black.sum()) == record['black_pixels']
        assert int(white.sum()) == record['white_pixels']
        marked = original.copy()
        marked[black] = np.rint((1-BLACK_ALPHA)*original[black] + BLACK_ALPHA*BLACK_COLOR).astype(np.uint8)
        marked[white] = np.rint((1-WHITE_ALPHA)*original[white] + WHITE_ALPHA*WHITE_COLOR).astype(np.uint8)
        np.testing.assert_array_equal(marked[~(black|white)], original[~(black|white)])
        output_name = f'{Path(name).stem}_saturation_regions.png'
        Image.fromarray(marked).save(FIGURE_DIR/output_name)
        for row, data in enumerate([original, marked]):
            axes[row,col].imshow(data, interpolation='nearest')
            axes[row,col].set_xticks([])
            axes[row,col].set_yticks([])
            for spine in axes[row,col].spines.values():
                spine.set_visible(False)
        axes[0,col].set_title(name, fontsize=12, pad=9)
        axes[1,col].set_xlabel(f'Black {100*black.mean():.1f}%  |  White {100*white.mean():.1f}%', fontsize=10, labelpad=8)
        records.append(dict(input=name, output=output_name, source=record['source'],
                            row_index=record['row_index'], class_idx=record['class_idx'], seed=record['seed'],
                            black_pixels=int(black.sum()), white_pixels=int(white.sum()),
                            black_pct=float(100*black.mean()), white_pct=float(100*white.mean())))
    axes[0,0].set_ylabel('Original', fontsize=12, labelpad=12)
    axes[1,0].set_ylabel('Saturation regions', fontsize=12, labelpad=12)
    fig.suptitle('Black and white saturation regions', fontsize=16, y=.985)
    fig.text(.54,.025,'Masks computed from the original floating-point CFG w2 samples.', ha='center', fontsize=10, color='#444444')
    fig.savefig(FIGURE_DIR/'example_saturation_regions.png', dpi=300, facecolor='white')
    fig.savefig(FIGURE_DIR/'example_saturation_regions.pdf', facecolor='white')
    plt.close(fig)
    (FIGURE_DIR/'source/example_saturation_regions.json').write_text(json.dumps(dict(
        threshold=.95, black_color='#FF0000', white_color='#0000FF',
        black_alpha=BLACK_ALPHA, white_alpha=WHITE_ALPHA, legend=False,
        mask_source='Unquantized final.npy, all three RGB channels', samples=records), indent=2)+'\n')
    print(json.dumps(records, indent=2))


if __name__ == '__main__':
    main()

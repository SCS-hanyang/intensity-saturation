"""Count RIS pixels in all 50k PNGs per DiT method; no resizing or color edits."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import time

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path('/path/to/outputs/generated_50k_dit-xl2')
OUT = Path('/path/to/workspace/Linear_CFG/dit-xl2/saturation_reduction/collect_pixel_counts.py').parent / 'results/raw'


def count(path):
    with Image.open(path) as im:
        assert im.mode == 'RGB' and im.size == (512, 512), str(path)
        rgb = np.array(im)
    extreme = (rgb <= 6) | (rgb >= 249)
    return int((extreme[:, :, 0] & extreme[:, :, 1] & extreme[:, :, 2]).sum())


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    reference = None
    for method in ['cfg_only', 'cfg_cubic_z2']:
        run = ROOT / method
        manifest = run / 'manifest.csv'
        frame = pd.read_csv(manifest).sort_values('index').reset_index(drop=True)
        assert len(frame) == 50000 and frame.image.nunique() == 50000
        np.testing.assert_array_equal(frame['index'], np.arange(50000))
        np.testing.assert_array_equal(frame.noise_seed, frame['index'])
        np.testing.assert_array_equal(frame.class_idx, frame['index'] // 50)
        if reference is not None:
            pd.testing.assert_frame_equal(reference, frame)
        reference = frame
        cache = OUT / f'{method}_pixel_counts.npz'
        digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
        if cache.exists():
            with np.load(cache) as saved:
                assert str(saved['manifest_sha256']) == digest
            print(f'{method}: using complete cache', flush=True)
            continue
        start = time.monotonic()
        counts = []
        with ThreadPoolExecutor(max_workers=16) as executor:
            for i, value in enumerate(executor.map(count, (run / p for p in frame.image)), 1):
                counts.append(value)
                if i % 5000 == 0:
                    print(f'{method}: {i}/50000 ({time.monotonic()-start:.0f}s)', flush=True)
        np.savez_compressed(cache, index=frame['index'].to_numpy(), seeds=frame.noise_seed.to_numpy(),
                            class_idx=frame.class_idx.to_numpy(), absolute_count=np.asarray(counts, dtype=np.int32),
                            n_pixels=512*512, threshold=.95, manifest_sha256=digest,
                            config_sha256=hashlib.sha256((run/'config.json').read_bytes()).hexdigest())
        print(f'{method}: saved {cache}', flush=True)


if __name__ == '__main__':
    main()

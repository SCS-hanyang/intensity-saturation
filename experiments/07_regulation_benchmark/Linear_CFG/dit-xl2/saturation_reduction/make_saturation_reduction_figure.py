"""Select and verify matched PNG pairs, then plot the largest RIS area drops."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

HERE = Path('/path/to/workspace/Linear_CFG/dit-xl2/saturation_reduction/make_saturation_reduction_figure.py').parent
ROOT = Path('/path/to/outputs/generated_50k_dit-xl2')
OUT = HERE / 'results/saturation_reduction_examples'
METHODS = ['cfg_only', 'cfg_cubic_z2']


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(count=30, columns=5, diverse_classes=False):
    assert count > 0 and columns > 0
    OUT = HERE / ('results/saturation_reduction_examples' + (f'_{count}' if count != 30 else ''))
    if diverse_classes:
        OUT = OUT.with_name(OUT.name + '_diverse_classes')
    OUT.mkdir(parents=True, exist_ok=True)
    frames, configs, counts, sources = [], [], [], []
    for method in METHODS:
        manifest = ROOT / method / 'manifest.csv'
        frame = pd.read_csv(manifest).sort_values('index').reset_index(drop=True)
        assert not frame.duplicated(['noise_seed', 'class_idx']).any()
        frames.append(frame)
        configs.append(json.loads((ROOT / method / 'config.json').read_text()))
        cache = HERE / 'results/raw' / f'{method}_pixel_counts.npz'
        with np.load(cache) as data:
            assert str(data['manifest_sha256']) == sha(manifest)
            assert float(data['threshold']) == .95
            assert int(data['n_pixels']) == 512 * 512
            for key, col in [('index', 'index'), ('seeds', 'noise_seed'), ('class_idx', 'class_idx')]:
                np.testing.assert_array_equal(data[key], frame[col])
            counts.append(data['absolute_count'].astype(np.int64))
        sources.append(dict(method=method, manifest=str(manifest), manifest_sha256=sha(manifest),
                            cache=str(cache), cache_sha256=sha(cache)))
    for col in ['index', 'noise_seed', 'class_idx']:
        np.testing.assert_array_equal(frames[0][col], frames[1][col])
    for key in ['model', 'guidance', 'sampler', 'seeds']:
        assert configs[0][key] == configs[1][key], key
    assert configs[0]['sampler']['paired_noise'] == 'noise_seed equals global image index'
    assert configs[1]['treatment']['initial_noise_modified'] is False
    assert configs[0]['guidance']['kind'] == 'cfg' and configs[0]['guidance']['weight'] == 4.0
    assert configs[1]['treatment']['z_max'] == 2.0
    base, cubic = counts
    n_pixels = 512 * 512
    assert len(base) == len(cubic) == 50000
    drop = base - cubic
    eligible = (base > 0) & (10 * drop >= base)
    table = frames[0][['index', 'noise_seed', 'class_idx']].copy()
    table['cfg_only_pixels'] = base
    table['cfg_cubic_z2_pixels'] = cubic
    table['cfg_only_area_pct'] = 100 * base / n_pixels
    table['cfg_cubic_z2_area_pct'] = 100 * cubic / n_pixels
    table['area_reduction_pp'] = 100 * drop / n_pixels
    table['relative_reduction_pct'] = np.divide(100. * drop, base,
        out=np.full(len(base), np.nan), where=base > 0)
    table['eligible'] = eligible
    for method, frame in zip(METHODS, frames):
        table[f'{method}_path'] = [str(ROOT / method / p) for p in frame.image]
    table.to_csv(OUT / 'all_matched_pairs.csv', index=False)
    ranked = table[eligible].sort_values(['area_reduction_pp', 'index'], ascending=[False, True])
    if diverse_classes:
        ranked = ranked.drop_duplicates('class_idx', keep='first')
    selected = ranked.head(count).copy()
    if diverse_classes:
        assert selected.class_idx.nunique() == count
    selection_description = (f'{count} distinct classes; one strongest qualifying pair per class, then top {count} classes by area drop'
                             if diverse_classes else f'{count} largest area decreases (percentage points)')
    selected.insert(0, 'rank', np.arange(1, len(selected) + 1))
    assert len(selected) == count
    images = []
    hashes = []
    for row in selected.to_dict('records'):
        pair = []
        record = {'index': row['index']}
        for method in METHODS:
            path = Path(row[f'{method}_path'])
            with Image.open(path) as im:
                assert im.mode == 'RGB' and im.size == (512, 512)
                rgb = np.array(im)
            mask = ((rgb <= 6) | (rgb >= 249)).all(axis=-1)
            # Independent normalized-float definition and cached count must agree.
            normalized = 2 * rgb.astype(np.float64) / 255 - 1
            np.testing.assert_array_equal(mask, (np.abs(normalized) > .95).all(axis=-1))
            assert int(mask.sum()) == row[f'{method}_pixels'], str(path)
            pair.append(rgb)
            record[f'{method}_sha256'] = sha(path)
        images.append(pair)
        hashes.append(record)
    selected.to_csv(OUT / f'selected_{count}_pairs.csv', index=False)

    # Each cell shows one matched pair; preserve full uncropped images.
    rows = (count + columns - 1) // columns
    width, height = .7 + columns * 5.26, 2.4 + rows * 3.15
    fig = plt.figure(figsize=(width, height), facecolor='white')
    def label(x, y, text, **kwargs):
        return fig.text(x / width, y / height, text, **kwargs)
    label(.5, height - .45, 'DiT-XL/2 | Saturated-area reduction with cubic damping',
          fontsize=27, weight='bold', va='top', color='#152b3c')
    label(.5, height - .96, f'{count} matched initial-noise / class pairs   •   Left: cfg_only   |   Right: cfg_cubic_z2   •   CFG w = 4',
          fontsize=15, va='top', color='#405263')
    label(.5, height - 1.34, f'{int(eligible.sum()):,} / 50,000 pairs meet ≥10% relative reduction; shown: {selection_description}.',
          fontsize=13, va='top', color='#405263')
    stride_x, stride_y = 5.26, 3.15
    image_size, image_gap = 2.43, .10
    for i, (row, pair) in enumerate(zip(selected.to_dict('records'), images)):
        x = .5 + (i % columns) * stride_x
        top = height - 1.90 - (i // columns) * stride_y
        label(x, top, f"{row['rank']:02d}   seed {row['noise_seed']}  ·  class {row['class_idx']}",
              fontsize=12.5, weight='bold', va='top', color='#233748')
        for j, (method, rgb) in enumerate(zip(METHODS, pair)):
            xx = x + j * (image_size + image_gap)
            color = '#704688' if j == 0 else '#087e86'
            label(xx + image_size / 2, top - .27,
                  f"{method}  |  {row[f'{method}_area_pct']:.3f}%", fontsize=10.5,
                  ha='center', va='top', color=color)
            ax = fig.add_axes([xx / width, (top - .47 - image_size) / height,
                               image_size / width, image_size / height])
            ax.imshow(rgb, interpolation='none')
            ax.set_axis_off()
        label(x + (2 * image_size + image_gap) / 2, top - .47 - image_size - .07,
              f"Area drop: {row['area_reduction_pp']:.2f} pp   |   Relative reduction: {row['relative_reduction_pct']:.2f}%",
              fontsize=10.2, ha='center', va='top', color='#087e86')
    label(.5, .44, 'Saturated pixel: all RGB channels satisfy |2·RGB/255 − 1| > 0.95 (each channel ≤6 or ≥249). Area = saturated pixels / all pixels.',
          fontsize=11, va='top', color='#405263')
    label(.5, .21, 'Relative reduction = (area_cfg_only − area_cfg_cubic_z2) / area_cfg_only × 100. Measurements: saved 512 × 512 PNGs; selected examples, not a population average.',
          fontsize=10.5, va='top', color='#405263')
    fig.savefig(OUT / f'comparison_{count}_pairs.png', dpi=200 if count > 30 else 220, facecolor='white')
    fig.savefig(OUT / f'comparison_{count}_pairs_preview.png', dpi=60, facecolor='white')
    fig.savefig(OUT / f'comparison_{count}_pairs.pdf', dpi=220, facecolor='white')
    plt.close(fig)
    metadata = dict(n_matched=50000, n_eligible=int(eligible.sum()), n_selected=len(selected),
        saturated_pixel='all(abs(2*PNG_RGB/255-1)>0.95), equivalent to all((RGB<=6)|(RGB>=249))',
        eligibility='baseline_pixels > 0 and 10*(baseline_pixels-cubic_pixels) >= baseline_pixels',
        ranking='absolute area decrease descending, then sample index ascending',
        diverse_classes=diverse_classes, n_selected_classes=int(selected.class_idx.nunique()),
        selection_description=selection_description,
        pairing=['index', 'noise_seed', 'class_idx'], config_fields_verified_equal=['model', 'guidance', 'sampler', 'seeds'],
        selected_png_counts_recomputed=True, sources=sources, image_hashes=hashes,
        initial_noise_source=str(HERE.parent / 'dit_runtime.py'),
        initial_noise_source_sha256=sha(HERE.parent / 'dit_runtime.py'),
        selected_relative_reduction_pct_range=[float(selected.relative_reduction_pct.min()), float(selected.relative_reduction_pct.max())],
        selected_area_reduction_pp_range=[float(selected.area_reduction_pp.min()), float(selected.area_reduction_pp.max())])
    (OUT / 'verification.json').write_text(json.dumps(metadata, indent=2) + '\n')
    (OUT / 'README.md').write_text(
        '# Saturated-area 비교: cfg_only vs cfg_cubic_z2\n\n'
        f'- 전체 50,000쌍 중 상대 감소율 10% 이상인 샘플: {eligible.sum():,}쌍.\n'
        f'- 선택: {selection_description}. 동률은 index 오름차순.\n'
        '- saturated pixel: PNG 정규화 후 RGB 세 채널 모두 절댓값 > 0.95. 채널별 RGB ≤6 또는 ≥249. 극단색도 포함.\n'
        '- 면적: 전체 512×512 픽셀 중 saturated pixel의 비율. 상대 감소율 = (baseline−cubic)/baseline×100. baseline=0은 제외.\n'
        '- index, noise_seed, class_idx 대응 및 model/guidance/sampler/seeds 설정 동일성 검증. 생성 코드 dit_runtime.py의 seeded_noise는 CPU torch generator를 각 seed로 초기화. 두 방법이 같은 초기화 함수를 사용하며 cubic은 첫 step의 noise를 변경하지 않음.\n'
        f'- {count}쌍의 원본 PNG {2 * count}장을 다시 읽어 cache count 및 독립 float 기준과 일치 확인.\n'
        f'- Figure는 {rows}행×{columns}쌍. 각 쌍의 왼쪽 cfg_only, 오른쪽 cfg_cubic_z2. 이미지 crop/색보정 없음.\n'
        '- 선택된 극단 사례이며 전체 데이터의 평균 효과를 나타내지 않음. 저장 PNG 기준으로 양자화 이전 float 면적과 차이가 있을 수 있음.\n\n'
        f'[PNG](comparison_{count}_pairs.png) · [PDF](comparison_{count}_pairs.pdf) · [선택 목록](selected_{count}_pairs.csv) · [전체 측정값](all_matched_pairs.csv) · [검증](verification.json)\n\n'
        '픽셀 집계: workspace 루트에서 `.venv/bin/python Linear_CFG/dit-xl2/saturation_reduction/collect_pixel_counts.py`\n\n'
        f'재현: workspace 루트에서 `MPLCONFIGDIR=/tmp/user-matplotlib .venv/bin/python Linear_CFG/dit-xl2/saturation_reduction/make_saturation_reduction_figure.py --count {count} --columns {columns}{' --diverse-classes' if diverse_classes else ''}`\n')
    print(json.dumps({k: v for k, v in metadata.items() if k not in ['sources', 'image_hashes']}, indent=2))
    print(OUT / f'comparison_{count}_pairs.png')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--count', type=int, default=30)
    parser.add_argument('--columns', type=int, default=5)
    parser.add_argument('--diverse-classes', action='store_true')
    args = parser.parse_args()
    main(args.count, args.columns, args.diverse_classes)

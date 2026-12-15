#!/usr/bin/env python3
"""All-RIS >=10 pp: paired magnitude changes along class eigenvectors u1-u5."""
import json
import numpy as np
import pandas as pd
import torch
from plot_all_ris_mode_changes import R, OUT as SOURCE, plt, correlation
from analyze_cfg_weight_signed_ris_balance import valid_cache, WEIGHTS
from plot_cfg_weight_projection_ris_arrows import DATA_ROOT, load_mean, load_modes

OUT = SOURCE / 'u1_u5_scatter'


def plot_panel(ax, data, rank, prefix, metric):
    x, y = data.delta_ris_pp, data[prefix + 'delta_magnitude']
    correct = x * y > 0
    for flag, color, label in [(False, '#d55e00', 'Incorrect'), (True, '#0072b2', 'Correct')]:
        mask = correct == flag
        ax.scatter(x[mask], y[mask], s=5, alpha=.22, color=color, edgecolors='none',
                   rasterized=True, label=f'{label} (n={mask.sum():,})')
    ax.axhline(0, color='gray', lw=.8)
    ax.axvline(0, color='gray', lw=.8)
    ax.set_xlabel('RIS area change w2 - w1 (percentage points)')
    ax.set_ylabel(f'u{rank} magnitude change w2 - w1')
    name = 'Class-centered' if prefix else 'Raw'
    ax.set_title(f'{name} u{rank} magnitude\nPearson r={metric["pearson_r"]:.3f}; '
                 f'Spearman rho={metric["spearman_rho"]:.3f}; accuracy={metric["accuracy_pct"]:.1f}%')
    ax.legend(markerscale=3, loc='best')
    ax.grid(alpha=.12)


def main():
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True)
    classes = json.loads((R / 'sample_ris_mode_changes/manifest.json').read_text())['available_classes']
    blocks = []
    recomputed = []
    for c in classes:
        root = DATA_ROOT / f'class_{c}'
        cache = R / 'cfg_weight_signed_ris_balance/raw' / f'class_{c:03d}.npz'
        assert valid_cache(cache, c, WEIGHTS, .95)
        with np.load(cache) as d:
            a = d['absolute_count'][:2].astype(np.int64)
        delta = 100 * (a[1] - a[0]) / 4096
        ids = np.flatnonzero(abs(delta) >= 10)
        path = R / 'empirical_cfg_arrows/projections' / f'class_{c:03d}.npz'
        if not path.exists():
            path = R / 'empirical_ris_accuracy_50classes/projections' / f'class_{c:03d}.npz'
        with np.load(path) as d:
            seeds, p1, p2 = d['seeds'], d['w1'], d['w2']
            if p1.ndim == 2:
                np.testing.assert_array_equal(d['ranks'], np.arange(1, 6))
        np.testing.assert_array_equal(seeds, np.arange(10000))
        assert a.shape == (2, len(seeds))
        basis, _ = load_modes(root / 'covariance.pt')
        basis = basis.astype(np.float64)
        mu = load_mean(root / 'mean.pt') @ basis
        projected = []
        for weight, cached in ((1, p1), (2, p2)):
            images = np.load(root / f'cfg_samples/cfg/w{weight}/final.npy', mmap_mode='r')
            assert images.shape == (10000, 3, 64, 64)
            if cached.ndim == 2 and cached.shape == (len(seeds), 5):
                # Verify cached axes and projections against original pixels.
                checks = np.linspace(0, len(seeds) - 1, 7, dtype=int)
                direct = images[checks].reshape(len(checks), -1).astype(np.float64) @ basis
                np.testing.assert_allclose(cached[checks], direct, rtol=1e-10, atol=1e-9)
                values = cached[ids]
            else:
                values = np.empty((len(ids), 5), dtype=np.float64)
                for start in range(0, len(ids), 128):
                    chunk = ids[start:start + 128]
                    values[start:start + len(chunk)] = images[chunk].reshape(len(chunk), -1).astype(np.float64) @ basis
                np.testing.assert_allclose(values[:, 0], cached[ids], rtol=1e-10, atol=1e-9)
                if weight == 1:
                    recomputed.append(c)
            assert np.isfinite(values).all()
            projected.append(values)
        p1, p2 = projected
        for k in range(5):
            blocks.append(pd.DataFrame(dict(class_idx=c, seed=seeds[ids], rank=k + 1,
                delta_ris_pp=delta[ids], coefficient_w1=p1[:, k], coefficient_w2=p2[:, k],
                delta_magnitude=abs(p2[:, k]) - abs(p1[:, k]),
                centered_delta_magnitude=abs(p2[:, k] - mu[k]) - abs(p1[:, k] - mu[k]))))
        print(f'class {c}: {len(ids)} selected pairs', flush=True)
    df = pd.concat(blocks, ignore_index=True)
    assert not df.duplicated(['class_idx', 'seed', 'rank']).any()
    assert np.isfinite(df.to_numpy()).all()
    reference = pd.read_csv(SOURCE / 'scatter_selected_samples.csv.gz').set_index(['class_idx', 'seed']).sort_index()
    for rank, data in df.groupby('rank'):
        indexed = data.set_index(['class_idx', 'seed']).sort_index()
        pd.testing.assert_index_equal(indexed.index, reference.index)
        np.testing.assert_array_equal(indexed.delta_ris_pp, reference.delta_ris_pp)
        if rank == 1:
            for col in ('delta_magnitude', 'centered_delta_magnitude'):
                np.testing.assert_allclose(indexed[col], reference[col], rtol=1e-10, atol=1e-9)
    summary, per_class = [], []
    overview, overview_axes = plt.subplots(4, 2, figsize=(13, 22))
    for rank, data in df.groupby('rank'):
        fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
        for j, prefix in enumerate(('', 'centered_')):
            for group, subset in [('all', data), ('increase', data[data.delta_ris_pp > 0]), ('decrease', data[data.delta_ris_pp < 0])]:
                x, y = subset.delta_ris_pp.to_numpy(), subset[prefix + 'delta_magnitude'].to_numpy()
                r, rho = correlation(x, y)
                correct = int((x * y > 0).sum())
                metric = dict(rank=rank, mode='class_centered' if prefix else 'raw', group=group,
                    n=len(subset), correct=correct, incorrect=len(subset) - correct, ties=int((y == 0).sum()),
                    accuracy_pct=100 * correct / len(subset), pearson_r=r, spearman_rho=rho)
                summary.append(metric)
                if group == 'all':
                    plot_panel(axes[j], data, rank, prefix, metric)
                    if rank >= 2:
                        plot_panel(overview_axes[rank - 2, j], data, rank, prefix, metric)
            for c, subset in data.groupby('class_idx'):
                x, y = subset.delta_ris_pp.to_numpy(), subset[prefix + 'delta_magnitude'].to_numpy()
                r, rho = correlation(x, y)
                per_class.append(dict(class_idx=c, rank=rank, mode='class_centered' if prefix else 'raw',
                    n=len(subset), accuracy_pct=100 * (x * y > 0).mean(), pearson_r=r, spearman_rho=rho))
        fig.suptitle(f'50 classes; all RIS (no color filter); |RIS change| >= 10 pp\n'
                     f'{len(data):,} paired samples; no downsampling or axis trimming')
        fig.tight_layout()
        for ext in ('png', 'pdf'):
            fig.savefig(OUT / f'scatter_ris_vs_u{rank}.{ext}', dpi=200)
        plt.close(fig)
    overview.suptitle(f'All RIS; |RIS change| >= 10 pp; 50 classes; {len(reference):,} identical pairs per mode')
    overview.tight_layout(rect=(0, 0, 1, .98))
    for ext in ('png', 'pdf'):
        overview.savefig(OUT / f'scatter_ris_vs_u2_u5.{ext}', dpi=160)
    plt.close(overview)
    metrics = pd.DataFrame(summary)
    metrics.to_csv(OUT / 'summary.csv', index=False)
    pd.DataFrame(per_class).to_csv(OUT / 'per_class.csv', index=False)
    for prefix in ('', 'centered_'):
        df[prefix + 'correct'] = df.delta_ris_pp * df[prefix + 'delta_magnitude'] > 0
    df.to_csv(OUT / 'selected_samples.csv.gz', index=False, compression='gzip')
    (OUT / 'manifest.json').write_text(json.dumps(dict(classes=classes, weights=[1, 2], ranks=[1, 2, 3, 4, 5],
        min_absolute_delta_ris_pp=10, color_filter=None, n_pairs_per_rank=len(reference),
        newly_projected_classes=recomputed, cached_projection_validation_samples_per_weight=7), indent=2) + '\n')
    lines = ['# 전체 RIS: u1–u5 magnitude 변화', '',
        f'50개 클래스, 동일 class·seed의 w1→w2. 단색 필터 없이 |ΔRIS|≥10 pp인 동일한 {len(reference):,}쌍을 각 축에서 비교한다.', '',
        '- RIS: 모든 RGB 채널 절댓값 >0.95인 픽셀의 이미지 내 면적 비율. ΔRIS는 w2−w1의 percentage points.',
        '- 각 클래스의 저장된 covariance에서 고유값 내림차순 u1–u5를 사용한다. 두 weight에 같은 축을 적용한다.',
        '- raw: Δmagnitude=|uᵀx_w2|−|uᵀx_w1|. class-centered: |uᵀ(x_w2−μ_c)|−|uᵀ(x_w1−μ_c)|.',
        '- accuracy: ΔRIS·Δmagnitude>0인 샘플 비율. 동률은 오답에 포함. 파랑은 일치, 주황은 불일치.',
        '- Pearson 및 Spearman은 선택된 표본을 클래스 구분 없이 합쳐 계산한다. 모든 점을 표시하며 축 자르기나 다운샘플링은 없다.', '',
        '|축|성분|N|Accuracy|Pearson r|Spearman ρ|', '|---|---|---:|---:|---:|---:|']
    for row in metrics.query("group == 'all'").itertuples():
        lines.append(f'|u{row.rank}|{row.mode}|{row.n:,}|{row.accuracy_pct:.2f}%|{row.pearson_r:.4f}|{row.spearman_rho:.4f}|')
    lines += ['', '![u2–u5 scatter](scatter_ris_vs_u2_u5.png)', '',
        '검증: 각 축의 선택 class·seed 및 ΔRIS가 기존 u1 결과와 동일하고 u1의 raw/centered 변화량을 재현했다. 기존 5축 투영 캐시는 클래스·weight당 원본 이미지 7개와 대조했다. 534/535/555는 선택된 이미지에서 5축을 직접 투영하고 u1 캐시와 대조했다.', '',
        '[요약 및 증가/감소별 지표](summary.csv), [클래스별 지표](per_class.csv), [샘플별 데이터](selected_samples.csv.gz)', '',
        '재현: `OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 .venv/bin/python Linear_CFG/edm/ris_and_initial_noise_correlation/plot_all_ris_multiple_modes.py`', '']
    (OUT / 'REPORT_KO.md').write_text('\n'.join(lines))
    print(metrics.query("group == 'all'").to_string(index=False), flush=True)


if __name__ == '__main__':
    main()

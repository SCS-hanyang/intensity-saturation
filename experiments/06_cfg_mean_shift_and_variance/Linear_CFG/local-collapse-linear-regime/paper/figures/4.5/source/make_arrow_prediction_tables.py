#!/usr/bin/env python3
"""Build the Section 4.5 tables: arrow-predicted direction versus measured w1->w2 RIS change.

Inputs (``data/``, produced by ``evaluate_w1_w2_arrow_prediction_accuracy.py`` on the same arrays
as the 50-class one-color u1 figure):
  mean_shift_per_class.csv  per class x sample set, half-plane statistics and verdicts
  variance_per_class.csv    per class x sample set x cutoff, tail statistics and verdicts

Reported criteria
  Mean shift : per-sample statistic on the mean-shift half-plane > the same statistic on the
               opposite half-plane (columns ``*_relative_ok``).
  Variance   : |z| > 2 tails.  ``both tails`` = both tails move with sign(lambda_c1 - lambda_uc1);
               ``adjusted`` (main) additionally accepts exactly one wrong tail when that tail is
               the mean-shift tail and increased, or the opposite tail and decreased.
  Joint      : mean shift and adjusted variance both correct.

Outputs are written to the parent ``4.5`` directory: CSV, LaTeX, Markdown, and PNG/PDF table figures.
"""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

HERE = Path('/path/to/workspace/Linear_CFG/local-collapse-linear-regime/paper/figures/4.5/source/make_arrow_prediction_tables.py').parent
DATA = HERE / 'data'
OUT = HERE.parent
STEM = 'arrow_prediction_accuracy_w1_w2_50classes'
CUTOFF = 2.0
COS_MIN = 0.99
METRICS = ['total', 'ge3_total', 'ge5_total', 'ge10_total', 'ge3_count', 'ge5_count', 'ge10_count']
METRIC_LABEL = {
    'total': 'Total change',
    'ge3_total': 'Change, |δ| ≥ 3 pp', 'ge5_total': 'Change, |δ| ≥ 5 pp', 'ge10_total': 'Change, |δ| ≥ 10 pp',
    'ge3_count': 'Count, |δ| ≥ 3 pp', 'ge5_count': 'Count, |δ| ≥ 5 pp', 'ge10_count': 'Count, |δ| ≥ 10 pp',
}
SET_LABEL = {'all': 'All samples', 'ris10': 'RIS > 10%'}
GROUPS = [('all_classes', 'All classes'), ('cos_ge_0p99', 'cos ≥ 0.99')]
COLUMNS = [('mean_shift', 'Mean shift'), ('variance_both', 'Var. (both)'),
           ('variance_adjusted', 'Var. (adj.)'), ('joint', 'Joint')]


def load():
    ms = pd.read_csv(DATA / 'mean_shift_per_class.csv')
    var = pd.read_csv(DATA / 'variance_per_class.csv')
    var = var[var.cutoff == CUTOFF]
    assert len(ms) == 100 and len(var) == 100
    merged = ms.merge(var, on=['class_idx', 'sample_set'], suffixes=('', '_var'))
    assert len(merged) == 100 and (merged.cosine_similarity == merged.cosine_similarity_var).all()
    return merged


def summarise(merged):
    rows, per_class = [], []
    for set_name in ('all', 'ris10'):
        g = merged[merged.sample_set == set_name]
        for m in METRICS:
            ok = pd.DataFrame({
                'class_idx': g.class_idx.to_numpy(), 'cosine_similarity': g.cosine_similarity.to_numpy(),
                'mean_shift': g[f'{m}_relative_ok'].to_numpy(),
                'variance_both': g[f'{m}_strict'].to_numpy(),
                'variance_adjusted': g[f'{m}_adjusted'].to_numpy(),
            })
            ok['joint'] = ok.mean_shift & ok.variance_adjusted
            ok.insert(0, 'metric', m)
            ok.insert(0, 'sample_set', set_name)
            per_class.append(ok)
            row = dict(sample_set=set_name, metric=m)
            for key, _ in GROUPS:
                sub = ok if key == 'all_classes' else ok[ok.cosine_similarity >= COS_MIN]
                row[f'{key}_n'] = len(sub)
                for col, _ in COLUMNS:
                    row[f'{key}_{col}'] = int(sub[col].sum())
                row[f'{key}_joint_failed_classes'] = ' '.join(str(c) for c in sub.loc[~sub.joint, 'class_idx'])
            rows.append(row)
    return pd.DataFrame(rows), pd.concat(per_class, ignore_index=True)


def cell(n, total):
    return f'{n}/{total} ({100 * n / total:.0f}%)'


def write_markdown(summary, path):
    lines = ['# Arrow-predicted direction vs. measured w1→w2 one-color RIS change (50 classes)', '',
             f'Variance criteria use the |z| > {CUTOFF:g} tails; "adjusted" is the main variance criterion.', '']
    for key, label in GROUPS:
        n = int(summary[f'{key}_n'].iloc[0])
        lines += [f'## {label} ({n} classes)', '',
                  '| Sample set | Statistic | ' + ' | '.join(c for _, c in COLUMNS) + ' |',
                  '|---|---|' + '---:|' * len(COLUMNS)]
        for r in summary.itertuples():
            vals = [cell(getattr(r, f'{key}_{col}'), n) for col, _ in COLUMNS]
            lines.append(f'| {SET_LABEL[r.sample_set]} | {METRIC_LABEL[r.metric]} | ' + ' | '.join(vals) + ' |')
        lines.append('')
    path.write_text('\n'.join(lines))


def write_latex(summary, path):
    ncol = len(COLUMNS)
    lines = [r'\begin{tabular}{ll' + 'r' * ncol * 2 + '}', r'\toprule']
    header = ' & '.join(rf'\multicolumn{{{ncol}}}{{c}}{{{label} ({int(summary[f"{key}_n"].iloc[0])})}}' for key, label in GROUPS)
    lines.append('Sample set & Statistic & ' + header + r' \\')
    lines.append(' '.join(rf'\cmidrule(lr){{{3 + i * ncol}-{2 + (i + 1) * ncol}}}' for i in range(len(GROUPS))))
    lines.append(' & & ' + ' & '.join(c for _ in GROUPS for _, c in COLUMNS) + r' \\', )
    lines.append(r'\midrule')
    for set_name in ('all', 'ris10'):
        sub = summary[summary.sample_set == set_name]
        for i, r in enumerate(sub.itertuples()):
            first = rf'\multirow{{{len(sub)}}}{{*}}{{{SET_LABEL[set_name]}}}' if i == 0 else ''
            vals = [str(getattr(r, f'{key}_{col}')) for key, _ in GROUPS for col, _ in COLUMNS]
            lines.append(f'{first} & {METRIC_LABEL[r.metric]} & ' + ' & '.join(vals) + r' \\')
        if set_name == 'all':
            lines.append(r'\midrule')
    lines += [r'\bottomrule', r'\end{tabular}']
    path.write_text('\n'.join(lines).replace('δ', r'$\delta$').replace('≥', r'$\geq$').replace('∧', r'$\wedge$').replace('cos ≥ 0.99', r'$\cos\geq0.99$').replace('10%', r'10\%') + '\n')


def table_figure(summary, path_stem, fontsize=9.5):
    ncol = len(COLUMNS)
    col_labels = ['Sample set', 'Statistic'] + [c for _ in GROUPS for _, c in COLUMNS]
    cells = []
    for set_name in ('all', 'ris10'):
        sub = summary[summary.sample_set == set_name]
        for i, r in enumerate(sub.itertuples()):
            row = [SET_LABEL[set_name] if i == 0 else '', METRIC_LABEL[r.metric]]
            for key, _ in GROUPS:
                n = int(getattr(r, f'{key}_n'))
                row += [f'{getattr(r, f"{key}_{col}")}/{n}' for col, _ in COLUMNS]
            cells.append(row)
    n_rows = len(cells)
    fig_w, row_h = 11.6, 0.30
    fig, ax = plt.subplots(figsize=(fig_w, row_h * (n_rows + 3.2)))
    ax.axis('off')
    widths = [0.10, 0.17] + [0.092] * (ncol * 2)
    table = ax.table(cellText=cells, colLabels=col_labels, colWidths=widths, loc='center', cellLoc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(fontsize)
    table.scale(1, 1.45)
    main_cols = {2 + i * ncol + 2 for i in range(len(GROUPS))}  # "adjusted" columns
    for (r, c), cl in table.get_celld().items():
        cl.set_edgecolor('0.75')
        cl.set_linewidth(0.6)
        if r == 0:
            cl.set_text_props(weight='bold')
            cl.set_facecolor('0.92')
        elif c in main_cols:
            cl.set_facecolor('#EAF2FB')
            cl.set_text_props(weight='bold')
        if r > 0 and c == 1:
            cl.set_text_props(ha='left')
            cl._loc = 'left'
        if r == 7:  # separator between sample sets
            cl.set_linewidth(0.6)
    # Group headers above the column labels.
    top = table[0, 0].get_bbox().y1 if hasattr(table[0, 0], 'get_bbox') else None
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    inv = ax.transAxes.inverted()
    for i, (key, label) in enumerate(GROUPS):
        n = int(summary[f'{key}_n'].iloc[0])
        left = table[0, 2 + i * ncol].get_window_extent(renderer)
        right = table[0, 2 + (i + 1) * ncol - 1].get_window_extent(renderer)
        x0, x1 = inv.transform((left.x0, left.y1))[0], inv.transform((right.x1, right.y1))[0]
        y = inv.transform((left.x0, left.y1))[1]
        ax.text((x0 + x1) / 2, y + 0.012, f'{label} ({n} classes)', ha='center', va='bottom',
                fontsize=fontsize + 1, weight='bold', transform=ax.transAxes)
        ax.plot([x0 + 0.004, x1 - 0.004], [y + 0.008, y + 0.008], color='0.3', lw=0.8, transform=ax.transAxes, clip_on=False)
    ax.text(0.0, -0.02,
            f'Numbers are classes whose measured w1→w2 change agrees with the arrow prediction.  '
            f'Mean shift: statistic larger on the mean-shift half-plane than on the opposite half-plane.  '
            f'Variance: |z| > {CUTOFF:g} tails; "adjusted" (main) also accepts one wrong tail when it is the mean-shift tail and increased, '
            f'or the opposite tail and decreased.  Joint: mean shift and adjusted variance both correct.',
            ha='left', va='top', fontsize=fontsize - 2, transform=ax.transAxes, wrap=True)
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(f'{path_stem}.{ext}', dpi=300, bbox_inches='tight')
    plt.close(fig)


def per_class_figure(per_class, path_stem, fontsize=7.6):
    """Per-class verdicts for the total-change statistic, both sample sets."""
    sub = per_class[per_class.metric == 'total']
    a = sub[sub.sample_set == 'all'].set_index('class_idx')
    r = sub[sub.sample_set == 'ris10'].set_index('class_idx')
    mark = lambda b: '✓' if b else '✗'
    cells = []
    for c in a.index:
        cells.append([str(c), f'{a.loc[c, "cosine_similarity"]:+.3f}']
                     + [mark(a.loc[c, k]) for k, _ in COLUMNS] + [mark(r.loc[c, k]) for k, _ in COLUMNS])
    half = (len(cells) + 1) // 2
    left, right = cells[:half], cells[half:]
    right += [[''] * len(left[0])] * (len(left) - len(right))
    cells = [l + [''] + rr for l, rr in zip(left, right)]
    labels = ['Class', 'cos'] + [c for _ in ('all', 'ris10') for _, c in COLUMNS]
    col_labels = labels + [''] + labels
    fig, ax = plt.subplots(figsize=(13.4, 0.215 * (len(cells) + 4)))
    ax.axis('off')
    w = [0.035, 0.042] + [0.054] * 8
    widths = w + [0.012] + w
    table = ax.table(cellText=cells, colLabels=col_labels, colWidths=widths, loc='center', cellLoc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(fontsize)
    table.scale(1, 1.15)
    for (row, col), cl in table.get_celld().items():
        cl.set_edgecolor('0.8')
        cl.set_linewidth(0.4)
        if col == 10:
            cl.set_visible(False)
        if row == 0:
            cl.set_text_props(weight='bold')
            cl.set_facecolor('0.92')
        elif cl.get_text().get_text() == '✗':
            cl.set_facecolor('#FBE3E0')
        elif cl.get_text().get_text() == '✓':
            cl.set_facecolor('#E4F2E7')
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    inv = ax.transAxes.inverted()
    for base in (0, 11):
        for j, s in enumerate(('all', 'ris10')):
            l = table[0, base + 2 + j * 4].get_window_extent(renderer)
            rr = table[0, base + 5 + j * 4].get_window_extent(renderer)
            x0, y = inv.transform((l.x0, l.y1))
            x1 = inv.transform((rr.x1, rr.y1))[0]
            ax.text((x0 + x1) / 2, y + 0.006, SET_LABEL[s], ha='center', va='bottom', fontsize=fontsize + 1,
                    weight='bold', transform=ax.transAxes)
            ax.plot([x0 + 0.002, x1 - 0.002], [y + 0.004, y + 0.004], color='0.3', lw=0.7, transform=ax.transAxes, clip_on=False)
    ax.text(0.0, -0.03, f'Per-class verdicts for the total-change statistic (Σδ).  cos = cos(u_c,1, u_uc,1) with stored eigenvector signs.  '
            f'Variance uses the |z| > {CUTOFF:g} tails.', ha='left', va='top', fontsize=fontsize - 0.6, transform=ax.transAxes)
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(f'{path_stem}.{ext}', dpi=300, bbox_inches='tight')
    plt.close(fig)


def main():
    merged = load()
    summary, per_class = summarise(merged)
    summary.to_csv(OUT / f'{STEM}.csv', index=False)
    per_class.to_csv(OUT / f'{STEM}_per_class_verdicts.csv', index=False)
    write_markdown(summary, OUT / f'{STEM}.md')
    write_latex(summary, OUT / f'{STEM}.tex')
    table_figure(summary, OUT / STEM)
    per_class_figure(per_class, OUT / f'{STEM}_per_class_total_change')
    # Sanity checks against the numbers reported in the analysis session.
    s = summary.set_index(['sample_set', 'metric'])
    assert s.loc[('all', 'total'), 'all_classes_mean_shift'] == 39
    assert s.loc[('all', 'total'), 'all_classes_variance_adjusted'] == 44
    assert s.loc[('all', 'total'), 'all_classes_joint'] == 37
    assert s.loc[('all', 'total'), 'cos_ge_0p99_joint'] == 12 and s.loc[('ris10', 'total'), 'cos_ge_0p99_joint'] == 11
    print(summary[['sample_set', 'metric', 'all_classes_mean_shift', 'all_classes_variance_both', 'all_classes_variance_adjusted',
                   'all_classes_joint', 'cos_ge_0p99_mean_shift', 'cos_ge_0p99_variance_both', 'cos_ge_0p99_variance_adjusted', 'cos_ge_0p99_joint']].to_string(index=False))
    print(sorted(p.name for p in OUT.iterdir() if p.is_file()))


if __name__ == '__main__':
    main()

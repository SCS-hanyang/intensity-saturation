"""Create the Section 4.1 appendix summary from existing measured data."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ROOT = Path('/path/to/workspace/Linear_CFG/local-collapse-linear-regime/paper/figures/app6/tmp/source/plot_cfg_mechanism_summary_relative_change.py').parent
OUT = ROOT.parent
W = np.array([1., 2., 2.5, 3., 3.5])
GROUPS = ['one_sided', 'two_sided']
NAMES = ['One-sided', 'Two-sided']
COLORS = ['#4C78A8', '#F28E2B', '#59A14F', '#B07AA1', '#E15759', '#B9B2AE']
LABELS = [rf'$u_{i}$' for i in range(1, 6)] + ['Residual']
summary = pd.read_csv(ROOT / 'tables/contributions_by_cfg_weight_ratio5pct.csv')
per = pd.read_csv(ROOT / 'tables/per_class_contribution_sums_ratio5pct.csv')
stats = pd.read_csv(ROOT / 'top20_cfg_statistics/summary_by_mode.csv')
classes = sorted(per.class_idx.unique())
rng = np.random.default_rng(20260922)
draws = rng.integers(0, len(classes), (2000, len(classes)))
shares, boots = {}, {}
rows = []
for group in GROUPS:
    values, samples = [], []
    for w in W:
        sub = per[(per.group == group) & (per.weight == w)]
        s = sub.pivot(index='class_idx', columns='mode', values='signed_magnitude').loc[classes].to_numpy()
        d = sub[sub['mode'] == 1].set_index('class_idx').loc[classes, 'actual_ris_magnitude'].to_numpy()
        p = 100 * s.sum(0) / d.sum()
        p = np.r_[p, 100-p.sum()]
        b = 100 * s[draws].sum(1) / d[draws].sum(1)[:, None]
        b = np.column_stack([b, 100-b.sum(1)])
        ref = summary[(summary.group == group) & (summary.weight == w)].magnitude_pooled_percent.to_numpy()
        np.testing.assert_allclose(p, ref, atol=1e-9)
        values.append(p)
        samples.append(b)
    shares[group], boots[group] = np.array(values), np.array(samples)
    for j, w in enumerate(W):
        delta = shares[group][j] - shares[group][0]
        ci = np.percentile(boots[group][j] - boots[group][0], [2.5, 97.5], axis=0)
        for k in range(6):
            rows.append(dict(group=group, weight=w, component=k+1 if k<5 else 'residual', delta_pp=delta[k], ci_low=ci[0,k], ci_high=ci[1,k]))
pd.DataFrame(rows).to_csv(ROOT / 'tables/cfg_mechanism_contribution_changes.csv', index=False)
area = np.zeros((len(W), len(classes), 2))
area_rows = []
for j, w in enumerate(W):
    for c, cid in enumerate(classes):
        with np.load(ROOT / f'data/cache/class_{cid:03d}_w{w:g}.npz') as data:
            counts = data['counts']
        assert counts.shape == (10000, 3)
        a = counts[:, 0] / 4096.
        major, minor = counts[:, 1:].max(1), counts[:, 1:].min(1)
        masks = [(major > 0) & (minor < .05*major), (major > 0) & (minor >= .05*major)]
        for k, mask in enumerate(masks):
            keep = mask & (a > .1)
            area[j,c,k] = 100 * np.mean(a * keep)
    for k, group in enumerate(GROUPS):
        ci = np.percentile(area[j,draws,k].mean(1), [2.5,97.5])
        area_rows.append(dict(weight=w, group=group, mean_area_percent=area[j,:,k].mean(), ci_low=ci[0], ci_high=ci[1]))
area_table = pd.DataFrame(area_rows)
area_table.to_csv(ROOT / 'tables/cfg_mechanism_saturated_area.csv', index=False)

plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':10, 'axes.titlesize':11, 'axes.labelsize':10,
                     'pdf.fonttype':42, 'ps.fonttype':42, 'axes.spines.top':False, 'axes.spines.right':False})
fig = plt.figure(figsize=(14.8, 9.2), facecolor='white')
gs = fig.add_gridspec(2,2, left=.065, right=.985, bottom=.18, top=.86, hspace=.58, wspace=.25)
def clean(ax):
    ax.set_axisbelow(True)
    ax.grid(axis='y', color='#E7E7E7', lw=.7)
def panel_title(spec, text):
    box = spec.get_position(fig)
    fig.text(box.x0, box.y1+.078, text, fontsize=12, weight='bold', va='bottom')

ax = fig.add_subplot(gs[0,0]); clean(ax)
ax.axvspan(.5,5.5,color='#F0F3F6',zorder=0)
for w, color in zip(W[1:], ['#58B5B0','#23958F','#08716C','#004844']):
    sub = stats[(stats.weight == w) & (stats['mode'] <= 10)].sort_values('mode')
    ax.plot(sub['mode'], sub.mean_magnitude_pct, '.-', lw=1.65, color=color, label=f'$w={w:g}$', ms=6)
ax.axhline(0,color='.4',lw=.8)
ax.set(xlim=(.5,10.5), ylim=(-1.5,47), xticks=np.arange(1,11), xlabel='Eigenmode rank', ylabel='Mean coefficient magnitude change (%)')
ax.legend(frameon=False,ncol=2,loc='upper right',fontsize=9)
ax.text(3,44,r'$u_1$–$u_5$',ha='center',fontsize=9,color='#526170')
panel_title(gs[0,0], '(a) Leading-mode magnitudes increase with CFG')

subgs = gs[0,1].subgridspec(1,2,wspace=.13)
for k, group in enumerate(GROUPS):
    ax = fig.add_subplot(subgs[0,k]); clean(ax)
    bottom = np.zeros(len(W))
    for i in range(6):
        v = shares[group][:,i]
        ax.bar(np.arange(len(W)),v,bottom=bottom,color=COLORS[i],width=.72,edgecolor='white',linewidth=.5)
        if i in [0,5]:
            for j in range(len(W)):
                ax.text(j,bottom[j]+v[j]/2,f'{v[j]:.1f}',ha='center',va='center',fontsize=8,color='white' if i==0 else '#343434')
        bottom += v
    np.testing.assert_allclose(bottom,100)
    ax.set(ylim=(0,100),xticks=np.arange(len(W)),xticklabels=[f'{w:g}' for w in W],xlabel='CFG weight',title=NAMES[k])
    if k == 0: ax.set_ylabel('Regional contribution (%)')
    else: ax.set_yticklabels([])
    if k == 0:
        fig.legend(handles=[Patch(facecolor=c,label=l) for c,l in zip(COLORS,LABELS)],loc='lower left',bbox_to_anchor=(.57,.893),ncol=6,frameon=False,columnspacing=1.05,handlelength=1.1,fontsize=9)
panel_title(gs[0,1], '(b) Regional contribution profiles across CFG weights')

relative_changes = {g: 100 * (shares[g] - shares[g][0]) / shares[g][0] for g in GROUPS}
for g in GROUPS:
    assert np.all(shares[g][0, :5] > 0)
    np.testing.assert_allclose(relative_changes[g][0], 0)
delta_limit = 5 * np.ceil(max(np.abs(relative_changes[g][:, :5]).max() for g in GROUPS) / 5)
relative_rows = [dict(group=g, weight=w, component=i+1, relative_change_percent=relative_changes[g][j,i])
                 for g in GROUPS for j,w in enumerate(W) for i in range(5)]
pd.DataFrame(relative_rows).to_csv(ROOT / 'tables/cfg_mechanism_relative_contribution_changes.csv', index=False)
subgs = gs[1,0].subgridspec(1,2,wspace=.13)
for k, group in enumerate(GROUPS):
    ax = fig.add_subplot(subgs[0,k]); clean(ax)
    delta = relative_changes[group]
    for i in range(5):
        ax.plot(W, delta[:,i], '.-', color=COLORS[i], lw=1.5,ms=5)
    ax.axhline(0,color='.35',lw=.8)
    ax.set(ylim=(-delta_limit,delta_limit),xticks=W,xlabel='CFG weight',title=NAMES[k])
    if k == 0: ax.set_ylabel('Relative contribution change (%)')
    else: ax.set_yticklabels([])
panel_title(gs[1,0], '(c) Relative changes in regional contributions')

ax = fig.add_subplot(gs[1,1]); clean(ax)
for group, color, marker in zip(GROUPS,['#4C78A8','#E28E4B'],['o','s']):
    sub = area_table[area_table.group == group]
    ax.plot(W,sub.mean_area_percent,marker+'-',color=color,lw=2,label=NAMES[GROUPS.index(group)],ms=5)
    for j in [0,4]:
        y = sub.mean_area_percent.iloc[j]
        ax.annotate(f'{y:.2f}%',(W[j],y),xytext=(0,9),textcoords='offset points',ha='center',fontsize=9,color=color)
ax.set(xticks=W,xlim=(.85,3.65),ylim=(0,area_table.ci_high.max()*1.15),xlabel='CFG weight',ylabel='Mean saturated area over all samples (%)')
ax.legend(loc='upper left',frameon=False)
panel_title(gs[1,1], '(d) Two-sided saturation occupies more area')
fig.text(.065,.035,'50 classes × 10,000 samples per weight. (b–d): saturated area > 10%; one-/two-sided split at a 5% dark/bright area ratio.\n(b,c): pooled signed magnitude contributions on weight-specific saturated regions and cohorts.\n(c): 100 × [C(w) − C(1)] / C(1). (d): saturated area × cohort indicator, averaged over all samples.',fontsize=9,color='#505050',linespacing=1.5)
for ext in ['png','pdf']:
    fig.savefig(OUT / f'cfg_mechanism_summary_relative_change.{ext}',dpi=240,facecolor='white')
plt.close(fig)
print(area_table.to_string(index=False))

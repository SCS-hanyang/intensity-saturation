#!/usr/bin/env python3
"""Figures for within-Both mode changes and w1 initial-noise extreme patterns."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm

import analyze_eigenmode_weight_composition as audit

OUT = audit.ROOT/'both_mode_transitions_and_noise_tails'
PATTERNS = ('multiple_extreme', 'single_extreme_others_lt1',
            'single_extreme_with_intermediate', 'no_extreme_with_intermediate', 'all_lt1')
LABELS = ('2+ extreme modes', '1 extreme; all others <1',
          '1 extreme; some others >=1', '0 extreme; some modes >=1', 'All modes <1')
COLORS = ('#7b3294', '#d55e00', '#e6ab02', '#0072b2', '#009e73')
SCOPES = (5, 10, 25)
TAILS = (1.5, 2.)


def save(fig, out, name):
    fig.savefig(out/f'{name}.png', dpi=180, bbox_inches='tight')
    fig.savefig(out/f'{name}.pdf', bbox_inches='tight')
    plt.close(fig)


def style(ax):
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(alpha=.14)
    ax.set_axisbelow(True)


def longitudinal(d, boot, out):
    means, identities, overlaps, change_dist, cohorts = [], [], [], [], []
    fig1, axes1 = plt.subplots(2, 3, figsize=(15, 8), sharex=True, sharey='row')
    fig2, axes2 = plt.subplots(2, 3, figsize=(21, 14), gridspec_kw={'height_ratios': [3, 1]})
    fig3, axes3 = plt.subplots(2, 3, figsize=(15, 8), sharex='row', sharey=True)
    ci_grid, seeds_grid = np.indices((50, 10000))
    for ti, t in enumerate(audit.THRESHOLDS):
        keep = ((d['categories'] == 0) & (d['counts'] > t*4096)).all(axis=1)
        ci, seeds = ci_grid[keep], seeds_grid[keep]
        ids = np.stack([d['index'][:, wi][keep] for wi in range(5)], axis=1)
        assert (ids >= 0).all()
        for si, name in enumerate(audit.SETS):
            select = d['retained'][ci] if si else np.ones(len(ci), bool)
            cohorts.append(dict(class_set=name, threshold=t, n=int(select.sum()), n_classes=len(np.unique(ci[select]))))
        denom = boot.sums(ci, seeds, np.ones(len(ci)), 1)[:, 0]
        for metric in ('top2', 'neff', 'residual'):
            mi = audit.METRICS.index(metric)
            vals = d['metrics'][ids, mi]
            for wi, w in enumerate(audit.WEIGHTS):
                draws = audit.divide(boot.sums(ci, seeds, vals[:, wi], 1)[:, 0], denom)
                for si, name in enumerate(audit.SETS):
                    select = d['retained'][ci] if si else np.ones(len(ci), bool)
                    means.append(dict(class_set=name, threshold=t, weight=w, metric=metric,
                                      **audit.distribution(vals[select, wi]), **audit.interval(draws[si])))
                    if wi:
                        change_dist.append(dict(class_set=name, threshold=t, weight=w, metric=metric,
                                                **audit.distribution(vals[select, wi]-vals[select, 0])))
            if metric in ('top2', 'neff'):
                ri = ('top2', 'neff').index(metric)
                ax = axes1[ri, ti]
                stats = pd.DataFrame(means)
                q = stats[(stats.class_set == 'all_50') & (stats.threshold == t) & (stats.metric == metric)]
                ax.fill_between(q.weight, q.p25, q.p75, color='#0072b2', alpha=.15)
                ax.plot(q.weight, q['median'], ':', color='#0072b2', lw=1.5, label='Sample median')
                ax.errorbar(q.weight, q['mean'], yerr=[q['mean']-q.ci_low, q.ci_high-q['mean']],
                            fmt='o-', color='#d55e00', lw=2, capsize=3, label='Mean + 95% CI')
                ax.set_title(f'RIS >{t:.0%} at all 5 weights | N={len(ci):,}')
                ax.set_ylabel('Top-2 signed share (%)' if ri == 0 else 'Unsigned effective modes (1-25)')
                ax.set_xticks(audit.WEIGHTS)
                if ri: ax.set_xlabel('CFG weight')
                style(ax)
                ax = axes3[ri, ti]
                for wi, w in enumerate(audit.WEIGHTS[1:], 1):
                    v = np.sort(vals[:, wi]-vals[:, 0])
                    ax.plot(v, 100*np.arange(1, len(v)+1)/len(v), lw=1.4, label=f'w={w:g} minus w=1')
                ax.axvline(0, color='black', lw=.8)
                ax.set_title(f'RIS >{t:.0%} at all 5 weights | N={len(ci):,}')
                ax.set_xlabel('Change in Top-2 signed share (pp)' if ri == 0 else 'Change in unsigned effective modes')
                ax.set_ylabel('Samples at or below x (%)')
                ax.set_ylim(0, 100)
                style(ax)
        for si, name in enumerate(audit.SETS):
            selected = d['retained'][ci] if si else np.ones(len(ci), bool)
            for wi, w in enumerate(audit.WEIGHTS[1:], 1):
                a, b = ids[selected, 0], ids[selected, wi]
                valid = ~(d['tie1'][a] | d['tie1'][b])
                mat = np.bincount((25*d['order'][a[valid], 0].astype(int)+d['order'][b[valid], 0]), minlength=625).reshape(25,25)
                for x in range(25):
                    for y in range(25):
                        identities.append(dict(class_set=name, threshold=t, weight_from=1., weight_to=w,
                                               source_mode=x+1, target_mode=y+1, n=int(mat[x,y]),
                                               source_n=int(mat[x].sum()), row_percent=100*mat[x,y]/mat[x].sum() if mat[x].sum() else np.nan))
                valid2 = ~(d['tie2'][a] | d['tie2'][b])
                aa, bb = d['order'][a[valid2]], d['order'][b[valid2]]
                common = (aa[:, :, None] == bb[:, None, :]).any(axis=2).sum(axis=1)
                for n_common in (2, 1, 0):
                    overlaps.append(dict(class_set=name, threshold=t, weight=w, n=int(valid2.sum()),
                                         n_shared=n_common, percent=100*np.mean(common == n_common),
                                         top1_changed_percent=100*np.mean(d['order'][a[valid],0] != d['order'][b[valid],0]),
                                         n_ties_excluded=int((~valid2).sum())))
                if si == 0 and wi == 4:
                    ax = axes2[0, ti]
                    perc = audit.divide(100*mat, mat.sum(axis=1)[:,None])
                    im = ax.imshow(perc, cmap='viridis', norm=PowerNorm(.5, vmin=0, vmax=100), interpolation='nearest')
                    ax.set_xticks(range(25), [str(j+1) for j in range(25)], fontsize=7)
                    ax.set_yticks(range(25), [f'{j+1} ({mat[j].sum():,})' for j in range(25)], fontsize=7)
                    ax.set_xlabel('Top-1 mode at w=3.5')
                    ax.set_ylabel('Top-1 mode at w=1 (source sample count)')
                    ax.set_title(f'RIS >{t:.0%} throughout | N={len(ci):,}\nTop-1 changed: {100*(1-np.trace(mat)/mat.sum()):.1f}%')
            if si == 0:
                ax = axes2[1, ti]
                q = pd.DataFrame(overlaps)
                q = q[(q.class_set == name)&(q.threshold == t)]
                bottom = np.zeros(4)
                for n_common, color, label in [(2,'#009e73','Same two modes'),(1,'#e6ab02','One replaced'),(0,'#7b3294','Both replaced')]:
                    v = q[q.n_shared == n_common].sort_values('weight').percent.to_numpy()
                    ax.bar(range(4), v, bottom=bottom, color=color, label=label)
                    for j in range(4):
                        if v[j] > 7: ax.text(j, bottom[j]+v[j]/2, f'{v[j]:.0f}%', ha='center', va='center', fontsize=9)
                    bottom += v
                ax.set_xticks(range(4), ['2','2.5','3','3.5'])
                ax.set_xlabel('Target CFG weight (compared with w=1)')
                ax.set_ylabel('Samples (%)')
                ax.set_ylim(0,100)
                style(ax)
    fig1.suptitle('Within-Both concentration: the same class/seed cohort at every weight\nBand: sample IQR. Error bars: crossed class/seed bootstrap 95% CI. All 50 classes.', fontsize=15)
    axes1[0,0].legend(frameon=False, fontsize=9)
    fig1.tight_layout()
    save(fig1, out, '01_fixed_both_cohort_trajectories')
    fig2.suptitle('Which covariance mode replaces which? Same cohort remains Both at all five weights\nHeatmaps: target-mode percentages within each source-mode row; sqrt color scale. Read sparse rows with their counts.', fontsize=17)
    fig2.tight_layout(rect=(0, .05, .95, .94))
    cax = fig2.add_axes([.962,.43,.009,.42])
    fig2.colorbar(im, cax=cax, ticks=[0,1,5,10,25,50,100], label='Conditional samples (%)')
    fig2.legend(*axes2[1,0].get_legend_handles_labels(), loc='lower center', ncol=3, frameon=False)
    save(fig2, out, '02_mode_identity_transitions')
    fig3.suptitle('Distribution of individual changes from w=1\nSame Both cohort across all five weights. Exact empirical CDFs; all samples retained.', fontsize=15)
    axes3[0,0].legend(frameon=False, fontsize=8)
    fig3.tight_layout()
    save(fig3, out, '03_individual_change_ecdfs')
    for name, rows in [('fixed_cohort_profiles',means),('fixed_cohort_change_distributions',change_dist),
                       ('top1_transition_matrices',identities),('top2_set_overlap',overlaps),('fixed_cohort_sizes',cohorts)]:
        pd.DataFrame(rows).to_csv(out/f'{name}.csv', index=False)


def noise_coordinates(d, root, out):
    z = np.empty((50,10000,25), np.float32)
    noise = None
    provenance = []
    for ci, c in enumerate(d['classes']):
        path = root/'projection_ris/raw'/f'class_{c:03d}.npz'
        with np.load(root/'cache'/f'class_{c:03d}_top25.npz') as b:
            basis = b['basis']
        if path.exists():
            with np.load(root/'projection_ris/cache'/f'class_{c:03d}_top50.npz') as b:
                np.testing.assert_array_equal(basis, b['basis'][:,:25])
            with np.load(path) as v:
                np.testing.assert_array_equal(v['seed_values'], np.arange(10000))
                z[ci] = v['z_top'][:,:25]
                alpha = int(np.flatnonzero(np.isclose(v['alphas'], .95))[0])
                np.testing.assert_array_equal(v['absolute_count'][alpha], d['counts'][ci,0])
            provenance.append(dict(class_idx=int(c), source=str(path), method='existing standardized initial-noise projection'))
        else:
            import torch
            from analyze import make_latents
            torch.set_num_threads(4)
            if noise is None:
                noise = make_latents(range(10000))
            z[ci] = (noise @ torch.from_numpy(basis)).numpy()
            provenance.append(dict(class_idx=int(c), method='regenerated CPU float32 torch seeds 0-9999, multiplied by cached covariance basis'))
    assert np.isfinite(z).all()
    np.savez_compressed(out/'initial_noise_z_top25.npz', z=z, classes=d['classes'], seeds=np.arange(10000))
    return z, provenance


def pattern_ids(z, k, threshold):
    a = np.abs(z[:,:,:k])
    extreme = (a >= threshold).sum(axis=2)
    mid = ((a >= 1)&(a < threshold)).any(axis=2)
    ids = np.where(extreme >= 2, 0, np.where(extreme == 1, np.where(mid, 2, 1), np.where(mid, 3, 4)))
    return ids, extreme


def noise_statistics(d, z, boot, out):
    records, perclass, singles, histograms, surfaces = [], [], [], [], []
    cidx, seeds = np.indices((50,10000))
    for k in SCOPES:
        for tail in TAILS:
            ids, extreme = pattern_ids(z, k, tail)
            row = cidx*5+ids
            bn = boot.sums(row.ravel(), seeds.ravel(), np.ones(ids.size), 5)
            for ti, t in enumerate(audit.THRESHOLDS):
                high = d['counts'][:,0] > t*4096
                both = high & (d['categories'][:,0] == 0)
                one = high & (d['categories'][:,0] == 1)
                bevent = boot.sums(row[both], seeds[both], np.ones(both.sum()), 5)
                for si, name in enumerate(audit.SETS):
                    selected = np.broadcast_to((d['retained'] if si else np.ones(50,bool))[:,None], ids.shape)
                    n_all = int(selected.sum()); n_both = int((selected&both).sum()); n_one = int((selected&one).sum())
                    for pat, label in enumerate(PATTERNS):
                        keep = selected & (ids == pat)
                        n = int(keep.sum()); nb = int((keep&both).sum()); no = int((keep&one).sum())
                        rate_draw = 100*audit.divide(bevent[si,pat], bn[si,pat])
                        composition_draw = 100*audit.divide(bevent[si,pat], bevent[si].sum(axis=0))
                        base_draw = audit.divide(bevent[si].sum(axis=0), bn[si].sum(axis=0))
                        lift_draw = audit.divide(rate_draw/100, base_draw)
                        rec = dict(class_set=name, k=k, extreme_threshold=tail, ris_threshold=t, pattern=label,
                                   n_pattern=n, n_both=nb, n_one_color=no, n_both_all=n_both, n_all=n_all,
                                   pattern_in_all_percent=100*n/n_all,
                                   pattern_in_both_percent=100*nb/n_both,
                                   pattern_in_one_percent=100*no/n_one,
                                   both_rate_percent=100*nb/n if n else np.nan,
                                   base_both_rate_percent=100*n_both/n_all,
                                   both_rate_lift=(nb/n)/(n_both/n_all) if n else np.nan,
                                   gaussian_pattern_percent=100*gaussian_pattern(k,tail,pat))
                        for prefix, draws in [('rate',rate_draw),('composition',composition_draw),('lift',lift_draw)]:
                            stat = audit.interval(draws)
                            if nb == 0: stat['ci_low'] = stat['ci_high'] = np.nan
                            rec.update({f'{prefix}_{key}':value for key,value in stat.items()})
                        records.append(rec)
                    for group, g in [('all',selected),('both',selected&both),('one_color',selected&one)]:
                        counts = np.bincount(extreme[g], minlength=k+1)
                        for j,n in enumerate(counts):
                            histograms.append(dict(class_set=name,k=k,extreme_threshold=tail,ris_threshold=t,
                                                   group=group,n_extreme=j,n=int(n),percent=100*n/g.sum()))
                    single = (ids == 1)&selected
                    lead = np.abs(z[:,:,:k]).argmax(axis=2)
                    for mode in range(k):
                        keep = single & (lead == mode)
                        n,nb = int(keep.sum()),int((keep&both).sum())
                        singles.append(dict(class_set=name,k=k,extreme_threshold=tail,ris_threshold=t,mode=mode+1,
                                            n_pattern=n,n_both=nb,both_rate_percent=100*nb/n if n else np.nan))
                for ci,c in enumerate(d['classes']):
                    for pat,label in enumerate(PATTERNS):
                        keep = ids[ci] == pat
                        perclass.append(dict(class_idx=int(c),k=k,extreme_threshold=tail,ris_threshold=t,pattern=label,
                                             n_pattern=int(keep.sum()),n_both=int((keep&both[ci]).sum())))
            print(f'Noise patterns: first {k} modes, threshold {tail:g}', flush=True)
        ranks = np.sort(np.abs(z[:,:,:k]),axis=2)
        edges = np.array([0,1,1.5,2,2.5,3,np.inf])
        first = np.searchsorted(edges[1:-1],ranks[:,:,-1],side='right')
        second = np.searchsorted(edges[1:-1],ranks[:,:,-2],side='right')
        for si,name in enumerate(audit.SETS):
            selected = np.broadcast_to((d['retained'] if si else np.ones(50,bool))[:,None], first.shape)
            for t in audit.THRESHOLDS:
                both = (d['counts'][:,0] > t*4096)&(d['categories'][:,0] == 0)
                for x in range(6):
                    for y in range(6):
                        keep = selected&(first==x)&(second==y)
                        n,nb = int(keep.sum()),int((keep&both).sum())
                        surfaces.append(dict(class_set=name,k=k,ris_threshold=t,largest_bin=x,second_bin=y,
                                             n=n,n_both=nb,both_rate_percent=100*nb/n if n else np.nan))
    for filename, rows in [('noise_pattern_statistics',records),('noise_pattern_per_class',perclass),
                           ('single_extreme_mode_identity',singles),('extreme_count_histograms',histograms),
                           ('largest_two_noise_coordinates',surfaces)]:
        pd.DataFrame(rows).to_csv(out/f'{filename}.csv',index=False)
    return pd.DataFrame(records),pd.DataFrame(surfaces)


def gaussian_pattern(k,t,pat):
    p = 2*norm.sf(t); small = 2*norm.cdf(1)-1
    single = k*p*(1-p)**(k-1)
    strict = k*p*small**(k-1)
    return (1-(1-p)**k-single, strict, single-strict, (1-p)**k-small**k, small**k)[pat]


def outside_prefix_check(d,z,out):
    rows=[]
    for k in (5,10):
        outside=np.abs(z[:,:,k:])
        for tail in TAILS:
            ids,_=pattern_ids(z,k,tail)
            for t in audit.THRESHOLDS:
                both=(d['counts'][:,0]>t*4096)&(d['categories'][:,0]==0)
                for si,name in enumerate(audit.SETS):
                    selected=np.broadcast_to((d['retained'] if si else np.ones(50,bool))[:,None],ids.shape)
                    keep=selected&both&(ids==1)
                    n=int(keep.sum())
                    rows.append(dict(class_set=name,k=k,extreme_threshold=tail,ris_threshold=t,n_both_strict_prefix=n,
                                     n_with_outside_ge_tail=int((keep&(outside>=tail).any(axis=2)).sum()),
                                     n_with_outside_ge1=int((keep&(outside>=1).any(axis=2)).sum())))
    pd.DataFrame(rows).to_csv(out/'outside_prefix_extremes.csv',index=False)


def noise_figures(table, surfaces, out, ris_threshold=.2):
    coverage = f'>{ris_threshold:.0%}'
    suffix = '' if ris_threshold == .2 else f'_ris_gt{round(100*ris_threshold):02d}'
    fig1, axes1 = plt.subplots(3,2,figsize=(16,14))
    fig2, axes2 = plt.subplots(3,2,figsize=(15,12))
    for ki,k in enumerate(SCOPES):
        for ti,tail in enumerate(TAILS):
            q=table[(table.class_set=='all_50')&(table.k==k)&(table.extreme_threshold==tail)&(table.ris_threshold==ris_threshold)].set_index('pattern').loc[list(PATTERNS)]
            ax=axes1[ki,ti]
            for j,(_,r) in enumerate(q.iterrows()):
                ax.barh(j,r.both_rate_percent,color=COLORS[j],height=.6)
                if np.isfinite(r.rate_ci_low):
                    ax.plot([r.rate_ci_low,r.rate_ci_high],[j,j],color='black',lw=1.4)
                    ax.plot([r.rate_ci_low,r.rate_ci_high],[j,j],'|',color='black')
                ax.text(1.01,j,f'{int(r.n_both):,}/{int(r.n_pattern):,}',transform=ax.get_yaxis_transform(),va='center',fontsize=9)
            ax.axvline(q.base_both_rate_percent.iloc[0],color='#555555',ls='--',lw=1,label='All-sample Both rate')
            ax.set_yticks(range(5),LABELS,fontsize=9)
            ax.invert_yaxis()
            xmax=max(q.both_rate_percent.max(),q.rate_ci_high.max(),q.base_both_rate_percent.iloc[0])*1.15
            ax.set_xlim(0,max(xmax,1))
            ax.set_xlabel(f'P(Both and RIS {coverage} | noise pattern) (%)')
            ax.set_title(f'u1-u{k}, extreme = |z| >= {tail:g}')
            style(ax)
            ax=axes2[ki,ti]
            bottom=np.zeros(3)
            for j,(_,r) in enumerate(q.iterrows()):
                v=np.array([r.pattern_in_all_percent,r.pattern_in_one_percent,r.pattern_in_both_percent])
                ax.bar(range(3),v,bottom=bottom,color=COLORS[j],label=LABELS[j])
                for x in range(3):
                    if v[x]>7: ax.text(x,bottom[x]+v[x]/2,f'{v[x]:.1f}%',ha='center',va='center',fontsize=10,color='white' if j in (0,3) else 'black')
                bottom+=v
            np.testing.assert_allclose(bottom,100,atol=1e-9)
            ax.set_ylim(0,100)
            ax.set_xticks(range(3),['All samples','One-color RIS','Both RIS'])
            ax.set_title(f'u1-u{k}, extreme = |z| >= {tail:g}')
            ax.set_ylabel('Noise-pattern composition (%)')
            style(ax)
    fig1.suptitle(f'Does the initial-noise pattern predict Both at w=1?\nAll 50 classes; RIS {coverage}. Bars: observed rates. Lines: class/seed bootstrap 95% CI. Right labels: Both count / pattern count.',fontsize=15)
    axes1[0,0].legend(loc='lower right',fontsize=8,frameon=False)
    fig1.tight_layout(rect=(0,0,.98,.96),w_pad=5)
    save(fig1,out,'04_noise_patterns_both_probability'+suffix)
    fig2.suptitle(f'Which initial-noise patterns occur among Both samples?\nOne-color and Both require RIS {coverage} at w=1. All-sample background shows how common each pattern is before selection.',fontsize=15)
    fig2.legend(*axes2[0,0].get_legend_handles_labels(),loc='lower center',ncol=3,fontsize=9,frameon=False)
    fig2.tight_layout(rect=(0,.07,1,.95))
    save(fig2,out,'05_noise_pattern_prevalence'+suffix)
    fig,axes=plt.subplots(1,3,figsize=(17,6))
    rates=surfaces[(surfaces.class_set=='all_50')&(surfaces.ris_threshold==ris_threshold)].both_rate_percent
    vmax=max(1,rates.max())
    for ki,k in enumerate(SCOPES):
        q=surfaces[(surfaces.class_set=='all_50')&(surfaces.k==k)&(surfaces.ris_threshold==ris_threshold)]
        mat=q.pivot(index='second_bin',columns='largest_bin',values='both_rate_percent').to_numpy()
        ax=axes[ki]
        im=ax.imshow(mat,origin='lower',cmap='magma',norm=PowerNorm(.5,vmin=0,vmax=vmax))
        for r in q.itertuples():
            if r.n:
                label=f'{r.both_rate_percent:.1f}%\n{r.n_both}/{r.n}'
                ax.text(r.largest_bin,r.second_bin,label,ha='center',va='center',fontsize=7,
                        color='black' if r.both_rate_percent>vmax*.4 else 'white')
        labels=['0-1','1-1.5','1.5-2','2-2.5','2.5-3','3+']
        ax.set_xticks(range(6),labels,rotation=45,ha='right')
        ax.set_yticks(range(6),labels)
        ax.set_title(f'Candidate modes: u1-u{k}')
        ax.set_xlabel('Largest |z| within candidate modes')
        ax.set_ylabel('Second-largest |z|')
    fig.suptitle(f'Both probability by the two largest initial-noise coordinates\nw=1, RIS {coverage}, all 50 classes. Cell: probability and Both/total count. Empty cells have no samples; small counts are uncertain.',fontsize=14)
    fig.tight_layout(rect=(0,0,.93,.90))
    cax=fig.add_axes([.95,.22,.012,.5])
    fig.colorbar(im,cax=cax,label='Both probability (%)')
    save(fig,out,'06_largest_two_noise_coordinates'+suffix)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=OUT)
    p.add_argument('--bootstrap',type=int,default=1000)
    args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    d=audit.load(audit.ROOT)
    boot=audit.Bootstrap(d,args.bootstrap,20260914)
    longitudinal(d,boot,args.output)
    z,provenance=noise_coordinates(d,audit.ROOT,args.output)
    outside_prefix_check(d,z,args.output)
    table,surfaces=noise_statistics(d,z,boot,args.output)
    for threshold in audit.THRESHOLDS:
        noise_figures(table,surfaces,args.output,threshold)
    manifest=dict(classes=d['classes'].tolist(),sources=d['sources'],noise_provenance=provenance,
                  z_definition='z_i = u_i^T epsilon = u_i^T x_T / sigma_T; initial noise, not final-image coordinates.',
                  noise_weight='Noise itself is weight-independent; the Both event is measured at w=1.',
                  scopes=SCOPES,extreme_thresholds=TAILS,ris_thresholds=audit.THRESHOLDS,
                  bootstrap_repetitions=args.bootstrap,bootstrap_seed=20260914,
                  zero_events='If a pattern has zero observed Both events, its bootstrap CI is omitted; zero observations do not establish impossibility.',
                  limitations=['Only listed candidate modes are constrained; coordinates outside the prefix are unrestricted.',
                               'Longitudinal plots condition on remaining Both and above the RIS threshold at every weight.',
                               'Association does not establish that a tail pattern causes Both.',
                               'Pointwise class/seed bootstrap; nonrandom class panel; retained subset fixed.'])
    (args.output/'manifest.json').write_text(json.dumps(manifest,indent=2))
    print(f'Done: {args.output}',flush=True)


if __name__=='__main__':
    main()

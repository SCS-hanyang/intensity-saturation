#!/usr/bin/env python3
"""Display the distribution of within-image mode concentration from saved measurements."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from analyze_sample_ris_concentration import STEM, CATEGORIES
from analyze_cfg_weight_signed_ris_balance import DEFAULT_RESULTS_ROOT, WEIGHTS, RIS_COVERAGE_THRESHOLDS

OUT = 'sample_ris_effective_modes_50classes'


def concentration(magnitude):
    total = magnitude.sum(axis=1, keepdims=True)
    p = np.divide(magnitude, total, out=np.full_like(magnitude, np.nan), where=total>0)
    effective = 1 / np.sum(p*p, axis=1)
    cumulative = np.cumsum(np.sort(p, axis=1)[:, ::-1], axis=1)
    n80 = np.where(total[:, 0]>0, np.sum(cumulative < .8, axis=1)+1, np.nan)
    return effective, n80, cumulative


def load_data(root):
    manifest = json.loads((root/'cfg_weight_ris_composition_grouped_magnitude_50classes_manifest.json').read_text())
    blocks=[]
    for c in manifest['class_ids']:
        with np.load(root/STEM/f'class_{c:03d}.npz') as z:
            block={k:z[k] for k in ('category','weight_index','ris_count')}
            for scope, mag in [('u1_u25',z['unsigned']), ('u2_u9',z['unsigned'][:,1:9])]:
                assert np.isfinite(mag).all() and (mag>=0).all()
                neff,n80,cumulative=concentration(mag)
                valid=np.isfinite(neff)
                assert np.all((neff[valid]>=1-1e-10)&(neff[valid]<=mag.shape[1]+1e-10))
                np.testing.assert_allclose(cumulative[valid,-1],1,atol=1e-12)
                block[f'{scope}_neff']=neff
                block[f'{scope}_n80']=n80
                block[f'{scope}_cumulative']=cumulative
            blocks.append(block)
    return {k:np.concatenate([b[k] for b in blocks]) for k in blocks[0]}


def cohorts(d):
    for ci,category in enumerate(CATEGORIES):
        for ti,t in enumerate(RIS_COVERAGE_THRESHOLDS):
            for wi,w in enumerate(WEIGHTS):
                keep=(d['category']==ci)&(d['weight_index']==wi)&(d['ris_count']>=int(np.ceil(t*4096)))
                yield ci,ti,wi,category,t,w,keep


def summary(d,root):
    rows=[]
    for ci,ti,wi,category,t,w,keep in cohorts(d):
        for scope in ('u1_u25','u2_u9'):
            for metric in ('neff','n80'):
                v=d[f'{scope}_{metric}'][keep]
                v=v[np.isfinite(v)]
                rows.append(dict(category=category,ris_min_coverage=t,weight=w,scope=scope,metric=metric,
                                 n_samples=int(keep.sum()),n_defined=len(v),
                                 **dict(zip(('p10','p25','median','p75','p90'),np.quantile(v,[.1,.25,.5,.75,.9]))),
                                 fraction_le2=float((v<=2).mean()),fraction_le5=float((v<=5).mean())))
    table=pd.DataFrame(rows)
    # The effective-count measurements already existed in the previous analysis.
    old=pd.read_csv(root/'tables'/f'{STEM}.csv')
    for row in table[table.metric=='neff'].itertuples():
        previous=old[(old.category==row.category)&(old.ris_min_coverage==row.ris_min_coverage)&
                     (old.weight==row.weight)&(old.metric==f'effective_modes_unsigned_within_{row.scope}')].iloc[0]
        np.testing.assert_allclose([row.p10,row.median,row.p90],[previous.p10,previous['median'],previous.p90],atol=1e-12)
    table.to_csv(root/'tables'/f'{OUT}.csv',index=False)
    return table


def ridges(d,root,scope='u1_u25'):
    n=25 if scope=='u1_u25' else 8
    scope_label='u1–u25' if n==25 else 'u2–u9'
    colors=('#3268ad','#c77530')
    bins=np.linspace(1,n,49 if n==25 else 29)
    distributions={}
    tallest=0
    for ci,ti,wi,category,t,w,keep in cohorts(d):
        if ci>1: continue
        v=d[f'{scope}_neff'][keep]
        v=v[np.isfinite(v)]
        hist,_=np.histogram(v,bins=bins)
        probability=hist/len(v)
        assert hist.sum()==len(v)
        tallest=max(tallest,probability.max())
        distributions[ci,ti,wi]=(probability,np.quantile(v,[.1,.5,.9]))
    fig,axes=plt.subplots(2,3,figsize=(15.2,8.8),sharex=True,sharey=True)
    for ci,title in enumerate(('Both black and white','One-color-dominant')):
        for ti,t in enumerate(RIS_COVERAGE_THRESHOLDS):
            ax=axes[ci,ti]
            ax.axvspan(1,2,color='#d9e5d7',alpha=.65,zorder=0)
            for wi,w in enumerate(WEIGHTS):
                base=4-wi
                probability,q=distributions[ci,ti,wi]
                ax.stairs(base+probability/tallest*.74,bins,baseline=base,fill=True,
                          facecolor=colors[ci],edgecolor=colors[ci],alpha=.60,lw=.6)
                ax.plot(q[[0,2]],[base-.035]*2,color=colors[ci],lw=1.7)
                ax.scatter(q[1],base-.035,s=22,c='white',edgecolor=colors[ci],zorder=5,linewidth=1.4)
                ax.text(n-.35,base+.52,f'med. {q[1]:.1f}',ha='right',va='center',fontsize=9,color=colors[ci])
            ax.set_title(f'{title}  |  RIS ≥ {t:.0%}',fontsize=12,pad=17)
            ax.set_xlim(1,n)
            ax.set_ylim(-.30,5.05)
            ax.set_yticks(range(5),[f'{w:g}' for w in reversed(WEIGHTS)])
            ax.set_xticks([1,2,5,10,15,20,25] if n==25 else [1,2,3,4,5,6,7,8])
            ax.tick_params(axis='both',labelsize=9)
            ax.spines[['top','right','left']].set_visible(False)
            ax.tick_params(axis='y',length=0)
            ax.grid(axis='x',alpha=.13,zorder=0)
            if ci==1: ax.set_xlabel('Effective number of modes',fontsize=11)
            if ti==0: ax.set_ylabel('CFG weight',fontsize=11)
    fig.suptitle('How many modes is each sample spread across?',fontsize=21,y=.985)
    fig.text(.5,.934,f'1 = one mode only     ·     2 = two equal modes     ·     {n} = all {n} modes equally',ha='center',fontsize=12)
    fig.text(.5,.90,f'RIS component magnitudes within {scope_label}  |  50 classes  |  mode identities may differ across samples',ha='center',fontsize=10,color='#555555')
    handles=[Line2D([],[],color='#666666',marker='o',markerfacecolor='white',lw=1.5,label='Dot + label: median; line: 10th–90th percentiles')]
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,.046),frameon=False,fontsize=10)
    fig.text(.5,.025,'← Concentrated in fewer modes                                      Spread across more modes →',ha='center',fontsize=11)
    fig.text(.5,.003,'Shaded ridges: empirical histograms, same vertical scale. Green region: effective count 1–2. No smoothing or sample subsampling.',ha='center',fontsize=9,color='#555555')
    fig.subplots_adjust(left=.06,right=.985,top=.82,bottom=.15,hspace=.35,wspace=.12)
    for ext in ('png','pdf'):
        fig.savefig(root/'figures'/f'{OUT}_{scope}.{ext}',dpi=200,bbox_inches='tight')
    plt.close(fig)


def cumulative_plot(d,root):
    fig,axes=plt.subplots(2,3,figsize=(15,8),sharex=True,sharey=True)
    colors=plt.cm.viridis(np.linspace(.08,.9,5))
    rank=np.arange(1,26)
    for ci,ti,wi,category,t,w,keep in cohorts(d):
        if ci>1: continue
        ax=axes[ci,ti]
        curve=np.median(d['u1_u25_cumulative'][keep],axis=0)
        ax.plot(rank,curve*100,color=colors[wi],lw=2,label=f'w={w:g}')
    for ci,title in enumerate(('Both black and white','One-color-dominant')):
        for ti,t in enumerate(RIS_COVERAGE_THRESHOLDS):
            ax=axes[ci,ti]
            ax.plot(rank,rank/25*100,color='#999999',ls='--',lw=1,label='25 equal modes')
            ax.axhline(80,color='#aaaaaa',lw=1,ls=':')
            ax.set_title(f'{title}  |  RIS ≥ {t:.0%}',fontsize=12)
            ax.set_xlim(1,25); ax.set_ylim(0,102)
            ax.set_xticks([1,2,5,10,15,20,25]); ax.set_yticks([0,20,40,60,80,100])
            ax.grid(alpha=.13); ax.spines[['top','right']].set_visible(False)
            if ci==1: ax.set_xlabel('Number of largest modes retained in each sample')
            if ti==0: ax.set_ylabel('Median cumulative\ncomponent magnitude (%)')
    fig.suptitle('How quickly do the largest modes accumulate magnitude?',fontsize=20,y=.985)
    fig.text(.5,.929,'Steeper rise = stronger concentration. Every sample ranks its own modes before the median is calculated.',ha='center',fontsize=11)
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,.04),ncol=6,frameon=False)
    fig.text(.5,.013,'Shares are normalized within u1–u25 using absolute RIS component magnitudes; they are not total-image RIS attribution percentages.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.10,1,.88),h_pad=2.3)
    for ext in ('png','pdf'):
        fig.savefig(root/'figures'/f'{OUT}_cumulative.{ext}',dpi=190,bbox_inches='tight')
    plt.close(fig)


def report(table,root):
    lines=['# Per-sample concentration: effective mode count','',
           'For each saved sample, b_i = sum_RIS |a_i u_i|; p_i = b_i / sum_j b_j within the explicitly stated candidate set. Effective mode count N_eff = 1 / sum_i p_i^2. It is invariant to mode identity and equals m when exactly m modes contribute equally. It is a continuous concentration index, not a count of nonzero modes.',
           'The main figure uses u1–u25; a supplementary figure uses only u2–u9. These are conditional component-magnitude distributions before cancellation. They are not shares of actual RIS magnitude or explained variance. The remaining modes are outside these indices, not compressed into a fictitious single mode.',
           'N80 is the smallest sample-specific number of largest b_i needed to accumulate at least 80% of sum_j b_j. Cumulative curves show the median of per-sample cumulative shares at every rank.',
           'Images, masks, class bases, projections, cohorts, and signed/unsigned measurements are unchanged. All samples are read from the preceding validated NPZ files. No fitting, smoothing, subsampling, clipping, or outcome-based filtering is used. Histograms use fixed bins over the full theoretical domain and one shared vertical scale. Percentile lines cover the central 80%; full histograms retain the tails. Every sample has equal weight.',
           'Validation: all effective-count quantiles reproduce the previously stored summary for every category, weight, and threshold. Every valid count is between 1 and the candidate set size; cumulative shares end at 1; every sample is accounted for by the displayed histograms. Toy distributions check single-mode, equal two-mode, uniform 25-mode, permutation invariance and zero-denominator handling.','',
           '| Category | RIS ≥ | CFG | Median effective modes | 10–90% interval | Median modes for 80% | Samples with N_eff ≤2 |',
           '|---|---:|---:|---:|---:|---:|---:|']
    for r in table[(table.scope=='u1_u25')&(table.metric=='neff')&(table.category!='no_pure_black_white')].itertuples():
        n80=table[(table.scope=='u1_u25')&(table.metric=='n80')&(table.category==r.category)&(table.weight==r.weight)&(table.ris_min_coverage==r.ris_min_coverage)].iloc[0]['median']
        lines.append(f'| {r.category} | {r.ris_min_coverage:.0%} | {r.weight:g} | {r.median:.2f} | {r.p10:.2f}–{r.p90:.2f} | {n80:g} | {100*r.fraction_le2:.2f}% |')
    (root/'tables'/f'{OUT}.md').write_text('\n'.join(lines)+'\n')


def main():
    toy=np.zeros((3,25)); toy[0,7]=1; toy[1,[3,19]]=.5; toy[2,:]=1/25
    neff,n80,curves=concentration(toy)
    np.testing.assert_allclose(neff,[1,2,25])
    np.testing.assert_array_equal(n80,[1,2,20])
    np.testing.assert_allclose(concentration(toy[:,::-1])[0],neff)
    assert np.isnan(concentration(np.zeros((1,25)))[0]).all()
    root=DEFAULT_RESULTS_ROOT
    d=load_data(root)
    table=summary(d,root)
    ridges(d,root)
    ridges(d,root,'u2_u9')
    cumulative_plot(d,root)
    report(table,root)
    print('Saved concentration figures, summary and methods; all checks passed.',flush=True)
    print(table[(table.scope=='u1_u25')&(table.category=='both_black_white')&(table.ris_min_coverage==.1)].to_string(index=False),flush=True)


if __name__=='__main__':
    main()

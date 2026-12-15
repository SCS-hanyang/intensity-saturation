#!/usr/bin/env python3
"""Prefix tail enrichment and single-versus-multiple maximum initial-noise strength."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import mannwhitneyu
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import analyze_eigenmode_weight_composition as audit
from analyze_both_mode_transitions_and_noise_tails import OUT as SOURCE, save, style

OUT = SOURCE/'top5_top10_tail_strength'
SCOPES = (5, 10)
TAILS = (1.5, 2.)
GROUPS = ('single', 'multiple', 'strict_single')


def simultaneous(rows, draws, field):
    """Centered, standardized bootstrap maximum across each 12-condition family."""
    for name in audit.SETS:
        ix = [i for i,r in enumerate(rows) if r['class_set'] == name]
        values = np.array([draws[i] for i in ix])
        points = np.array([rows[i][field] for i in ix])
        se = np.nanstd(values, axis=1, ddof=1)
        valid = np.isfinite(values).all(axis=0)
        assert valid.mean() >= .95 and (se > 0).all()
        critical = np.quantile(np.max(np.abs((values[:,valid]-points[:,None])/se[:,None]),axis=0), .95)
        for j,i in enumerate(ix):
            rows[i].update({field+'_sim95_low': points[j]-critical*se[j],
                            field+'_sim95_high': points[j]+critical*se[j],
                            field+'_sim95_critical': critical})


def analyze(d, z, boot, out, statistic='maximum'):
    enrich, enrich_draws, contrasts, delta_draws, summaries, per_class = [], [], [], [], [], []
    ecdfs = {}
    cg, sg = np.indices((50,10000))
    for k in SCOPES:
        az = np.abs(z[:,:,:k]).astype(float)
        maximum = az.max(axis=2)
        for tail in TAILS:
            n_extreme = (az >= tail).sum(axis=2)
            if statistic == 'mean_extreme':
                maximum = np.divide((az*(az >= tail)).sum(axis=2), n_extreme,
                                    out=np.zeros_like(maximum), where=n_extreme > 0)
            masks = (n_extreme == 1, n_extreme >= 2,
                     (n_extreme == 1) & ((az >= 1).sum(axis=2) == 1))
            events = [np.ones((50,10000),bool)] + [
                (d['categories'][:,0] == 0) & (d['counts'][:,0] > t*4096) for t in audit.THRESHOLDS]
            # The strict-single group overlaps single intentionally; their contrasts are separate.
            row, seed, val = [], [], []
            for ei,event in enumerate(events):
                for gi,mask in enumerate(masks):
                    keep = event & mask
                    row.append(cg[keep]*12 + ei*3 + gi)
                    seed.append(sg[keep])
                    val.append(maximum[keep])
            row, seed, val = map(np.concatenate,(row,seed,val))
            mat = sparse.csr_matrix((np.ones(len(row)),(row,seed)),shape=(600,10000))
            ns = (mat @ boot.seed_counts).reshape(50,4,3,boot.reps)
            counts = np.asarray(mat.sum(axis=1)).reshape(50,4,3)
            mat = sparse.csr_matrix((val,(row,seed)),shape=(600,10000))
            sums = np.asarray(mat.sum(axis=1)).reshape(50,4,3)
            ss = (mat @ boot.seed_counts).reshape(50,4,3,boot.reps)
            event_counts = np.array([e.sum(axis=1) for e in events]).T
            erow, eseed = [], []
            for ei,event in enumerate(events):
                erow.append(cg[event]*4+ei)
                eseed.append(sg[event])
            erow, eseed = map(np.concatenate,(erow,eseed))
            event_boot = boot.sums(erow,eseed,np.ones(len(erow)),4)
            for si,name in enumerate(audit.SETS):
                select = d['retained'] if si else np.ones(50,bool)
                cw = boot.class_counts[si]
                n = counts[select].sum(axis=0)
                mean = audit.divide(sums[select].sum(axis=0),n)
                bn = np.einsum('cegb,cb->egb',ns,cw)
                bm = audit.divide(np.einsum('cegb,cb->egb',ss,cw),bn)
                for ei,event in enumerate(events):
                    for gi,group in enumerate(GROUPS):
                        v = maximum[event & masks[gi] & select[:,None]]
                        summaries.append(dict(class_set=name,k=k,tail=tail,ris_threshold=0 if ei==0 else audit.THRESHOLDS[ei-1],
                                              group=group,**audit.distribution(v),**audit.interval(bm[ei,gi])))
                    if ei==0:
                        continue
                    t = audit.THRESHOLDS[ei-1]
                    meta = dict(class_set=name,k=k,tail=tail,ris_threshold=t)
                    pb = n[ei,1]/event_counts[select,ei].sum()
                    pa = n[0,1]/event_counts[select,0].sum()
                    bpb = bn[ei,1]/event_boot[si,ei]
                    bpa = bn[0,1]/event_boot[si,0]
                    enrich.append(dict(**meta,n_both=int(event_counts[select,ei].sum()),n_multiple_both=int(n[ei,1]),
                                       all_percent=100*pa,both_percent=100*pb,difference_pp=100*(pb-pa),
                                       lift=pb/pa,relative_increase_percent=100*(pb/pa-1),
                                       **{'difference_'+key:value for key,value in audit.interval(100*(bpb-bpa)).items()},
                                       **{'lift_'+key:value for key,value in audit.interval(bpb/bpa).items()}))
                    enrich_draws.append(100*(bpb-bpa))
                    for gi in (0,2):
                        single = maximum[event & masks[gi] & select[:,None]]
                        multi = maximum[event & masks[1] & select[:,None]]
                        delta = mean[ei,gi]-mean[ei,1]
                        bd = bm[ei,gi]-bm[ei,1]
                        bgdelta = mean[0,gi]-mean[0,1]
                        auc = mannwhitneyu(single,multi,alternative='two-sided',method='asymptotic').statistic/(len(single)*len(multi))
                        pooled_sd = np.sqrt(((len(single)-1)*single.var(ddof=1)+(len(multi)-1)*multi.var(ddof=1))/(len(single)+len(multi)-2))
                        common = select & (counts[:,ei,gi]>0) & (counts[:,ei,1]>0)
                        cd = audit.divide(sums[:,ei,gi],counts[:,ei,gi])-audit.divide(sums[:,ei,1],counts[:,ei,1])
                        bcd = audit.divide(ss[:,ei,gi],ns[:,ei,gi])-audit.divide(ss[:,ei,1],ns[:,ei,1])
                        valid = common[:,None] & np.isfinite(bcd)
                        eqdraw = audit.divide((np.where(valid,bcd,0)*cw).sum(axis=0),(cw*valid).sum(axis=0))
                        rec = dict(**meta,comparison=GROUPS[gi]+'_minus_multiple',n_single=len(single),n_multiple=len(multi),
                                   single_mean=single.mean(),multiple_mean=multi.mean(),delta=delta,
                                   single_median=np.median(single),multiple_median=np.median(multi),
                                   **audit.interval(bd),background_delta=bgdelta,excess_delta=delta-bgdelta,
                                   **{'excess_'+key:value for key,value in audit.interval(bd-(bm[0,gi]-bm[0,1])).items()},
                                   probability_single_gt_multiple=auc,cliffs_delta=2*auc-1,cohens_d=delta/pooled_sd,
                                   common_classes=int(common.sum()),class_positive_fraction=float((cd[common]>0).mean()),
                                   equal_class_delta=float(cd[common].mean()),
                                   **{'equal_class_'+key:value for key,value in audit.interval(eqdraw).items()})
                        contrasts.append(rec)
                        delta_draws.append(bd)
                        for ci in np.flatnonzero(common):
                            per_class.append(dict(**meta,comparison=rec['comparison'],class_id=int(d['classes'][ci]),
                                                  n_single=int(counts[ci,ei,gi]),n_multiple=int(counts[ci,ei,1]),delta=float(cd[ci])))
                    if si==0:
                        ecdfs[k,tail,t] = [np.sort(maximum[event & mask]) for mask in masks]
            print(f'Completed u1-u{k}, tail {tail:g}',flush=True)
    simultaneous(enrich,enrich_draws,'difference_pp')
    # Strict-single cells can be sparse; only the primary contrast receives familywise inference.
    ix = [i for i,r in enumerate(contrasts) if r['comparison']=='single_minus_multiple']
    simultaneous([contrasts[i] for i in ix],[delta_draws[i] for i in ix],'delta')
    tables = {'enrichment':enrich,statistic+'_contrasts':contrasts,statistic+'_distributions':summaries,
              statistic+'_per_class_contrasts':per_class}
    for filename,rows in tables.items():
        pd.DataFrame(rows).to_csv(out/(filename+'.csv'),index=False)
    return pd.DataFrame(enrich),pd.DataFrame(contrasts),ecdfs


def figures(enrichment, contrasts, ecdfs, out, statistic='maximum'):
    strength_label = 'max |z|' if statistic == 'maximum' else 'mean |z| of extreme coordinates'
    fig,axes = plt.subplots(2,2,figsize=(12,8))
    for ki,k in enumerate(SCOPES):
        for ti,tail in enumerate(TAILS):
            ax=axes[ki,ti]
            q=enrichment[(enrichment.class_set=='all_50')&(enrichment.k==k)&(enrichment['tail']==tail)]
            ax.bar(range(3),q.both_percent,color='#0072b2',width=.6)
            ax.axhline(q.all_percent.iloc[0],color='#d55e00',ls='--',label=f'All samples: {q.all_percent.iloc[0]:.2f}%')
            for x,r in enumerate(q.itertuples()):
                ax.text(x,r.both_percent+1.5,f'{r.both_percent:.2f}%\n+{r.difference_pp:.2f} pp; {r.lift:.2f}x',ha='center',fontsize=9)
            ax.set_ylim(0,min(100,max(q.both_percent)*1.35))
            ax.set_xticks(range(3),['RIS >5%','RIS >10%','RIS >20%'])
            ax.set_title(f'u1-u{k}, at least 2 coordinates with |z| >= {tail:g}')
            ax.set_ylabel('Pattern prevalence among Both (%)')
            ax.legend(frameon=False,fontsize=9)
            style(ax)
    fig.suptitle('Multiple-extreme enrichment among Both at w=1 | All 50 classes')
    fig.tight_layout()
    save(fig,out,'01_multiple_extreme_enrichment')
    fig,axes=plt.subplots(2,2,figsize=(12,8),sharex=True)
    for ki,k in enumerate(SCOPES):
        for ti,tail in enumerate(TAILS):
            ax=axes[ki,ti]
            for comparison,offset,color,label in [('single_minus_multiple',0,'#0072b2','Exactly 1 minus 2+')]:
                q=contrasts[(contrasts.class_set=='all_50')&(contrasts.k==k)&(contrasts['tail']==tail)&(contrasts.comparison==comparison)]
                ax.errorbar(np.arange(3)+offset,q.delta,yerr=[q.delta-q.delta_sim95_low,q.delta_sim95_high-q.delta],fmt='o',capsize=4,color=color,label=label)
            ax.axhline(0,color='black',lw=1)
            ax.set_title(f'u1-u{k}, extreme threshold {tail:g}')
            ax.set_ylabel(f'Mean difference: {strength_label}')
            ax.set_xticks(range(3),['RIS >5%','RIS >10%','RIS >20%'])
            ax.legend(frameon=False,fontsize=9)
            style(ax)
    fig.suptitle('Is the single extreme larger? Both at w=1, all 50 classes\nSingle minus 2+; 95% simultaneous bootstrap intervals across 12 conditions for this statistic',fontsize=13)
    fig.tight_layout()
    save(fig,out,f'02_{statistic}_difference_simultaneous_ci')
    for t in audit.THRESHOLDS:
        fig,axes=plt.subplots(2,2,figsize=(12,8))
        for ki,k in enumerate(SCOPES):
            for ti,tail in enumerate(TAILS):
                ax=axes[ki,ti]
                for v,label,color in zip(ecdfs[k,tail,t],('Exactly 1 extreme','2+ extremes','1 extreme, all others <1'),('#0072b2','#009e73','#d55e00')):
                    ax.plot(v,np.arange(1,len(v)+1)/len(v),label=f'{label} (n={len(v):,})',color=color)
                ax.set_title(f'u1-u{k}, extreme threshold {tail:g}')
                ax.set_xlabel(strength_label)
                ax.set_ylabel('Cumulative sample fraction')
                ax.legend(frameon=False,fontsize=9)
                style(ax)
        fig.suptitle(f'Distribution overlap: Both at w=1, RIS >{t:.0%}, all 50 classes')
        fig.tight_layout()
        save(fig,out,f'03_{statistic}_ecdf_ris_gt{round(100*t):02d}')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bootstrap',type=int,default=2000)
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    d=audit.load(audit.ROOT)
    with np.load(SOURCE/'initial_noise_z_top25.npz') as f:
        z=f['z']
        np.testing.assert_array_equal(f['classes'],d['classes'])
        np.testing.assert_array_equal(f['seeds'],np.arange(10000))
    assert np.isfinite(z).all()
    boot=audit.Bootstrap(d,args.bootstrap,20260915)
    e,c,ecdfs=analyze(d,z,boot,OUT)
    figures(e,c,ecdfs,OUT)
    mean_out=OUT/'mean_extreme'
    mean_out.mkdir(exist_ok=True)
    e,c,ecdfs=analyze(d,z,boot,mean_out,statistic='mean_extreme')
    figures(e,c,ecdfs,mean_out,statistic='mean_extreme')
    (OUT/'manifest.json').write_text(json.dumps(dict(bootstrap_repetitions=args.bootstrap,seed=20260915,
        z_definition='Initial noise: z_i = u_i^T epsilon; covariance-ranked prefix, not sample-ranked modes.',
        primary='Within Both at w=1: mean(max absolute z | exactly 1 extreme) minus mean(max absolute z | 2+ extremes).',
        strict_single='Exactly one extreme and all remaining prefix coordinates have absolute z <1.',
        inference='Crossed class/shared-seed bootstrap. Centered standardized max across 12 primary conditions for simultaneous 95% intervals, separately per class set and strength statistic. Strict single is exploratory pointwise only.',
        secondary='Per-sample mean absolute z over coordinates exceeding the tail threshold; samples weighted equally, not pooled coordinates.',
        limitations=['Observational, not causal; finite nonrandom class panel.','Coordinates outside the candidate prefix are unconstrained.',
                     'AUC/Cliff effect sizes are descriptive; no IID rank-test p-values are used.',
                     'Mean significance is not disjoint distributions. Equal-class analysis uses classes represented in both groups.'],
        source_noise=str(SOURCE/'initial_noise_z_top25.npz'),sources=d['sources']),indent=2))
    print(f'Done: {OUT}',flush=True)


if __name__=='__main__':
    main()

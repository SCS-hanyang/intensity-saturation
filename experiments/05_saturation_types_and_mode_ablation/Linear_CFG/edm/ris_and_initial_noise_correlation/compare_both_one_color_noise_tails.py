#!/usr/bin/env python3
"""Direct Both versus One-color comparison of multiple initial-noise extremes."""
import json

import numpy as np
import pandas as pd
from scipy import sparse
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import analyze_eigenmode_weight_composition as audit
from analyze_both_mode_transitions_and_noise_tails import OUT as SOURCE, save, style
from analyze_top_modes_tail_strength import simultaneous

OUT = SOURCE/'both_vs_one_color'


def main():
    OUT.mkdir(exist_ok=True)
    d=audit.load(audit.ROOT)
    with np.load(SOURCE/'initial_noise_z_top25.npz') as f:
        z=f['z']
        np.testing.assert_array_equal(f['classes'],d['classes'])
        np.testing.assert_array_equal(f['seeds'],np.arange(10000))
    boot=audit.Bootstrap(d,2000,20260916)
    ci,seeds=np.indices((50,10000))
    rows,draws,perclass=[],[],[]
    prior=pd.read_csv(SOURCE/'noise_pattern_statistics.csv')
    for k in (5,10):
        for tail in (1.5,2.):
            multiple=(np.abs(z[:,:,:k])>=tail).sum(axis=2)>=2
            r,s=[],[]
            for ti,t in enumerate(audit.THRESHOLDS):
                keep=(d['counts'][:,0]>t*4096)&(d['categories'][:,0]<2)
                group=ti*4+d['categories'][:,0]*2+multiple
                r.append(ci[keep]*12+group[keep])
                s.append(seeds[keep])
            r,s=np.concatenate(r),np.concatenate(s)
            mat=sparse.csr_matrix((np.ones(len(r)),(r,s)),shape=(600,10000))
            n=np.asarray(mat.sum(axis=1)).reshape(50,3,2,2)
            bn=(mat@boot.seed_counts).reshape(50,3,2,2,boot.reps)
            for si,name in enumerate(audit.SETS):
                selected=d['retained'] if si else np.ones(50,bool)
                total=n[selected].sum(axis=0)
                btotal=np.einsum('ctgeb,cb->tgeb',bn,boot.class_counts[si])
                p=audit.divide(total[:,:,1],total.sum(axis=2))
                bp=audit.divide(btotal[:,:,1],btotal.sum(axis=2))
                for ti,t in enumerate(audit.THRESHOLDS):
                    delta=100*(p[ti,0]-p[ti,1])
                    bdelta=100*(bp[ti,0]-bp[ti,1])
                    cp=audit.divide(n[:,ti,:,1],n[:,ti].sum(axis=2))
                    bcp=audit.divide(bn[:,ti,:,1],bn[:,ti].sum(axis=2))
                    common=selected&np.isfinite(cp).all(axis=1)
                    class_delta=100*(cp[:,0]-cp[:,1])
                    bclass_delta=100*(bcp[:,0]-bcp[:,1])
                    valid=common[:,None]&np.isfinite(bclass_delta)
                    cw=boot.class_counts[si]*valid
                    eq=audit.divide((np.where(valid,bclass_delta,0)*cw).sum(axis=0),cw.sum(axis=0))
                    meta=dict(class_set=name,k=k,tail=tail,ris_threshold=t)
                    record=dict(**meta,n_both=int(total[ti,0].sum()),n_one=int(total[ti,1].sum()),
                                n_multiple_both=int(total[ti,0,1]),n_multiple_one=int(total[ti,1,1]),
                                both_percent=100*p[ti,0],one_percent=100*p[ti,1],difference_pp=delta,
                                prevalence_ratio=p[ti,0]/p[ti,1],**audit.interval(bdelta),
                                equal_class_difference_pp=class_delta[common].mean(),common_classes=int(common.sum()),
                                **{'equal_class_'+key:value for key,value in audit.interval(eq).items()})
                    old=prior[(prior.class_set==name)&(prior.k==k)&(prior.extreme_threshold==tail)&
                              (prior.ris_threshold==t)&(prior.pattern=='multiple_extreme')].iloc[0]
                    np.testing.assert_allclose([record['both_percent'],record['one_percent']],
                                               [old.pattern_in_both_percent,old.pattern_in_one_percent])
                    rows.append(record)
                    draws.append(bdelta)
                    for c in np.flatnonzero(common):
                        perclass.append(dict(**meta,class_id=int(d['classes'][c]),difference_pp=class_delta[c],
                                             both_percent=100*cp[c,0],one_percent=100*cp[c,1],
                                             n_both=int(n[c,ti,0].sum()),n_one=int(n[c,ti,1].sum())))
            print(f'Compared u1-u{k}, tail {tail:g}',flush=True)
    simultaneous(rows,draws,'difference_pp')
    table=pd.DataFrame(rows)
    table.to_csv(OUT/'both_vs_one_statistics.csv',index=False)
    pd.DataFrame(perclass).to_csv(OUT/'per_class_differences.csv',index=False)
    np.savez_compressed(OUT/'bootstrap_difference_draws.npz',draws=np.array(draws))
    fig,axes=plt.subplots(2,2,figsize=(12,8))
    fig2,axes2=plt.subplots(2,2,figsize=(12,8))
    for ki,k in enumerate((5,10)):
        for ti,tail in enumerate((1.5,2.)):
            q=table[(table.class_set=='all_50')&(table.k==k)&(table['tail']==tail)]
            ax=axes[ki,ti]
            x=np.arange(3)
            for offset,col,color,label in ((-.18,'one_percent','#d55e00','One-color'),(.18,'both_percent','#0072b2','Both')):
                ax.bar(x+offset,q[col],width=.34,color=color,label=label)
                for xx,value in zip(x+offset,q[col]):
                    ax.text(xx,value+.02*max(q.both_percent.max(),q.one_percent.max()),f'{value:.2f}',ha='center',fontsize=9)
            ax.set_ylim(0,min(100,1.25*max(q.both_percent.max(),q.one_percent.max())))
            ax.set_ylabel('Samples with 2+ extreme coordinates (%)')
            ax.legend(frameon=False,fontsize=9)
            ax2=axes2[ki,ti]
            ax2.errorbar(x,q.difference_pp,yerr=[q.difference_pp-q.difference_pp_sim95_low,
                                               q.difference_pp_sim95_high-q.difference_pp],fmt='o',capsize=5,color='#0072b2')
            ax2.axhline(0,color='black',lw=1)
            ax2.set_ylabel('Both minus One-color (percentage points)')
            for a in (ax,ax2):
                a.set_xticks(x,['RIS >5%','RIS >10%','RIS >20%'])
                a.set_title(f'u1-u{k}, |z| >= {tail:g} in at least 2 coordinates')
                style(a)
    fig.suptitle('Multiple initial-noise extremes: Both versus One-color | w=1, all 50 classes')
    fig.tight_layout()
    save(fig,OUT,'01_both_vs_one_prevalence')
    fig2.suptitle('Is the pattern more frequent among Both?\n95% simultaneous class/seed bootstrap intervals across 12 comparisons',fontsize=13)
    fig2.tight_layout()
    save(fig2,OUT,'02_both_minus_one_simultaneous_ci')
    (OUT/'manifest.json').write_text(json.dumps(dict(weight=1,bootstrap_repetitions=2000,seed=20260916,
        candidate_modes='Covariance-ranked prefixes u1-u5 and u1-u10; initial-noise z.',
        estimand='P(2+ extreme coordinates | Both, RIS coverage) minus P(2+ extreme coordinates | One-color, same RIS coverage).',
        inference='Crossed class/shared-seed bootstrap, simultaneous 95% across 12 comparisons separately per class set. Equal-class sensitivity uses pointwise intervals.',
        caveats=['Nonrandom class panel; association not causation.','RIS bins are nested; comparisons use identical lower cutoffs, not exactly matched RIS area.'],
        source_noise=str(SOURCE/'initial_noise_z_top25.npz'),sources=d['sources']),indent=2))
    print(table[table.class_set=='all_50'].round(4).to_string(index=False),flush=True)


if __name__=='__main__':
    main()

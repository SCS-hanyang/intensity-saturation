#!/usr/bin/env python3
"""Full-image low-RIS concentration baseline and descriptive cohort mean comparisons."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from analyze_cfg_weight_signed_ris_balance import DEFAULT_DATA_ROOT, DEFAULT_RESULTS_ROOT, WEIGHTS, RIS_COVERAGE_THRESHOLDS
from analyze_cfg_weight_ris_magnitude import source_signature
from analyze_sample_ris_concentration import STEM as RIS_CACHE, CATEGORIES
from analyze_ris_nonris_concentration_class_filter import STEM as REGION_CACHE
from analyze_concentration_coverage_sweep import describe, Q

STEM='low_ris_full_image_concentration_baseline'


def measure(c,args):
    root=args.results_root
    bp=root/'cache'/f'class_{c:03d}_top25.npz'
    cp=root/'cfg_weight_signed_ris_balance/raw'/f'class_{c:03d}.npz'
    paths=[args.data_root/f'class_{c}/cfg_samples/cfg/w{w:g}/final.npy' for w in WEIGHTS]
    signature=source_signature([bp,cp,*paths])
    target=root/STEM/f'class_{c:03d}.npz'
    if target.exists() and not args.overwrite:
        with np.load(target) as z:
            if int(z['schema'])==1 and str(z['signature'])==json.dumps(signature): return
    with np.load(bp) as z: u=z['basis'].astype(np.float64)
    with np.load(cp) as z:
        counts=z['absolute_count']
        np.testing.assert_array_equal(z['weights'],WEIGHTS)
    np.testing.assert_allclose(u.T@u,np.eye(25),atol=2e-6)
    old=json.loads((root/'cfg_weight_low_ris_full_image_magnitude_50classes'/f'class_{c:03d}.json').read_text())['rows']
    lengths=np.abs(u).sum(axis=0)
    blocks=[]
    for wi,path in enumerate(paths):
        images=np.load(path,mmap_mode='r')
        assert images.shape==(10000,3,64,64)
        n=pixels=0; den=0.; signed=np.zeros(9)
        checked=False
        for start in range(0,len(images),args.batch_size):
            end=min(start+args.batch_size,len(images))
            original=np.asarray(images[start:end],dtype=np.float32)
            count=(np.abs(original)>.95).all(axis=1).sum(axis=(1,2))
            np.testing.assert_array_equal(count,counts[wi,start:end])
            keep=count<.05*4096
            if not keep.any(): continue
            x=original[keep].reshape(-1,12288).astype(np.float64)
            assert np.isfinite(x).all()
            a=x@u
            b=np.abs(a)*lengths
            denominator=np.abs(x).sum(axis=1)
            numer=a[:,:9]*(np.sign(x)@u[:,:9])
            if not checked:
                explicit=np.abs(a[:,0,None]*u[:,0]).sum(axis=1)
                np.testing.assert_allclose(b[:,0],explicit,rtol=1e-12,atol=1e-8)
                checked=True
            n+=int(keep.sum()); pixels+=int(count[keep].sum())
            den+=denominator.sum(); signed+=numer.sum(axis=0)
            blocks.append(dict(class_idx=np.full(len(x),c,np.int16),weight_index=np.full(len(x),wi,np.uint8),
                               sample_index=(start+np.flatnonzero(keep)).astype(np.int16),
                               ris_count=count[keep].astype(np.uint16),unsigned=b,denominator=denominator))
        previous=next(r for r in old if r['weight']==WEIGHTS[wi])
        assert n==previous['n_samples'] and pixels==previous['n_ris_pixels']
        np.testing.assert_allclose([den,signed[0],signed[1:].sum()],
                                   [previous['total_absolute_magnitude'],previous['u1_signed_magnitude'],previous['u2_u9_signed_magnitude']],rtol=1e-10,atol=1e-7)
        assert n+int((counts[wi]>=np.ceil(.05*4096)).sum())==10000
    result={k:np.concatenate([b[k] for b in blocks]) for k in blocks[0]}
    target.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(target,schema=1,signature=json.dumps(signature),**result)


def statistics(mag):
    _,counts,neff,_=describe(mag)
    total=mag.sum(axis=1)
    pmax=np.divide(mag.max(axis=1),total,out=np.full_like(total,np.nan),where=total>0)
    return dict(neff=neff,top1_share=pmax,**{f'k{round(q*100)}':counts[:,i] for i,q in enumerate(Q)})


def load(classes,root,retained):
    low=[]; high=[]
    for c in classes:
        with np.load(root/STEM/f'class_{c:03d}.npz') as z:
            l={k:z[k] for k in ('class_idx','sample_index','weight_index','ris_count')}
            l.update(statistics(z['unsigned']))
        with np.load(root/RIS_CACHE/f'class_{c:03d}.npz') as z:
            h={k:z[k] for k in ('class_idx','sample_index','weight_index','ris_count','category')}
            r=z['unsigned']
        with np.load(root/REGION_CACHE/f'class_{c:03d}.npz') as z:
            np.testing.assert_array_equal(h['sample_index'],z['sample_index'])
            np.testing.assert_array_equal(h['weight_index'],z['weight_index'])
            n=z['nonris_unsigned']
        for region,mag in [('ris',r),('nonris',n),('full',r+n)]:
            h.update({f'{region}_{k}':v for k,v in statistics(mag).items()})
        for wi in range(5):
            li=l['sample_index'][l['weight_index']==wi]
            hi=h['sample_index'][h['weight_index']==wi]
            np.testing.assert_array_equal(np.sort(np.concatenate([li,hi])),np.arange(10000))
        low.append(l); high.append(h)
    low={k:np.concatenate([b[k] for b in low]) for k in low[0]}
    high={k:np.concatenate([b[k] for b in high]) for k in high[0]}
    for d in (low,high): d['retained']=np.isin(d['class_idx'],retained)
    assert (low['ris_count']<.05*4096).all()
    assert (high['ris_count']>=np.ceil(.05*4096)).all()
    return low,high


def row_stats(values,common):
    v=values[np.isfinite(values)]
    qs=np.quantile(v,[.1,.25,.5,.75,.9]) if len(v) else np.full(5,np.nan)
    return dict(**common,n_defined=len(v),mean=float(v.mean()) if len(v) else np.nan,
                std=float(v.std()) if len(v) else np.nan,
                **dict(zip(('p10','p25','median','p75','p90'),qs)))


def summarize(low,high,root):
    metrics=['neff','top1_share',*[f'k{round(q*100)}' for q in Q]]
    rows=[]
    for filtered,name in [(False,'all_50'),(True,'retained_40')]:
        for wi,w in enumerate(WEIGHTS):
            lk=low['weight_index']==wi
            if filtered: lk&=low['retained']
            for metric in metrics:
                common=dict(class_set=name,cohort='low_ris_lt5',category='all_colors',ris_min_coverage=0.,weight=w,
                            region='full',metric=metric,n_samples=int(lk.sum()))
                rows.append(row_stats(low[metric][lk],common))
            for ci,category in [(-1,'all_colors'),*enumerate(CATEGORIES)]:
                for t in RIS_COVERAGE_THRESHOLDS:
                    hk=(high['weight_index']==wi)&(high['ris_count']>=np.ceil(t*4096))
                    if ci>=0: hk&=high['category']==ci
                    if filtered: hk&=high['retained']
                    for region in ('ris','nonris','full'):
                        for metric in metrics:
                            common=dict(class_set=name,cohort='high_ris',category=category,ris_min_coverage=t,weight=w,
                                        region=region,metric=metric,n_samples=int(hk.sum()))
                            rows.append(row_stats(high[f'{region}_{metric}'][hk],common))
    table=pd.DataFrame(rows)
    # Check means of Kq as well as region concentration quantiles against existing measurements.
    old=pd.read_csv(root/'tables/ris_nonris_concentration_coverage_sweep_counts.csv')
    for r in table[(table.cohort=='high_ris')&table.region.isin(['ris','nonris'])&(table.category!='all_colors')&(table.metric=='k80')].itertuples():
        reference=old[(old.class_set==r.class_set)&(old.category==r.category)&(old.weight==r.weight)&(old.ris_min_coverage==r.ris_min_coverage)&(old.region==r.region)&(old.coverage==.8)]
        if reference.empty:
            # The prior coverage summary omits cohorts with no defined measurements.
            assert r.n_defined==0
            continue
        z=reference.iloc[0]
        np.testing.assert_allclose([r.mean,r.median],[z['mean'],z['median']],atol=1e-12)
    contrasts=[]
    for r in table[table.cohort=='high_ris'].itertuples():
        ref=table[(table.cohort=='low_ris_lt5')&(table.class_set==r.class_set)&(table.weight==r.weight)&(table.metric==r.metric)].iloc[0]
        contrasts.append(dict(class_set=r.class_set,category=r.category,ris_min_coverage=r.ris_min_coverage,weight=r.weight,
                              region=r.region,metric=r.metric,n_high=r.n_defined,n_low=int(ref.n_defined),
                              high_mean=r.mean,low_full_mean=ref['mean'],low_minus_high_mean=ref['mean']-r.mean))
    contrasts=pd.DataFrame(contrasts)
    table.to_csv(root/'tables'/f'{STEM}_summary.csv',index=False)
    contrasts.to_csv(root/'tables'/f'{STEM}_contrasts.csv',index=False)
    return table,contrasts


def plot(table,root,category):
    specs=[('high_ris','ris','#2864b0','RIS area of high-RIS images','-'),
           ('high_ris','nonris','#d17a2b','Non-RIS area of high-RIS images','-'),
           ('high_ris','full','#8b6baf','Whole high-RIS image',':'),
           ('low_ris_lt5','full','#222222','Whole low-RIS image (<5%)','--')]
    titles={'both_black_white':'Both black and white','one_color_dominant':'One-color-dominant','all_colors':'All color compositions'}
    for metric,label in [('neff','Mean effective mode count'),('k80','Mean modes needed for 80%')]:
        fig,axes=plt.subplots(2,3,figsize=(15,8),sharex=True,sharey=True)
        relevant=table[(table.metric==metric)&((table.category.isin(['both_black_white','one_color_dominant','all_colors'])))]
        lower=max(1,np.floor(relevant['mean'].min())-1); upper=np.ceil(relevant['mean'].max())+1
        for ri,name in enumerate(('all_50','retained_40')):
            for ti,t in enumerate(RIS_COVERAGE_THRESHOLDS):
                ax=axes[ri,ti]
                for cohort,region,color,legend,style in specs:
                    keep=(table.class_set==name)&(table.metric==metric)&(table.cohort==cohort)&(table.region==region)
                    if cohort=='high_ris': keep&=(table.category==category)&(table.ris_min_coverage==t)
                    sub=table[keep].sort_values('weight')
                    assert len(sub)==5
                    ax.plot(sub.weight,sub['mean'],color=color,ls=style,lw=2,marker='o',ms=4,label=legend)
                title='All 50 classes' if ri==0 else 'Retained 40 classes'
                ax.set_title(f'{title}  |  high-RIS cohort ≥{t:.0%}',fontsize=12)
                ax.set_xticks(WEIGHTS); ax.set_ylim(lower,upper)
                ax.grid(alpha=.16); ax.spines[['top','right']].set_visible(False)
                if ti==0: ax.set_ylabel(label+'\n(lower = more concentrated)',fontsize=10)
                if ri==1: ax.set_xlabel('CFG weight')
        fig.suptitle(f'Low-RIS whole images as a concentration reference\n{titles[category]}',fontsize=19,y=.99)
        fig.text(.5,.889,'Low-RIS reference: all images with RIS area <5%, all colors pooled, every pixel included. Same reference repeated across columns.',ha='center',fontsize=10)
        fig.legend(*axes[0,0].get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,.035),ncol=2,frameon=False,fontsize=10)
        fig.text(.5,.01,'Arithmetic mean of per-image concentration within u1–u25. Low- and high-RIS are different sample cohorts; these are not paired differences.',ha='center',fontsize=9)
        fig.tight_layout(rect=(0,.12,1,.85),h_pad=2)
        for ext in ('png','pdf'):
            fig.savefig(root/'figures'/f'{STEM}_{category}_{metric}.{ext}',dpi=190,bbox_inches='tight')
        plt.close(fig)


def report(table,contrasts,args):
    root=args.results_root
    lines=['# Low-RIS whole-image concentration reference','',
           'Low cohort: RIS area strictly <5% (0–204 of 4096 pixels). All low-RIS samples, including zero-RIS samples and all color compositions, are pooled. The complete image is measured; low-RIS images are never split into RIS and non-RIS measurement regions. The same low-RIS reference is used for all high-RIS thresholds and both high-RIS color categories at a given CFG weight/class set.',
           'High cohorts: original RIS area >=5%, >=10%, >=20%, with original black/white composition categories. Compute RIS-region, non-RIS-region and whole-image concentration. The additional whole-high-RIS measure enables full-image versus full-image comparisons. Its component magnitudes are exactly the sum of cached RIS and non-RIS component magnitudes, before normalization.',
           'Concentration remains N_eff=1/sum_i p_i^2, p_i=b_i/sum_{j<=25}b_j, with b_i=sum_region |a_i*u_i| and unchanged a_i=x^T u_i from the full raw image. Kq is the fewest descending mode shares reaching q; targets are the same 10–99% sweep. No image, coefficient, mask, eigenvector, or threshold is optimized. No centering or clipping is introduced. Candidate scope is still u1–u25; neither N_eff nor Kq is actual region explained magnitude.',
           'All 50 classes and the same previously determined 40 retained classes are reported at all five weights. Means are arithmetic means over individual images, not ratios of pooled magnitudes and not equal-class means. Quantiles and standard deviations across images are supplied separately. Zero-total-component regions remain undefined, with n_defined provided.',
           'Contrasts are mean(low-RIS full image) minus mean(high-RIS region/full image). For N_eff and Kq, positive means the high-RIS group is more concentrated on average. Low- and high-RIS samples differ, so this is a descriptive BETWEEN-COHORT comparison, not a paired within-image difference or causal effect. For top1_share the direction is reversed: a larger share means more concentration.',
           'Interpretation of prior paired threshold plots: +0.4 at q=80% means non-RIS needs an average 0.4 additional modes to reach the same component-magnitude coverage, not 40% greater concentration. At very low q both regions often need one mode, while near full coverage both need most modes; shrinking end-point differences need not define a special eigenmode boundary.',
           'Validation: all raw low-RIS masks match reference counts; low and high sample indices exactly partition all 10,000 images for each class and weight; independent prior low-RIS per-class counts, RIS pixel counts, actual full-image L1 and signed u1/u2–u9 attributions are reproduced. Explicit full-image component L1 is checked per class/weight. High-cohort K80 means/medians reproduce the preceding measurements. Existing coverage minimality and normalized-share checks are reused.', '',
           '## CFG=2, high-RIS threshold >=10%: arithmetic means','',
           '| Class set | Images / area | N | Mean N_eff | Mean K80 |',
           '|---|---|---:|---:|---:|']
    for name in ('all_50','retained_40'):
        items=[('low_ris_lt5','all_colors','full',0.),*[( 'high_ris',cat,reg,.1) for cat in ('both_black_white','one_color_dominant','all_colors') for reg in ('ris','nonris','full')]]
        for cohort,cat,reg,t in items:
            sub=table[(table.class_set==name)&(table.cohort==cohort)&(table.category==cat)&(table.region==reg)&(table.weight==2)&(table.ris_min_coverage==t)].set_index('metric')
            r=sub.loc['neff']; k=sub.loc['k80']
            lines.append(f'| {name} | {cohort}: {cat} / {reg} | {int(r.n_defined):,} | {r["mean"]:.3f} | {k["mean"]:.3f} |')
    lines+=['','## Figures','']
    for cat in ('both_black_white','one_color_dominant','all_colors'):
        lines.append(f'- {cat}: [mean effective count](../figures/{STEM}_{cat}_neff.png), [mean K80](../figures/{STEM}_{cat}_k80.png)')
    (root/'tables'/f'{STEM}.md').write_text('\n'.join(lines)+'\n')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root',type=Path,default=DEFAULT_DATA_ROOT)
    p.add_argument('--results-root',type=Path,default=DEFAULT_RESULTS_ROOT)
    p.add_argument('--batch-size',type=int,default=256)
    p.add_argument('--overwrite',action='store_true')
    args=p.parse_args()
    manifest=json.loads((args.results_root/REGION_CACHE/'manifest.json').read_text())
    classes=sorted(manifest['retained_class_ids']+manifest['excluded_class_ids'])
    start=time.monotonic()
    for j,c in enumerate(classes):
        measure(c,args)
        print(f'[{j+1}/50] class {c}; elapsed {time.monotonic()-start:.1f}s',flush=True)
    low,high=load(classes,args.results_root,manifest['retained_class_ids'])
    print(f'Loaded {len(low["class_idx"]):,} low-RIS and {len(high["class_idx"]):,} high-RIS observations.',flush=True)
    table,contrasts=summarize(low,high,args.results_root)
    for cat in ('both_black_white','one_color_dominant','all_colors'): plot(table,args.results_root,cat)
    report(table,contrasts,args)
    print('Done: low-RIS whole-image reference measured; validation passed.',flush=True)


if __name__=='__main__':
    main()

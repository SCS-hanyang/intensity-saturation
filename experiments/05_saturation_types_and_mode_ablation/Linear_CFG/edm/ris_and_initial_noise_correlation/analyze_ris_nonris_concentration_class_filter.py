#!/usr/bin/env python3
"""Paired RIS/non-RIS concentration, with a class filter fixed from raw w=1 means."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from analyze_sample_ris_concentration import STEM as RIS_CACHE, CATEGORIES
from analyze_cfg_weight_ris_magnitude import source_signature
from analyze_cfg_weight_signed_ris_balance import DEFAULT_DATA_ROOT, DEFAULT_RESULTS_ROOT, WEIGHTS, RIS_COVERAGE_THRESHOLDS
from plot_sample_ris_concentration_effective_modes import concentration

STEM='ris_nonris_concentration_class_filter'


def measure(c,args):
    root=args.results_root
    bp=root/'cache'/f'class_{c:03d}_top25.npz'
    rp=root/RIS_CACHE/f'class_{c:03d}.npz'
    paths=[args.data_root/f'class_{c}/cfg_samples/cfg/w{w:g}/final.npy' for w in WEIGHTS]
    signature=source_signature([bp,rp,*paths])
    target=root/STEM/f'class_{c:03d}.npz'
    if target.exists() and not args.overwrite:
        with np.load(target) as z:
            if int(z['schema'])==1 and str(z['signature'])==json.dumps(signature):
                return
    with np.load(bp) as z: u=z['basis'].astype(np.float64)
    with np.load(rp) as z:
        prior={k:z[k] for k in ('sample_index','weight_index','category','ris_count','unsigned','denominator')}
        prior_sources=json.loads(str(z['signature']))
    # Verify the prior RIS measurements still refer to the current image/basis files.
    current=source_signature([bp,*paths])
    assert [prior_sources[0],*prior_sources[2:]]==current
    np.testing.assert_allclose(u.T@u,np.eye(25),atol=2e-6)
    absolute_u=np.abs(u)
    nonris_unsigned=np.empty_like(prior['unsigned'])
    nonris_denominator=np.empty_like(prior['denominator'])
    image_means=[]
    for wi,path in enumerate(paths):
        images=np.load(path,mmap_mode='r')
        assert images.shape==(10000,3,64,64)
        for start in range(0,len(images),args.batch_size):
            end=min(start+args.batch_size,len(images))
            original=np.asarray(images[start:end],dtype=np.float32)
            if wi==0:
                # Class mean is over ALL w1 images and ALL RGB pixels, before any RIS selection.
                image_means.append(original.mean(axis=(1,2,3),dtype=np.float64))
            ids=np.flatnonzero((prior['weight_index']==wi)&(prior['sample_index']>=start)&(prior['sample_index']<end))
            if len(ids)==0: continue
            selected=original[prior['sample_index'][ids]-start]
            spatial=(np.abs(selected)>.95).all(axis=1)
            np.testing.assert_array_equal(spatial.sum(axis=(1,2)),prior['ris_count'][ids])
            x=selected.reshape(-1,12288).astype(np.float64)
            assert np.isfinite(x).all()
            mask=np.broadcast_to(spatial[:,None],(len(x),3,64,64)).reshape(-1,12288)
            a=x@u
            b=np.abs(a)*((~mask).astype(np.float64)@absolute_u)
            denominator=(np.abs(x)*(~mask)).sum(axis=1)
            assert (b>=0).all()
            # Full-image component L1 is the sum of disjoint RIS and non-RIS component L1.
            np.testing.assert_allclose(b+prior['unsigned'][ids],np.abs(a)*absolute_u.sum(axis=0),rtol=1e-10,atol=1e-8)
            np.testing.assert_allclose(denominator+prior['denominator'][ids],np.abs(x).sum(axis=1),rtol=1e-12,atol=1e-8)
            nonris_unsigned[ids]=b
            nonris_denominator[ids]=denominator
    # Compare individual-mode non-RIS totals to the independent pre-existing calculation.
    old=json.loads((root/'cfg_weight_nonris_composition_magnitude_50classes'/f'class_{c:03d}.json').read_text())
    for row in old['rows']:
        keep=(prior['weight_index']==WEIGHTS.index(row['weight']))&(prior['category']==CATEGORIES.index(row['category']))&(prior['ris_count']>=np.ceil(row['ris_min_coverage']*4096))
        assert keep.sum()==row['n_ris_samples']
        np.testing.assert_allclose(nonris_denominator[keep].sum(),row['total_absolute_magnitude'],rtol=1e-10,atol=1e-7)
        np.testing.assert_allclose(nonris_unsigned[keep,:10].sum(axis=0),[row[f'u{i}_unsigned_magnitude'] for i in range(1,11)],rtol=1e-10,atol=1e-7)
    means=np.concatenate(image_means)
    assert means.shape==(10000,) and np.isfinite(means).all()
    target.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(target,schema=1,signature=json.dumps(signature),class_idx=c,w1_image_means=means,
                        nonris_unsigned=nonris_unsigned,nonris_denominator=nonris_denominator,
                        sample_index=prior['sample_index'],weight_index=prior['weight_index'])


def assemble(classes,root):
    blocks=[]; scores=[]
    for c in classes:
        with np.load(root/RIS_CACHE/f'class_{c:03d}.npz') as z:
            block={k:z[k] for k in ('class_idx','sample_index','weight_index','category','ris_count')}
            ris=z['unsigned']
        with np.load(root/STEM/f'class_{c:03d}.npz') as z:
            np.testing.assert_array_equal(block['sample_index'],z['sample_index'])
            np.testing.assert_array_equal(block['weight_index'],z['weight_index'])
            nonris=z['nonris_unsigned']
            mu=float(z['w1_image_means'].mean())
            distance=min(abs(mu-1),abs(mu+1))
            scores.append(dict(class_idx=c,w1_class_mean=mu,distance_to_nearest_endpoint=distance,n_w1_images=10000))
        for scope,index in [('u1_u25',slice(None)),('u2_u9',slice(1,9))]:
            for region,mag in [('ris',ris),('nonris',nonris)]:
                neff,n80,cum=concentration(mag[:,index])
                valid=np.isfinite(neff)
                assert np.all((neff[valid]>=1-1e-10)&(neff[valid]<=mag[:,index].shape[1]+1e-10))
                np.testing.assert_allclose(cum[valid,-1],1,atol=1e-12)
                block[f'{scope}_{region}_neff']=neff
                block[f'{scope}_{region}_n80']=n80
        blocks.append(block)
    scores=pd.DataFrame(scores).sort_values(['distance_to_nearest_endpoint','class_idx']).reset_index(drop=True)
    scores['endpoint_rank']=np.arange(1,len(scores)+1)
    scores['excluded']=scores.endpoint_rank<=len(classes)//5
    assert len(classes)==50 and scores.excluded.sum()==10
    scores.to_csv(root/'tables'/f'{STEM}_class_scores.csv',index=False)
    d={k:np.concatenate([b[k] for b in blocks]) for k in blocks[0]}
    d['retained']=~np.isin(d['class_idx'],scores.loc[scores.excluded,'class_idx'])
    return d,scores


def iter_cohorts(d):
    for filtered,set_name in [(False,'all_50'),(True,'retained_40')]:
        for ci,category in enumerate(CATEGORIES):
            for ti,t in enumerate(RIS_COVERAGE_THRESHOLDS):
                for wi,w in enumerate(WEIGHTS):
                    keep=(d['category']==ci)&(d['weight_index']==wi)&(d['ris_count']>=np.ceil(t*4096))
                    if filtered: keep&=d['retained']
                    yield filtered,set_name,ci,category,ti,t,wi,w,keep


def summarize(d,root):
    rows=[]; paired=[]
    for filtered,set_name,ci,category,ti,t,wi,w,keep in iter_cohorts(d):
        common=dict(class_set=set_name,category=category,ris_min_coverage=t,weight=w,n_samples=int(keep.sum()))
        for scope in ('u1_u25','u2_u9'):
            for region in ('ris','nonris'):
                for metric in ('neff','n80'):
                    v=d[f'{scope}_{region}_{metric}'][keep]; v=v[np.isfinite(v)]
                    qs=np.quantile(v,[.1,.25,.5,.75,.9]) if len(v) else np.full(5,np.nan)
                    rows.append(dict(**common,scope=scope,region=region,metric=metric,n_defined=len(v),
                                     **dict(zip(('p10','p25','median','p75','p90'),qs))))
            r=d[f'{scope}_ris_neff'][keep]; n=d[f'{scope}_nonris_neff'][keep]
            valid=np.isfinite(r)&np.isfinite(n)
            delta=n[valid]-r[valid]
            qs=np.quantile(delta,[.1,.25,.5,.75,.9]) if len(delta) else np.full(5,np.nan)
            paired.append(dict(**common,scope=scope,n_paired=int(valid.sum()),
                               fraction_ris_more_concentrated=float((delta>0).mean()) if len(delta) else np.nan,
                               **dict(zip(('delta_p10','delta_p25','delta_median','delta_p75','delta_p90'),qs))))
    table=pd.DataFrame(rows); pairs=pd.DataFrame(paired)
    # RIS-side results for all 50 classes must remain unchanged.
    previous=pd.read_csv(root/'tables/sample_ris_effective_modes_50classes.csv')
    for r in table[(table.class_set=='all_50')&(table.region=='ris')].itertuples():
        old=previous[(previous.category==r.category)&(previous.weight==r.weight)&(previous.ris_min_coverage==r.ris_min_coverage)&(previous.scope==r.scope)&(previous.metric==r.metric)].iloc[0]
        assert r.n_samples==old.n_samples
        np.testing.assert_allclose([r.p10,r.median,r.p90],[old.p10,old['median'],old.p90],atol=1e-12)
    table.to_csv(root/'tables'/f'{STEM}_summary.csv',index=False)
    pairs.to_csv(root/'tables'/f'{STEM}_paired.csv',index=False)
    return table,pairs


def plot(d,root,category_index):
    colors={'ris':'#2864b0','nonris':'#d17a2b'}
    bins=np.linspace(1,25,49)
    histograms={}; maximum=0
    for filtered,name,ci,category,ti,t,wi,w,keep in iter_cohorts(d):
        if ci!=category_index: continue
        for region in colors:
            v=d[f'u1_u25_{region}_neff'][keep]; v=v[np.isfinite(v)]
            h,_=np.histogram(v,bins)
            assert h.sum()==len(v)
            h=h/len(v)
            maximum=max(maximum,h.max())
            histograms[filtered,ti,wi,region]=(h,np.quantile(v,[.1,.5,.9]))
    fig,axes=plt.subplots(2,3,figsize=(15.3,9),sharex=True,sharey=True)
    for filtered in (False,True):
        for ti,t in enumerate(RIS_COVERAGE_THRESHOLDS):
            ax=axes[int(filtered),ti]
            ax.axvspan(1,2,color='#dce7d9',alpha=.6)
            for wi,w in enumerate(WEIGHTS):
                base=4-wi
                for region,direction in [('ris',1),('nonris',-1)]:
                    h,q=histograms[filtered,ti,wi,region]
                    ax.stairs(base+direction*h/maximum*.36,bins,baseline=base,fill=True,
                              color=colors[region],alpha=.57,lw=.5)
                    y=base+direction*.045
                    ax.plot(q[[0,2]],[y,y],color=colors[region],lw=1.2)
                    ax.scatter(q[1],y,s=20,facecolor='white',edgecolor=colors[region],lw=1.3,zorder=5)
                    ax.text(24.6,base+direction*.21,f'{q[1]:.1f}',color=colors[region],fontsize=9,ha='right',va='center')
            name='Retained 40 classes' if filtered else 'All 50 classes'
            ax.set_title(f'{name}  |  RIS ≥ {t:.0%}',fontsize=12,pad=12)
            ax.set_xlim(1,25); ax.set_ylim(-.48,4.48)
            ax.set_xticks([1,2,5,10,15,20,25])
            ax.set_yticks(range(5),[f'{w:g}' for w in reversed(WEIGHTS)])
            ax.spines[['top','right','left']].set_visible(False)
            ax.tick_params(axis='y',length=0); ax.tick_params(labelsize=9)
            ax.grid(axis='x',alpha=.12)
            if filtered: ax.set_xlabel('Effective number of modes  (lower = more concentrated)',fontsize=10)
            if ti==0: ax.set_ylabel('CFG weight',fontsize=11)
    category=('Both black and white','One-color-dominant')[category_index]
    fig.suptitle(f'RIS vs non-RIS concentration in the same images\n{category}',fontsize=19,y=.985)
    fig.text(.5,.885,'Class filtering: remove 10 classes whose raw w=1 class mean is closest to −1 or +1; keep this set fixed across weights.',ha='center',fontsize=10)
    fig.text(.5,.856,'1 = all measured component magnitude in one mode; 25 = uniform across u1–u25. This is not total RIS explained magnitude.',ha='center',fontsize=10)
    handles=[Line2D([],[],color=colors['ris'],lw=6,label='RIS region (above baseline)'),Line2D([],[],color=colors['nonris'],lw=6,label='Non-RIS region (below baseline)')]
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,.046),ncol=2,frameon=False,fontsize=11)
    fig.text(.5,.026,'Dots / right-hand numbers: medians. Thin lines: 10–90% of samples. Histograms share one scale and retain all tails.',ha='center',fontsize=10)
    fig.text(.5,.006,'Non-RIS is the spatial complement of RIS in each selected image. Both regions use their own u1–u25 absolute component-magnitude shares.',ha='center',fontsize=9,color='#555555')
    fig.subplots_adjust(left=.06,right=.985,top=.795,bottom=.15,hspace=.31,wspace=.13)
    for ext in ('png','pdf'):
        fig.savefig(root/'figures'/f'{STEM}_{CATEGORIES[category_index]}.{ext}',dpi=200,bbox_inches='tight')
    plt.close(fig)


def report(table,pairs,scores,args):
    root=args.results_root
    excluded=scores.loc[scores.excluded,'class_idx'].astype(int).tolist()
    manifest=dict(excluded_class_ids=excluded,retained_class_ids=sorted(scores.loc[~scores.excluded,'class_idx'].astype(int).tolist()),
                  class_score='mu_c = mean of all raw w1 images, RGB channels and pixels; distance = min(abs(mu_c-1),abs(mu_c+1)); remove smallest 10 distances; ties broken by class id',
                  weights=list(WEIGHTS),ris_thresholds=list(RIS_COVERAGE_THRESHOLDS),candidate_modes='u1-u25',
                  source_data_root=str(args.data_root),no_smoothing_or_subsampling=True)
    (root/STEM/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    lines=['# RIS vs non-RIS concentration with a w1 class filter','',
           'Class filter: for each of the original 50 classes, compute the scalar mean mu_c over ALL 10,000 raw w1 generated images, all RGB channels, and all pixels. Rank min(|mu_c-1|, |mu_c+1|) ascending and remove exactly 10 classes (20%); tie-break by class ID. This uses the absolute endpoint distance of the class-wide signed mean, NOT the mean absolute image brightness. Classes containing a mix of dark and bright images can cancel in this mean. Class membership is fixed before examining concentration and applied unchanged to all five weights. Raw values are not clipped.',
           f'Excluded class IDs (closest endpoint first): {excluded}. The complete ranking, raw means and distances are in the class_scores CSV.',
           'Each threshold selects the original image cohort by RIS area >=5%, >=10%, or >=20%. These are overlapping cohorts, not different pixel cutoffs. Spatial RIS pixels satisfy all RGB |x|>0.95; non-RIS is the exact complement in the SAME image. Image color category is unchanged. Region comparisons do not substitute low-RIS images for non-RIS pixels.',
           'For either region R: b_i(R)=sum_R |a_i*u_i|, a_i=x^T u_i on the same full raw image; p_i(R)=b_i(R)/sum_{j=1..25}b_j(R); N_eff(R)=1/sum_i p_i(R)^2. N_eff=1 means one measured component has all the measured component L1 mass. It does NOT mean 100% of actual region magnitude is explained: unmeasured modes and cancellation are outside this index. N_eff=m is the concentration of m equal modes, not a count of nonzero modes. N80 is the smallest sample-specific number of largest modes that reaches 80% of this same component-magnitude sum.',
           'Every sample has equal weight. Empty regions or zero total component mass have undefined concentration, retained as NaN with n_defined reported. Paired differences use samples with both metrics defined. Delta=N_eff(non-RIS)-N_eff(RIS); positive delta means RIS is more concentrated. The main plots use all valid region measurements. Filtered and unfiltered plots use the same axis, bins and histogram scale.',
           'Validation: sample indices and weight indices align exactly with the preceding RIS cache; masks reproduce RIS counts; all 25 RIS+non-RIS component L1 values recover full-image component L1 for every selected image; RIS+non-RIS actual L1 recovers full-image L1. All independent prior per-class non-RIS cohorts reproduce counts, actual L1 and all ten stored unsigned mode totals. All 50-class RIS-side concentration quantiles reproduce the preceding analysis. All histogram samples are accounted for without clipping or subsampling.', '',
           '| Set | Category | RIS ≥ | CFG | N | RIS median N_eff | Non-RIS median N_eff | Paired median delta | RIS more concentrated (samples) |',
           '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in pairs[(pairs.scope=='u1_u25')&(pairs.category!='no_pure_black_white')].itertuples():
        sub=table[(table.class_set==r.class_set)&(table.category==r.category)&(table.ris_min_coverage==r.ris_min_coverage)&(table.weight==r.weight)&(table.scope=='u1_u25')&(table.metric=='neff')].set_index('region')
        lines.append(f'| {r.class_set} | {r.category} | {r.ris_min_coverage:.0%} | {r.weight:g} | {r.n_samples:,} | {sub.loc["ris","median"]:.2f} | {sub.loc["nonris","median"]:.2f} | {r.delta_median:.2f} | {r.fraction_ris_more_concentrated:.1%} |')
    (root/'tables'/f'{STEM}.md').write_text('\n'.join(lines)+'\n')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root',type=Path,default=DEFAULT_DATA_ROOT)
    p.add_argument('--results-root',type=Path,default=DEFAULT_RESULTS_ROOT)
    p.add_argument('--batch-size',type=int,default=256)
    p.add_argument('--overwrite',action='store_true')
    args=p.parse_args()
    classes=json.loads((args.results_root/'cfg_weight_ris_composition_grouped_magnitude_50classes_manifest.json').read_text())['class_ids']
    start=time.monotonic()
    for j,c in enumerate(classes):
        measure(c,args)
        print(f'[{j+1}/50] class {c}; elapsed {time.monotonic()-start:.1f}s',flush=True)
    d,scores=assemble(classes,args.results_root)
    table,pairs=summarize(d,args.results_root)
    for ci in (0,1): plot(d,args.results_root,ci)
    report(table,pairs,scores,args)
    print('Excluded classes:',scores.loc[scores.excluded,'class_idx'].tolist(),flush=True)
    print('Done; all reference and region-complement checks passed.',flush=True)


if __name__=='__main__':
    main()

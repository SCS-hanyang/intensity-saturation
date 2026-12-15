#!/usr/bin/env python3
"""Fixed u1–u25 signed attribution to actual regional magnitude, without rank sorting."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from analyze_cfg_weight_signed_ris_balance import DEFAULT_DATA_ROOT,DEFAULT_RESULTS_ROOT,WEIGHTS,RIS_COVERAGE_THRESHOLDS
from analyze_cfg_weight_ris_magnitude import source_signature
from analyze_sample_ris_concentration import STEM as RIS_CACHE,CATEGORIES
from analyze_ris_nonris_concentration_class_filter import STEM as REGION_CACHE
from analyze_low_ris_concentration_baseline import STEM as LOW_CACHE

STEM='fixed_u1_u25_region_magnitude'
MODES=[f'u{i}' for i in range(1,26)]
CAT_NAMES={'all_colors':'All RIS samples','one_color_dominant':'One-color-dominant','both_black_white':'Both black and white'}
FIGURE_EXPERIMENTS={
    'fixed_weight_comparison':'01_fixed_modes_compare_weights',
    'ranked_weight_comparison':'02_ranked_modes_compare_weights',
    'fixed_same_weight':'03_fixed_modes_compare_regions',
    'ranked_same_weight':'04_ranked_modes_compare_regions',
    'rank_identity':'05_rank_identity',
}


def figure_relative_path(filename):
    if filename.startswith(STEM+'_'):
        view='fixed_weight_comparison'
    else:
        view=next(v for v in FIGURE_EXPERIMENTS if filename.startswith('top10_eigenmode_region_attribution_'+v+'_'))
    category=next(c for c in CAT_NAMES if '_'+c+'_' in filename)
    class_set=next(s for s in ('all_50','retained_40') if '_'+s in filename)
    return Path('figures')/'eigenmode_region_attribution'/FIGURE_EXPERIMENTS[view]/class_set/category/filename


def full_signed(c,args):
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
    signed=np.empty((5,10000,25),np.float64)
    denominator=np.empty((5,10000),np.float64)
    for wi,path in enumerate(paths):
        images=np.load(path,mmap_mode='r')
        assert images.shape==(10000,3,64,64)
        for start in range(0,len(images),args.batch_size):
            end=min(start+args.batch_size,len(images))
            original=np.asarray(images[start:end],dtype=np.float32)
            mask=(np.abs(original)>.95).all(axis=1)
            np.testing.assert_array_equal(mask.sum(axis=(1,2)),counts[wi,start:end])
            x=original.reshape(-1,12288).astype(np.float64)
            assert np.isfinite(x).all()
            a=x@u
            s=a*(np.sign(x)@u)
            d=np.abs(x).sum(axis=1)
            if start==0:
                residual=x-a@u.T
                np.testing.assert_allclose(s.sum(axis=1)+(np.sign(x)*residual).sum(axis=1),d,rtol=1e-10,atol=1e-8)
            signed[wi,start:end]=s; denominator[wi,start:end]=d
    target.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(target,schema=1,signature=json.dumps(signature),full_signed=signed,full_denominator=denominator)


def stat(s,d,metadata):
    valid=d>0
    assert np.isfinite(s).all() and np.isfinite(d).all() and (d>=0).all()
    if (~valid).any(): np.testing.assert_allclose(s[~valid],0,atol=1e-8)
    ratios=s[valid]/d[valid,None]
    row=dict(**metadata,n_samples=len(d),n_defined=int(valid.sum()),total_magnitude=float(d.sum()))
    for i,mode in enumerate(MODES):
        row[mode+'_signed_sum']=float(s[:,i].sum())
        row[mode+'_ratio_sum']=float(ratios[:,i].sum())
    return row


def class_rows(c,args):
    root=args.results_root
    with np.load(root/STEM/f'class_{c:03d}.npz') as z:
        full=z['full_signed']; dfull=z['full_denominator']
    with np.load(root/RIS_CACHE/f'class_{c:03d}.npz') as z:
        hi={k:z[k] for k in ('sample_index','weight_index','ris_count','category','signed','denominator')}
    with np.load(root/REGION_CACHE/f'class_{c:03d}.npz') as z:
        np.testing.assert_array_equal(hi['sample_index'],z['sample_index'])
        np.testing.assert_array_equal(hi['weight_index'],z['weight_index'])
        non_d=z['nonris_denominator']
    with np.load(root/LOW_CACHE/f'class_{c:03d}.npz') as z:
        lo={k:z[k] for k in ('sample_index','weight_index','ris_count','denominator')}
    non=full[hi['weight_index'],hi['sample_index']]-hi['signed']
    np.testing.assert_allclose(dfull[hi['weight_index'],hi['sample_index']],hi['denominator']+non_d,rtol=1e-12,atol=1e-8)
    np.testing.assert_allclose(dfull[lo['weight_index'],lo['sample_index']],lo['denominator'],rtol=1e-12,atol=1e-8)
    refs={region:json.loads((root/cache/f'class_{c:03d}.json').read_text())['rows'] for region,cache in
          [('ris','cfg_weight_ris_composition_grouped_magnitude'),('nonris','cfg_weight_nonris_composition_magnitude_50classes')]}
    low_ref=json.loads((root/'cfg_weight_low_ris_full_image_magnitude_50classes'/f'class_{c:03d}.json').read_text())['rows']
    rows=[]
    for wi,w in enumerate(WEIGHTS):
        lk=lo['weight_index']==wi
        hk=hi['weight_index']==wi
        np.testing.assert_array_equal(np.sort(np.concatenate([lo['sample_index'][lk],hi['sample_index'][hk]])),np.arange(10000))
        meta=dict(class_idx=c,weight=w,category='all_colors',region='low_ris_full',ris_min_coverage=0.)
        row=stat(full[wi,lo['sample_index'][lk]],lo['denominator'][lk],meta)
        previous=next(z for z in low_ref if z['weight']==w)
        assert row['n_samples']==previous['n_samples']
        np.testing.assert_allclose([row['total_magnitude'],row['u1_signed_sum'],sum(row[f'u{i}_signed_sum'] for i in range(2,10))],
                                  [previous['total_absolute_magnitude'],previous['u1_signed_magnitude'],previous['u2_u9_signed_magnitude']],rtol=1e-10,atol=1e-7)
        rows.append(row)
        for t in RIS_COVERAGE_THRESHOLDS:
            for ci,category in [(-1,'all_colors'),*enumerate(CATEGORIES)]:
                keep=hk&(hi['ris_count']>t*4096)
                if ci>=0: keep&=hi['category']==ci
                for region,s,d in [('ris',hi['signed'],hi['denominator']),('nonris',non,non_d)]:
                    row=stat(s[keep],d[keep],dict(class_idx=c,weight=w,category=category,region=region,ris_min_coverage=t))
                    if ci>=0:
                        ref=next(z for z in refs[region] if z['weight']==w and z['ris_min_coverage']==t and z['category']==category)
                        assert row['n_samples']==ref['n_ris_samples']
                        np.testing.assert_allclose(row['total_magnitude'],ref['total_absolute_magnitude'],rtol=1e-10,atol=1e-7)
                        np.testing.assert_allclose([row[f'u{i}_signed_sum'] for i in range(1,11)],
                                                  [ref[f'u{i}_signed_magnitude'] for i in range(1,11)],rtol=1e-9,atol=1e-7)
                    rows.append(row)
    return rows


def aggregate(raw,root,retained):
    groupcols=['weight','category','region','ris_min_coverage']
    values=['n_samples','n_defined','total_magnitude',*[m+s for m in MODES for s in ('_signed_sum','_ratio_sum')]]
    tables=[]
    for name,table in [('all_50',raw),('retained_40',raw[raw.class_idx.isin(retained)])]:
        agg=table.groupby(groupcols,as_index=False)[values].sum()
        agg.insert(0,'class_set',name)
        for mode in MODES:
            agg[mode+'_mean_percent']=100*agg[mode+'_ratio_sum']/agg.n_defined.replace(0,np.nan)
            agg[mode+'_pooled_percent']=100*agg[mode+'_signed_sum']/agg.total_magnitude.replace(0,np.nan)
        for kind in ('mean','pooled'):
            arr=agg[[f'{m}_{kind}_percent' for m in MODES]].to_numpy()
            agg[f'top25_{kind}_percent']=arr.sum(axis=1)
            agg[f'residual_{kind}_percent']=100-arr.sum(axis=1)
            finite=np.isfinite(arr).all(axis=1)
            np.testing.assert_allclose(arr[finite].sum(axis=1)+agg.loc[finite,f'residual_{kind}_percent'],100,atol=1e-12)
        tables.append(agg)
    summary=pd.concat(tables,ignore_index=True)
    raw.to_csv(root/'tables'/f'{STEM}_per_class_sums.csv',index=False)
    summary.to_csv(root/'tables'/f'{STEM}_summary.csv',index=False)
    records=[]
    for r in summary.to_dict('records'):
        info={k:r[k] for k in ['class_set',*groupcols,'n_samples','n_defined','total_magnitude']}
        for m in MODES:
            records.append(dict(**info,mode=m,mean_percent=r[m+'_mean_percent'],pooled_percent=r[m+'_pooled_percent']))
    pd.DataFrame(records).to_csv(root/'tables'/f'{STEM}_long.csv',index=False)
    return summary


def plot(summary,root):
    colors=plt.cm.viridis(np.linspace(.06,.92,5))
    for category,title in CAT_NAMES.items():
        selected=summary[(summary.category==category)|(summary.region=='low_ris_full')]
        arr=selected[[m+'_mean_percent' for m in MODES]].to_numpy()
        lower=min(0,np.floor(np.nanmin(arr)/5)*5)
        upper=max(5,np.ceil(np.nanmax(arr)/5)*5)
        for name,set_title in [('all_50','All 50 classes'),('retained_40','Retained 40 classes')]:
            fig,axes=plt.subplots(3,3,figsize=(18.6,12.6),sharex=True,sharey=True)
            for ri,(region,label) in enumerate([('ris','RIS region'),('nonris','Non-RIS region'),('low_ris_full','Low-RIS whole image')]):
                for ti,t in enumerate(RIS_COVERAGE_THRESHOLDS):
                    ax=axes[ri,ti]
                    for wi,w in enumerate(WEIGHTS):
                        keep=(summary.class_set==name)&(summary.weight==w)&(summary.region==region)
                        if region=='low_ris_full': keep&=(summary.category=='all_colors')
                        else: keep&=(summary.category==category)&(summary.ris_min_coverage==t)
                        r=summary[keep].iloc[0]
                        y=np.array([r[m+'_mean_percent'] for m in MODES[:10]])
                        ax.plot(np.arange(1,11),y,'o-',ms=3.5,lw=1.65,color=colors[wi],label=f'w={w:g}')
                    threshold=f'High-RIS samples: area >{t:.0%}'
                    ax.set_title(f'{threshold}\n{label}' if ri<2 else 'RIS area <5%: whole image\nSame all-color reference in each column',fontsize=12,pad=10)
                    ax.axhline(0,color='#666666',lw=.8)
                    ax.set_xlim(.65,10.35); ax.set_ylim(lower-1,upper+1)
                    ax.set_xticks(range(1,11),[f'u{i}' for i in range(1,11)],fontsize=10)
                    ax.tick_params(axis='x',labelbottom=True)
                    ax.grid(axis='y',alpha=.16); ax.spines[['top','right']].set_visible(False)
                    if ti==0: ax.set_ylabel('Mean signed share of actual\nregional magnitude (%)',fontsize=10)
                    if ri==2: ax.set_xlabel('Fixed class covariance eigenmode',fontsize=10)
            fig.suptitle(f'Fixed eigenmode attribution (u1–u10): {title}\n{set_title}',fontsize=22,y=.995)
            fig.text(.5,.931,'Each sample uses its actual regional magnitude as denominator; then sample percentages are averaged equally. Mode identities are not re-ranked.',ha='center',fontsize=11)
            fig.text(.5,.907,'No top-25 renormalization. Shared y-scale within each category, across both class sets; y-range differs between categories.',ha='center',fontsize=11)
            fig.legend(*axes[0,0].get_legend_handles_labels(),ncol=5,loc='lower center',bbox_to_anchor=(.5,.035),frameon=False,fontsize=12)
            fig.text(.5,.012,'Display: u1–u10. All 25 measured modes and residuals are in CSV. Low-RIS reference includes all colors and every pixel.',ha='center',fontsize=10)
            fig.subplots_adjust(left=.062,right=.992,bottom=.13,top=.83,hspace=.60,wspace=.08)
            for ext in ('png','pdf'):
                output=root/figure_relative_path(f'{STEM}_{category}_{name}.{ext}')
                output.parent.mkdir(parents=True,exist_ok=True)
                fig.savefig(output,dpi=185,bbox_inches='tight')
            plt.close(fig)


def report(summary,args,retained):
    root=args.results_root
    lines=['# Fixed eigenmode attribution: display u1–u10, measure u1–u25','',
           'For each image x, a_i = u_i^T x using the same raw uncentered full image and fixed class covariance basis. For region R, D_R=sum_R |x| and s_i(R)=a_i sum_R sign(x)*u_i. Primary y-axis: 100 times the arithmetic mean over valid samples of s_i(R)/D_R. Samples have equal weight. Modes retain their covariance rank (u1,u2,...,u25); they are never sorted separately within each sample.',
           'This is signed additive attribution to ACTUAL regional magnitude, not explained variance, a refitted reconstruction, or the conditional unsigned component shares used by the preceding effective-mode concentration analysis. The first 25 mode shares need not sum to 100%; residual attribution is exactly 100 minus their sum. Negative shares and shares over 100% are retained without clipping.',
           'CSV additionally supplies pooled percentages 100*sum(s_i)/sum(D_R), which weight samples by regional magnitude and match the original pooled composition analysis. These differ from the equally weighted sample percentages used in the new plots. Empty/zero-magnitude regions have undefined ratios and are counted in n_samples but not n_defined.',
           'High-RIS sample cohorts: area >5%, >10%, >20% (identical to the prior >= cohorts because none of these percentages is an integer number of the 4096 spatial pixels). RIS mask remains all three RGB absolute values >0.95; non-RIS is its exact spatial complement in the same image. Low-RIS reference: all samples with area <5% (equivalent to <=5% here), all colors pooled, every pixel measured. It is identical across the three columns and across category figures for a fixed class set/weight.',
           'Three category figures: all high-RIS samples (including no-pure-black/white samples), one-color-dominant, and both black and white. Original color definitions are unchanged. Every figure includes all five CFG weights. Both the original 50 classes and the same w1-filtered 40 classes are saved separately. All panels and both class sets share a linear y-axis range within each category; ranges differ between categories to keep the profiles legible.',
           'Validation: raw RIS counts match reference caches for every image; full signed projection plus explicit residual recovers actual full magnitude; high and low sample indices partition each class/weight exactly; regional actual magnitudes add to full actual magnitude; all independent per-class/color/threshold RIS and non-RIS first-ten signed totals and denominators reproduce preceding calculations; low-RIS counts, actual magnitude and u1/u2–u9 totals reproduce independent preceding measurements. Macro and pooled contributions plus residual equal 100%.', '',
           '## Figures','', '| Category | All 50 classes | Retained 40 classes |','|---|---|---|']
    for cat,title in CAT_NAMES.items():
        cells=[' · '.join(f'[{ext.upper()}](../{figure_relative_path(f"{STEM}_{cat}_{name}.{ext}")})' for ext in ('png','pdf')) for name in ('all_50','retained_40')]
        lines.append(f'| {title} | {cells[0]} | {cells[1]} |')
    lines+=['','## Outputs','',
            f'- [{STEM}_long.csv]({STEM}_long.csv): mode-by-mode mean and pooled percentages, cohorts and counts.',
            f'- [{STEM}_summary.csv]({STEM}_summary.csv): all 25 modes and omitted residual percentages.',
            f'- [{STEM}_per_class_sums.csv]({STEM}_per_class_sums.csv): reproducible class-level sufficient statistics.',
            f'- Per-image full signed 25-mode values and actual whole-image magnitudes are cached under results/{STEM}. RIS per-image signed values remain in the preceding cache; non-RIS values are their exact regional complement.', '']
    (root/'tables'/f'{STEM}.md').write_text('\n'.join(lines))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root',type=Path,default=DEFAULT_DATA_ROOT)
    p.add_argument('--results-root',type=Path,default=DEFAULT_RESULTS_ROOT)
    p.add_argument('--batch-size',type=int,default=256)
    p.add_argument('--overwrite',action='store_true')
    args=p.parse_args()
    manifest=json.loads((args.results_root/REGION_CACHE/'manifest.json').read_text())
    retained=manifest['retained_class_ids']
    classes=sorted(retained+manifest['excluded_class_ids'])
    rows=[]; started=time.monotonic()
    for j,c in enumerate(classes):
        full_signed(c,args)
        rows.extend(class_rows(c,args))
        print(f'[{j+1}/50] class {c}; elapsed {time.monotonic()-started:.1f}s',flush=True)
    summary=aggregate(pd.DataFrame(rows),args.results_root,retained)
    plot(summary,args.results_root)
    report(summary,args,retained)
    print('Saved 6 PNG/PDF figure pairs and tables. All reference checks passed.',flush=True)


if __name__=='__main__':
    main()

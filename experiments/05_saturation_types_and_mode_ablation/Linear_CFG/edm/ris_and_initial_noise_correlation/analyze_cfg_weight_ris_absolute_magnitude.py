#!/usr/bin/env python3
"""Unnormalized grouped-mode L1 magnitudes in 50-class RIS cohorts."""
import json
import math
import time
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from analyze_cfg_weight_signed_ris_balance import DEFAULT_RESULTS_ROOT, DEFAULT_DATA_ROOT, WEIGHTS, RIS_COVERAGE_THRESHOLDS
from analyze_cfg_weight_ris_magnitude import source_signature

ROOT=DEFAULT_RESULTS_ROOT
STEM='cfg_weight_ris_absolute_mode_magnitude_50classes'
GROUPS=('u1','u2_u9','rest')


def measure(c):
    basis_path=sorted((ROOT/'cache').glob(f'class_{c:03d}_top*.npz'))[0]
    count_path=ROOT/'cfg_weight_signed_ris_balance/raw'/f'class_{c:03d}.npz'
    paths=[DEFAULT_DATA_ROOT/f'class_{c}/cfg_samples/cfg/w{w:g}/final.npy' for w in WEIGHTS]
    signature=source_signature([basis_path,count_path,*paths])
    cache=ROOT/STEM/f'class_{c:03d}.json'
    if cache.exists():
        old=json.loads(cache.read_text())
        if old['sources']==signature:
            return old['rows']
    with np.load(basis_path) as d:
        u=d['basis'][:,:9].astype(np.float64)
    np.testing.assert_allclose(u.T@u,np.eye(9),atol=2e-6)
    with np.load(count_path) as d:
        counts=d['absolute_count']
        np.testing.assert_array_equal(d['weights'],WEIGHTS)
    rows=[]
    for wi,(w,path) in enumerate(zip(WEIGHTS,paths)):
        images=np.load(path,mmap_mode='r')
        assert images.shape==(10000,3,64,64)
        sums={t:dict(n_ris_samples=0,n_ris_pixels=0) for t in RIS_COVERAGE_THRESHOLDS}
        checked=False
        for start in range(0,len(images),256):
            end=min(start+256,len(images))
            original=np.asarray(images[start:end],dtype=np.float32)
            mask=(np.abs(original)>.95).all(axis=1)
            count=mask.sum(axis=(1,2))
            np.testing.assert_array_equal(count,counts[wi,start:end])
            selected=count>=math.ceil(.05*4096)
            if not selected.any():
                continue
            x=original[selected].reshape(-1,12288).astype(np.float64)
            assert np.isfinite(x).all()
            m=np.broadcast_to(mask[selected,None],(len(x),3,64,64)).reshape(-1,12288)
            a=x@u
            q1=a[:,:1]@u[:,:1].T
            q29=a[:,1:]@u[:,1:].T
            residual=x-q1-q29
            values={}
            for scope,region in [('ris',m),('full_image',1)]:
                sign=np.sign(x)
                values[f'{scope}_actual_l1']=(np.abs(x)*region).sum(axis=1)
                for key,q in zip(GROUPS,(q1,q29,residual)):
                    values[f'{scope}_{key}_l1']=(np.abs(q)*region).sum(axis=1)
                    values[f'{scope}_{key}_signed']=(sign*q*region).sum(axis=1)
                np.testing.assert_allclose(sum(values[f'{scope}_{key}_signed'] for key in GROUPS),values[f'{scope}_actual_l1'],rtol=1e-11,atol=1e-8)
                assert np.all(sum(values[f'{scope}_{key}_l1'] for key in GROUPS)+1e-8>=values[f'{scope}_actual_l1'])
            if not checked:
                np.testing.assert_allclose(q1+q29+residual,x,atol=1e-12)
                checked=True
            for t in RIS_COVERAGE_THRESHOLDS:
                keep=count[selected]>=math.ceil(t*4096)
                sums[t]['n_ris_samples']+=int(keep.sum())
                sums[t]['n_ris_pixels']+=int(count[selected][keep].sum())
                for key,v in values.items():
                    sums[t][key]=sums[t].get(key,0.)+float(v[keep].sum())
        for t,totals in sums.items():
            rows.append(dict(class_idx=c,weight=w,ris_min_coverage=t,**totals))
    cache.parent.mkdir(parents=True,exist_ok=True)
    cache.write_text(json.dumps(dict(sources=signature,rows=rows),indent=2))
    return rows


def plot(table,scope,kind='l1'):
    fig,axes=plt.subplots(2,3,figsize=(17,10))
    colors=['#2563eb','#e58b22','#64748b']
    labels=[r'$u_1$',r'$u_2$–$u_9$','Rest (u10 onward)']
    for ti,t in enumerate(RIS_COVERAGE_THRESHOLDS):
        sub=table[table.ris_min_coverage==t].sort_values('weight')
        for key,color,label in zip(GROUPS,colors,labels):
            v=sub[f'{scope}_{key}_{kind}'].to_numpy()
            axes[0,ti].plot(range(5),v/1e6,'o-',color=color,label=label,lw=2)
            axes[1,ti].plot(range(5),v/v[0],'o-',color=color,lw=2)
        axes[0,ti].set_title(f'RIS ≥ {t:.0%}',fontsize=15)
        axes[1,ti].set_title('Relative to w=1',fontsize=12)
        for row in range(2):
            ax=axes[row,ti]
            ax.set_xticks(range(5),[f'{w:g}' for w in sub.weight])
            ax.set_xlabel('CFG weight')
            ax.set_ylim(bottom=0)
            ax.grid(alpha=.2)
            ax.spines[['top','right']].set_visible(False)
        axes[0,ti].text(.5,-.23,'N: '+', '.join(f'{n:,}' for n in sub.n_ris_samples),transform=axes[0,ti].transAxes,ha='center',fontsize=8)
    axes[0,0].set_ylabel('Summed magnitude (million pixel-value units)')
    axes[1,0].set_ylabel('Fold change (w=1 = 1)')
    where='RIS pixels only' if scope=='ris' else 'All pixels of RIS-selected images'
    what='Absolute mode magnitudes' if kind=='l1' else 'Signed magnitude contributions (unnormalized)'
    fig.suptitle(f'{what}: {where}',fontsize=20,y=.985)
    fig.text(.5,.935,'50 classes · 10,000 images/class/weight · all color compositions · same raw, uncentered class-eigenvector projections',ha='center',fontsize=11)
    fig.legend(*axes[0,0].get_legend_handles_labels(),ncol=3,loc='lower center',bbox_to_anchor=(.5,.035),frameon=False,fontsize=12)
    fig.text(.5,.015,'Cohorts change with weight. Totals include changes in sample count, selected area, and per-pixel magnitude.',ha='center',fontsize=10)
    fig.tight_layout(rect=(.01,.09,.99,.9),h_pad=4,w_pad=2)
    suffix='' if scope=='ris' and kind=='l1' else f'_{scope}_{kind}'
    for ext in ('png','pdf'):
        fig.savefig(ROOT/'figures'/f'{STEM}{suffix}.{ext}',dpi=200,bbox_inches='tight')
    plt.close(fig)


def main():
    manifest=json.loads((ROOT/'cfg_weight_ris_composition_grouped_magnitude_50classes_manifest.json').read_text())
    classes=manifest['class_ids']
    assert len(classes)==50 and {534,535,555}.issubset(classes)
    rows=[]
    start=time.monotonic()
    for j,c in enumerate(classes):
        rows.extend(measure(c))
        print(f'[{j+1}/50] class {c}; elapsed {time.monotonic()-start:.1f}s',flush=True)
    per=pd.DataFrame(rows)
    summary=per.drop(columns='class_idx').groupby(['weight','ris_min_coverage'],as_index=False).sum()
    old=pd.read_csv(ROOT/'tables/cfg_weight_ris_composition_grouped_magnitude_50classes_per_class.csv')
    cols=['n_ris_samples','n_ris_pixels','total_absolute_magnitude',*[f'{key}_signed_magnitude' for key in GROUPS]]
    old=old.groupby(['class_idx','weight','ris_min_coverage'])[cols].sum().sort_index()
    current=per.set_index(['class_idx','weight','ris_min_coverage']).sort_index()
    np.testing.assert_array_equal(current.n_ris_samples,old.n_ris_samples)
    np.testing.assert_array_equal(current.n_ris_pixels,old.n_ris_pixels)
    np.testing.assert_allclose(current.ris_actual_l1,old.total_absolute_magnitude,rtol=1e-11)
    for key in GROUPS:
        np.testing.assert_allclose(current[f'ris_{key}_signed'],old[f'{key}_signed_magnitude'],rtol=1e-10,atol=1e-7)
    for scope in ('ris','full_image'):
        for key in GROUPS:
            name=f'{scope}_{key}_l1'
            summary[name+'_per_sample']=summary[name]/summary.n_ris_samples
            divisor=3*summary.n_ris_pixels if scope=='ris' else 12288*summary.n_ris_samples
            summary[name+'_per_channel_value']=summary[name]/divisor
            summary[name+'_fold_vs_w1']=summary[name]/summary.groupby('ris_min_coverage')[name].transform('first')
    summary.to_csv(ROOT/'tables'/f'{STEM}.csv',index=False)
    per.to_csv(ROOT/'tables'/f'{STEM}_per_class.csv',index=False)
    plot(summary,'ris')
    plot(summary,'full_image')
    plot(summary,'ris','signed')
    lines=['# 50-class RIS cohort: absolute mode magnitude totals','',
           '50 classes including 534, 535, 555; 10,000 images per class and weight. RIS >= 5%, 10%, 20% are nested cohorts selected independently at each weight. All black/white composition categories are included.',
           'Raw uncentered output x; a_i = u_i^T x using the fixed class covariance basis. q1 = a1*u1; q2_9 = sum_{i=2}^9 a_i*u_i; qrest = x-q1-q2_9.',
           'Primary: M_g = sum_images sum_RGB_coordinates_in_RIS |q_g|. These are unnormalized L1 magnitude totals. For u2–u9, sum the reconstructed components before taking absolute values; internal cancellation is retained.',
           'Also report full_image totals over all RGB coordinates of the same selected images, and ris signed totals sum sign(x)*q_g (the numerator of the preceding percentage plot).',
           'Absolute group magnitudes need not add to the actual image magnitude because groups can cancel. Signed contributions do add to the actual magnitude.',
           'Totals depend on cohort size and RIS area, as well as per-pixel magnitude. CSV supplies per-image/per-channel means. This is a changing-cohort comparison, not a fixed-sample causal effect.',
           'Validation: all sample RIS counts match signed-count cache; all 50 per-class cohorts, actual magnitude totals, and grouped signed totals match previous measurements; reconstruction and signed-additivity identities and L1 triangle inequality checked on every selected batch.', '']
    for t in RIS_COVERAGE_THRESHOLDS:
        lines += [f'## RIS ≥ {t:.0%}', '', '| w | N | u1 L1 total | u2–u9 L1 total | rest L1 total |','|---:|---:|---:|---:|---:|']
        for _,r in summary[summary.ris_min_coverage==t].iterrows():
            lines.append(f'| {r.weight:g} | {int(r.n_ris_samples):,} | {r.ris_u1_l1:,.2f} | {r.ris_u2_u9_l1:,.2f} | {r.ris_rest_l1:,.2f} |')
    (ROOT/'tables'/f'{STEM}.md').write_text('\n'.join(lines)+'\n')
    print('[validated] all 50-class counts and signed totals agree',flush=True)
    print(summary[['weight','ris_min_coverage',*[f'ris_{g}_l1' for g in GROUPS],*[f'ris_{g}_l1_fold_vs_w1' for g in GROUPS]]].to_string(index=False),flush=True)

if __name__=='__main__':
    main()

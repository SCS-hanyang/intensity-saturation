#!/usr/bin/env python3
"""Whole-image signed mode attribution for RIS coverage <=5%, 50 classes."""
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
from analyze_cfg_weight_signed_ris_balance import DEFAULT_RESULTS_ROOT,DEFAULT_DATA_ROOT,WEIGHTS
from analyze_cfg_weight_ris_magnitude import source_signature
from analyze_cfg_weight_nonris_composition_magnitude import plot,ORIGINAL
ROOT=DEFAULT_RESULTS_ROOT
STEM='cfg_weight_low_ris_full_image_magnitude_50classes'


def measure(c):
    bp=sorted((ROOT/'cache').glob(f'class_{c:03d}_top*.npz'))[0]
    cp=ROOT/'cfg_weight_signed_ris_balance/raw'/f'class_{c:03d}.npz'
    paths=[DEFAULT_DATA_ROOT/f'class_{c}/cfg_samples/cfg/w{w:g}/final.npy' for w in WEIGHTS]
    sig=source_signature([bp,cp,*paths])
    cache=ROOT/STEM/f'class_{c:03d}.json'
    if cache.exists():
        old=json.loads(cache.read_text())
        if old['sources']==sig:
            return old['rows']
    with np.load(bp) as d:
        u=d['basis'][:,:9].astype(np.float64)
    np.testing.assert_allclose(u.T@u,np.eye(9),atol=2e-6)
    with np.load(cp) as d:
        counts=d['absolute_count']
        np.testing.assert_array_equal(d['weights'],WEIGHTS)
    rows=[]
    for wi,(w,path) in enumerate(zip(WEIGHTS,paths)):
        images=np.load(path,mmap_mode='r')
        assert images.shape==(10000,3,64,64)
        n=0; pixels=0; den=0.; signed=np.zeros(9)
        checked=False
        for start in range(0,len(images),256):
            end=min(start+256,len(images))
            original=np.asarray(images[start:end],dtype=np.float32)
            count=(np.abs(original)>.95).all(axis=1).sum(axis=(1,2))
            np.testing.assert_array_equal(count,counts[wi,start:end])
            keep=count<=.05*4096  # <=204 spatial pixels; >=5% is >=205.
            if not keep.any():
                continue
            x=original[keep].reshape(-1,12288).astype(np.float64)
            assert np.isfinite(x).all()
            a=x@u
            numer=a*(np.sign(x)@u)
            magnitude=np.abs(x).sum(axis=1)
            if not checked:
                residual=x-a@u.T
                np.testing.assert_allclose(numer.sum(axis=1)+(np.sign(x)*residual).sum(axis=1),magnitude,rtol=1e-11,atol=1e-8)
                checked=True
            n+=int(keep.sum()); pixels+=int(count[keep].sum())
            den+=float(magnitude.sum()); signed+=numer.sum(axis=0)
        rows.append(dict(class_idx=c,weight=w,n_samples=n,n_ris_pixels=pixels,
                         n_region_pixels=n*4096,total_absolute_magnitude=den,
                         u1_signed_magnitude=signed[0],u2_u9_signed_magnitude=signed[1:].sum(),
                         rest_signed_magnitude=den-signed.sum()))
    cache.parent.mkdir(parents=True,exist_ok=True)
    cache.write_text(json.dumps(dict(sources=sig,rows=rows),indent=2))
    return rows


def fractions(d):
    for g in ('u1','u2_u9','rest'):
        d[g+'_percent']=100*d[g+'_signed_magnitude']/d.total_absolute_magnitude
    np.testing.assert_allclose(d[['u1_percent','u2_u9_percent','rest_percent']].sum(axis=1),100,atol=1e-10)
    return d


def main():
    classes=json.loads((ROOT/f'{ORIGINAL}_manifest.json').read_text())['class_ids']
    assert len(classes)==50 and {534,535,555}.issubset(classes)
    rows=[]; started=time.monotonic()
    for i,c in enumerate(classes):
        rows.extend(measure(c))
        print(f'[{i+1}/50] class {c}; elapsed {time.monotonic()-started:.1f}s',flush=True)
    per=pd.DataFrame(rows)
    previous=pd.read_csv(ROOT/'tables/cfg_weight_ris_absolute_mode_magnitude_50classes_per_class.csv')
    high=previous[previous.ris_min_coverage==.05].set_index(['class_idx','weight']).sort_index()
    low=per.set_index(['class_idx','weight']).sort_index()
    np.testing.assert_array_equal(low.n_samples+high.n_ris_samples,np.full(len(low),10000))
    summary=fractions(per.drop(columns='class_idx').groupby('weight',as_index=False).sum())
    per=fractions(per)
    per.to_csv(ROOT/'tables'/f'{STEM}_per_class.csv',index=False)
    summary.to_csv(ROOT/'tables'/f'{STEM}.csv',index=False)
    table=pd.read_csv(ROOT/'tables'/f'{ORIGINAL}_with_nonris.csv')
    plot(table,low=summary,output_stem=ORIGINAL+'_with_nonris_and_lowris')
    lines=['# RIS <=5% samples: full-image mode attribution (50 classes)','',
           'All color compositions pooled, including zero-RIS images. Sample coverage is <=0.05 (<=204 of 4096 pixels). RIS pixel criterion: all RGB |x|>.95.',
           'Every pixel of each selected image is evaluated, not only RIS or non-RIS pixels. Fixed class covariance eigenvectors and raw uncentered coefficients a_i=u_i^T x are unchanged.',
           'For q1=a1*u1, q2_9=sum_{i=2}^9 a_i*u_i, rest=x-q1-q2_9: contribution = 100 sum_images,pixels sign(x)*q / sum_images,pixels |x|.',
           'This is pooled signed magnitude attribution, not a histogram of per-image ratios or explained variance. Each weight has its own selected cohort; components sum to 100%.',
           'Validated all image RIS counts against caches, orthonormality and reconstruction identities; low-RIS and >=5% cohorts partition all 10,000 images per class/weight. Exact 5% coverage is impossible with 4096 pixels.', '',
           '| w | Samples | u1 (%) | u2–u9 (%) | rest (%) |','|---:|---:|---:|---:|---:|']
    for _,r in summary.iterrows():
        lines.append(f'| {r.weight:g} | {int(r.n_samples):,} | {r.u1_percent:.2f} | {r.u2_u9_percent:.2f} | {r.rest_percent:.2f} |')
    (ROOT/'tables'/f'{STEM}.md').write_text('\n'.join(lines)+'\n')
    print('[validated] low-RIS + high-RIS = all samples for each class/weight',flush=True)
    print(summary[['weight','n_samples','u1_percent','u2_u9_percent','rest_percent']].round(2).to_string(index=False),flush=True)

if __name__=='__main__':
    main()

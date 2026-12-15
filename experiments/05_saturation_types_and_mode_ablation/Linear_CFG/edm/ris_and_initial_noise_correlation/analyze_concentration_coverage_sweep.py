#!/usr/bin/env python3
"""Coverage-threshold sensitivity and ranked-share profiles from unchanged component caches."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from analyze_cfg_weight_signed_ris_balance import DEFAULT_RESULTS_ROOT, WEIGHTS, RIS_COVERAGE_THRESHOLDS
from analyze_sample_ris_concentration import STEM as RIS_CACHE
from analyze_ris_nonris_concentration_class_filter import STEM as REGION_CACHE, iter_cohorts

STEM='ris_nonris_concentration_coverage_sweep'
Q=np.array([.1,.2,.3,.4,.5,.6,.7,.8,.9,.95,.99])
TOL=32*np.finfo(np.float64).eps
CATS=('both_black_white','one_color_dominant')
TITLES=('Both black and white','One-color-dominant')


def describe(mag):
    total=mag.sum(axis=1,keepdims=True)
    shares=np.divide(mag,total,out=np.full_like(mag,np.nan),where=total>0)
    ranked=np.sort(shares,axis=1)[:,::-1]
    cumulative=np.cumsum(ranked,axis=1)
    valid=total[:,0]>0
    counts=np.stack([(cumulative<q-TOL).sum(axis=1)+1 for q in Q],axis=1).astype(float)
    counts[~valid]=np.nan
    neff=1/np.sum(shares*shares,axis=1)
    variance=np.var(shares,axis=1)
    np.testing.assert_allclose(variance[valid],1/(25*neff[valid])-1/25**2,atol=1e-15)
    assert np.all((counts[valid]>=1)&(counts[valid]<=25))
    assert np.all(np.diff(counts[valid],axis=1)>=0)
    np.testing.assert_allclose(cumulative[valid,-1],1,atol=1e-12)
    for qi,q in enumerate(Q):
        cv=cumulative[valid]
        k=counts[valid,qi].astype(int)
        assert np.all(cv[np.arange(len(k)),k-1]>=q-TOL)
        previous=k>1
        assert np.all(cv[np.arange(len(k))[previous],k[previous]-2]<q-TOL)
    return ranked,counts,neff,variance


def load(root):
    manifest=json.loads((root/REGION_CACHE/'manifest.json').read_text())
    classes=sorted(manifest['excluded_class_ids']+manifest['retained_class_ids'])
    blocks=[]
    for c in classes:
        with np.load(root/RIS_CACHE/f'class_{c:03d}.npz') as z:
            block={k:z[k] for k in ('class_idx','sample_index','weight_index','category','ris_count')}
            ris=z['unsigned']
        with np.load(root/REGION_CACHE/f'class_{c:03d}.npz') as z:
            np.testing.assert_array_equal(block['sample_index'],z['sample_index'])
            np.testing.assert_array_equal(block['weight_index'],z['weight_index'])
            nonris=z['nonris_unsigned']
        for region,mag in [('ris',ris),('nonris',nonris)]:
            ranked,counts,neff,variance=describe(mag)
            block[f'{region}_ranked']=ranked
            block[f'{region}_counts']=counts
            block[f'{region}_neff']=neff
            block[f'{region}_variance']=variance
        blocks.append(block)
    d={k:np.concatenate([b[k] for b in blocks]) for k in blocks[0]}
    d['retained']=np.isin(d['class_idx'],manifest['retained_class_ids'])
    return d


def summarize(d,root):
    rows=[]; profiles=[]; pairs=[]; variances=[]
    for filtered,name,ci,category,ti,t,wi,w,keep in iter_cohorts(d):
        common=dict(class_set=name,category=category,ris_min_coverage=t,weight=w,n_samples=int(keep.sum()))
        for region in ('ris','nonris'):
            k=d[f'{region}_counts'][keep]; p=d[f'{region}_ranked'][keep]
            valid=np.isfinite(k).all(axis=1)
            k=k[valid]; p=p[valid]
            if len(k)==0: continue
            quantiles=np.quantile(k,[.1,.25,.5,.75,.9],axis=0)
            for qi,q in enumerate(Q):
                rows.append(dict(**common,region=region,coverage=q,n_defined=len(k),mean=k[:,qi].mean(),
                                 **dict(zip(('p10','p25','median','p75','p90'),quantiles[:,qi]))))
            pq=np.quantile(p,[.1,.25,.5,.75,.9],axis=0)
            for rank in range(25):
                profiles.append(dict(**common,region=region,rank=rank+1,n_defined=len(p),mean=p[:,rank].mean(),
                                     **dict(zip(('p10','p25','median','p75','p90'),pq[:,rank]))))
            variance=d[f'{region}_variance'][keep][valid]
            variances.append(dict(**common,region=region,n_defined=len(variance),
                                  variance_median=np.median(variance),std_share_median=np.median(np.sqrt(variance))))
        kr=d['ris_counts'][keep]; kn=d['nonris_counts'][keep]
        valid=np.isfinite(kr).all(axis=1)&np.isfinite(kn).all(axis=1)
        delta=kn[valid]-kr[valid]
        if len(delta)==0: continue
        dq=np.quantile(delta,[.1,.25,.5,.75,.9],axis=0)
        for qi,q in enumerate(Q):
            v=delta[:,qi]
            pairs.append(dict(**common,coverage=q,n_paired=len(v),mean_delta=v.mean(),
                              fraction_ris_fewer=(v>0).mean(),fraction_equal=(v==0).mean(),fraction_nonris_fewer=(v<0).mean(),
                              **dict(zip(('p10','p25','median','p75','p90'),dq[:,qi]))))
    tables=[pd.DataFrame(v) for v in (rows,profiles,pairs,variances)]
    for table,suffix in zip(tables,('counts','ranked_shares','paired','variance')):
        table.to_csv(root/'tables'/f'{STEM}_{suffix}.csv',index=False)
    old=pd.read_csv(root/'tables/ris_nonris_concentration_class_filter_summary.csv')
    for r in tables[0][tables[0].coverage==.8].itertuples():
        prev=old[(old.class_set==r.class_set)&(old.category==r.category)&(old.weight==r.weight)&(old.ris_min_coverage==r.ris_min_coverage)&(old.region==r.region)&(old.metric=='n80')&(old.scope=='u1_u25')].iloc[0]
        assert prev.n_defined==r.n_defined
        np.testing.assert_allclose([r.p10,r.median,r.p90],[prev.p10,prev['median'],prev.p90],atol=1e-12)
    return tables


def decorate(axes,category,title,ylabel):
    for ri,name in enumerate(('All 50 classes','Retained 40 classes')):
        for ti,t in enumerate(RIS_COVERAGE_THRESHOLDS):
            ax=axes[ri,ti]
            ax.set_title(f'{name}  |  RIS ≥ {t:.0%}',fontsize=12)
            ax.grid(alpha=.15); ax.spines[['top','right']].set_visible(False)
            if ti==0: ax.set_ylabel(ylabel,fontsize=10)


def save(fig,root,suffix):
    for ext in ('png','pdf'):
        fig.savefig(root/'figures'/f'{STEM}_{suffix}.{ext}',dpi=185,bbox_inches='tight')
    plt.close(fig)


def paired_plots(pairs,root):
    colors=plt.cm.viridis(np.linspace(.06,.9,5))
    upper=np.ceil(pairs[pairs.category.isin(CATS)].mean_delta.max()*5)/5
    lower=min(0,np.floor(pairs[pairs.category.isin(CATS)].mean_delta.min()*5)/5)
    for ci,category in enumerate(CATS):
        fig,axes=plt.subplots(2,3,figsize=(15,8),sharex=True,sharey=True)
        decorate(axes,category,'','Mean fewer modes needed in RIS')
        for ri,name in enumerate(('all_50','retained_40')):
            for ti,t in enumerate(RIS_COVERAGE_THRESHOLDS):
                ax=axes[ri,ti]
                ax.axhline(0,color='#555555',ls='--',lw=1)
                for wi,w in enumerate(WEIGHTS):
                    sub=pairs[(pairs.class_set==name)&(pairs.category==category)&(pairs.ris_min_coverage==t)&(pairs.weight==w)].sort_values('coverage')
                    ax.plot(sub.coverage*100,sub.mean_delta,marker='o',ms=3,lw=1.8,color=colors[wi],label=f'w={w:g}')
                ax.set_xlim(10,99); ax.set_ylim(lower-.05,upper+.05)
                ax.set_xticks([10,30,50,70,80,90,99])
                if ri==1: ax.set_xlabel('Target cumulative component magnitude (%)',fontsize=10)
        fig.suptitle(f'Coverage-threshold sensitivity: {TITLES[ci]}',fontsize=20,y=.985)
        fig.text(.5,.93,'For every image: Kq = fewest largest modes reaching q% of the region’s u1–u25 component magnitude.',ha='center',fontsize=11)
        fig.text(.5,.895,'Plotted: mean [ Kq(non-RIS) − Kq(RIS) ]. Positive = RIS needs fewer modes; zero = equal on average.',ha='center',fontsize=11)
        fig.legend(*axes[0,0].get_legend_handles_labels(),ncol=5,loc='lower center',bbox_to_anchor=(.5,.04),frameon=False)
        fig.text(.5,.012,'The x-axis is a new coverage target, not an existing effective-mode cutoff or an RIS pixel threshold. All weights and the original class filter are retained.',ha='center',fontsize=9)
        fig.tight_layout(rect=(0,.09,1,.85),h_pad=2)
        save(fig,root,f'paired_{category}')


def region_plots(table,root,kind,weights):
    colors=('#2864b0','#d17a2b')
    profile_upper=np.ceil(table[table.weight.isin(weights)&table.category.isin(CATS)].p75.max()*100/5)*5 if kind!='counts' else 25
    for w in weights:
        for ci,category in enumerate(CATS):
            fig,axes=plt.subplots(2,3,figsize=(15,8),sharex=True,sharey=True)
            is_count=kind=='counts'
            decorate(axes,category,'','Number of modes required' if is_count else 'Ranked component magnitude\nshare (%)')
            for ri,name in enumerate(('all_50','retained_40')):
                for ti,t in enumerate(RIS_COVERAGE_THRESHOLDS):
                    ax=axes[ri,ti]
                    for region,color,label in zip(('ris','nonris'),colors,('RIS','Non-RIS')):
                        sub=table[(table.class_set==name)&(table.category==category)&(table.ris_min_coverage==t)&(table.weight==w)&(table.region==region)].sort_values('coverage' if is_count else 'rank')
                        x=sub.coverage.to_numpy()*100 if is_count else sub['rank'].to_numpy()
                        y=sub['median'].to_numpy() if is_count else sub['mean'].to_numpy()*100
                        scale=1 if is_count else 100
                        ax.fill_between(x,sub.p25.to_numpy()*scale,sub.p75.to_numpy()*scale,color=color,alpha=.16)
                        ax.plot(x,y,'o-',color=color,lw=2,ms=3,label=label)
                    ax.set_xlim((10,99) if is_count else (1,25))
                    ax.set_xticks([10,30,50,70,80,90,99] if is_count else [1,2,5,10,15,20,25])
                    ax.set_ylim((0,25) if is_count else (0,profile_upper))
                    if ri==1: ax.set_xlabel('Target cumulative component magnitude (%)' if is_count else 'Mode rank within each sample',fontsize=10)
            heading='How many modes reach each coverage target?' if is_count else 'How is magnitude distributed across ranked modes?'
            fig.suptitle(f'{heading}\n{TITLES[ci]}  |  CFG weight = {w:g}',fontsize=19,y=.99)
            fig.text(.5,.889,'Line: median required count; band: sample 25th–75th percentiles.' if is_count else 'Line: mean ranked share; band: sample 25th–75th percentiles. Each image ranks its own modes.',ha='center',fontsize=11)
            fig.legend(*axes[0,0].get_legend_handles_labels(),ncol=2,loc='lower center',bbox_to_anchor=(.5,.04),frameon=False)
            fig.text(.5,.012,'Normalized within u1–u25 using each region’s absolute component magnitudes. This is not the fraction of actual region magnitude reconstructed.',ha='center',fontsize=9)
            fig.tight_layout(rect=(0,.09,1,.85),h_pad=2)
            save(fig,root,f'{kind}_{category}_w{w:g}')


def write_index(root):
    lines=['# Coverage sweep figure index','',
           'All plots use the same saved component magnitudes and class filter. Required counts refer to cumulative u1–u25 component magnitude, not total region reconstruction.','',
           '## All CFG weights: mean within-image count differences','',
           *[f'- [{title}](../figures/{STEM}_paired_{cat}.png)' for cat,title in zip(CATS,TITLES)],'',
           '## Required mode counts: RIS vs non-RIS, with sample IQR','',
           '| CFG weight | Both black and white | One-color-dominant |','|---:|---|---|']
    for w in WEIGHTS:
        lines.append(f'| {w:g} | [Figure](../figures/{STEM}_counts_both_black_white_w{w:g}.png) | [Figure](../figures/{STEM}_counts_one_color_dominant_w{w:g}.png) |')
    lines+=['','## Within-image ranked magnitude profiles (CFG=2)','',
            *[f'- [{title}](../figures/{STEM}_ranked_shares_{cat}_w2.png)' for cat,title in zip(CATS,TITLES)],'',
            f'[Methods and selected numerical results]({STEM}.md). Matching PDF files are provided for every PNG.','']
    (root/'tables'/f'{STEM}_figures.md').write_text('\n'.join(lines))


def main():
    # Equal participation ratios do not determine the ranked profile or a coverage count.
    toy=np.zeros((2,25)); toy[0,:10]=.1; toy[1,0]=.28; toy[1,1:]=.03
    ranks,k,n,v=describe(toy)
    np.testing.assert_allclose(n,[10,10],atol=1e-12)
    np.testing.assert_array_equal(k[:,7],[8,19])
    np.testing.assert_allclose(v,[.0024,.0024],atol=1e-15)
    perm=describe(toy[:,::-1])
    np.testing.assert_allclose(perm[0],ranks)
    assert np.isnan(describe(np.zeros((1,25)))[1]).all()
    root=DEFAULT_RESULTS_ROOT
    d=load(root)
    print(f'Loaded {len(d["class_idx"]):,} stored observations; masks and component measurements unchanged.',flush=True)
    counts,profiles,pairs,variance=summarize(d,root)
    paired_plots(pairs,root)
    region_plots(counts,root,'counts',WEIGHTS)
    region_plots(profiles,root,'ranked_shares',[2.])
    lines=['# Coverage threshold sweep and within-mode variation','',
           'The prior participation ratio N_eff=1/sum p_i^2 has no effective-mode threshold. It uses all 25 normalized component magnitudes, including small contributions. N_eff=10 means the same concentration as 10 equally weighted modes, not a selected set of 10 nonzero modes.',
           'Illustrative mathematical profiles (not measured data): [0.1 repeated 10 times, 0 repeated 15 times] and [0.28, 0.03 repeated 24 times] both give N_eff=10, but K80=8 and 19 respectively. Thus the ranked profile and coverage sweep provide information not determined by N_eff alone.',
           'For a fixed M=25, population variance across normalized mode shares is Var_i(p_i)=1/(25*N_eff)-1/25^2. At N_eff=10 this is 0.0024, or share standard deviation about 0.04899 (4.90 percentage points). This variance is determined by N_eff and adds no independent shape information. Ranked-share curves explicitly show the profile; bands describe variation BETWEEN SAMPLES at each within-image rank, not uncertainty in the estimate.',
           'New coverage target q runs through 10%,20%,30%,40%,50%,60%,70%,80%,90%,95%,99%. For each image and region, Kq is the smallest number of descending p_i whose cumulative sum reaches q. p_i=b_i/sum_{j<=25}b_j with b_i=sum_region |a_i*u_i|, using the unchanged saved RIS and non-RIS components. This is cumulative measured component magnitude, not actual RIS explained magnitude. No coefficients, images, masks, class membership or sample inclusion rules are changed.',
           'Comparisons retain both categories, all original weights, all 50 and the same retained 40 classes, and sample RIS-area thresholds >=5%, >=10%, >=20%. Coverage q, sample RIS-area threshold, pixel RIS cutoff 0.95, and class exclusion fraction 20% are different quantities.',
           'Paired plots use mean [Kq(non-RIS)-Kq(RIS)] for each sample first. Count curves show sample median and IQR. Ranked-share curves show mean shares and sample IQR. Undefined zero-magnitude regions remain NaN; paired counts require both regions defined. All counts, quantiles, directional/tie fractions and per-rank share summaries are saved in CSV for all CFG weights. Count figures are provided for all five CFG weights; the ranked-profile illustrations use CFG=2 and are explicitly labelled.',
           f'Threshold equality uses a floating-point tolerance of {TOL:.3g} on cumulative shares to avoid 0.1 repeated eight times being mistaken for less than 0.8. No substantive contributions are clipped. Validation checks the minimum qualifying rank at every target, monotonic counts, all shares summing to 1, mode-variance identity, sample index matching, toy profiles, permutation invariance, zero denominators, and all preceding K80 cohort quantiles.', '',
           '| Category | Set | RIS ≥ | CFG | Region | K50 median | K80 median | K90 median | K95 median | K99 median |',
           '|---|---|---:|---:|---|---:|---:|---:|---:|---:|']
    for key,sub in counts[(counts.weight==2)&counts.category.isin(CATS)].groupby(['category','class_set','ris_min_coverage','weight','region']):
        row=sub.set_index('coverage')['median']
        lines.append('| '+' | '.join([key[0],key[1],f'{key[2]:.0%}',f'{key[3]:g}',key[4],*[f'{row[q]:g}' for q in (.5,.8,.9,.95,.99)]])+' |')
    (root/'tables'/f'{STEM}.md').write_text('\n'.join(lines)+'\n')
    write_index(root)
    print('Saved all coverage sweeps and ranked-share profiles; validation passed.',flush=True)


if __name__=='__main__':
    main()

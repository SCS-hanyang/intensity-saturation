#!/usr/bin/env python3
"""Paired CFG saturation changes by mean-aligned centered initial-noise tails."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from analyze import make_latents
from plot_cfg_weight_projection_ris_arrows import load_mean, load_modes
from analyze_cfg_weight_signed_ris_balance import one_color_dominant_mask, valid_cache, WEIGHTS

ROOT = Path('/path/to/workspace/Linear_CFG/edm/ris_and_initial_noise_correlation/analyze_u1_direction_one_color.py').parent
R = ROOT / 'results'
OUT = R / 'u1_direction_one_color_50classes'
DATA = Path('/path/to/outputs/Covariance_ImageNetGenerated')

def main():
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True)
    classes = json.loads((R/'cfg_weight_signed_ris_balance_50classes_manifest.json').read_text())['common_class_ids']
    assert len(classes)==50
    ref = json.loads((DATA/'class_523/cfg_samples/config.json').read_text())
    seeds = np.arange(ref['seed_offset'], ref['seed_offset']+ref['n_samples'])
    sigma = float(ref['sigma_max'])
    latents = make_latents(seeds.tolist())
    mu_uc = load_mean(DATA/'uncond/mean.pt')
    rows, directions = [], []
    for c in classes:
        cp=DATA/f'class_{c}'
        config_path=cp/'cfg_samples/config.json'
        cfg=json.loads(config_path.read_text()) if config_path.exists() else ref
        assert cfg['seed_offset']==int(seeds[0]) and cfg['n_samples']==len(seeds) and cfg['sigma_max']==sigma
        basis, eig = load_modes(cp/'covariance.pt')
        u=basis[:,0].copy(); mu=load_mean(cp/'mean.pt'); mup=float(mu@u)
        shift=float((mu-mu_uc)@u); assert abs(shift)>1e-10
        z_unc=(latents@torch.from_numpy(u)).numpy().astype(float)
        existing=R/'raw'/f'class_{c:03d}.npz'
        if existing.exists():
            with np.load(existing) as d:
                np.testing.assert_array_equal(seeds,d['seed_values'])
                np.testing.assert_allclose(z_unc,d['z_top'][:,0],atol=3e-5)
                np.testing.assert_allclose(mup,d['mu_projection_top'][0],atol=3e-5)
        raw_z=sigma*z_unc-mup
        np.savez_compressed(OUT/f'projection_{c:03d}.npz', seeds=seeds, z_raw=raw_z, z_normalized=raw_z/sigma, mean_shift=shift)
        cache=R/'cfg_weight_signed_ris_balance/raw'/f'class_{c:03d}.npz'
        assert valid_cache(cache,c,WEIGHTS,.95)
        with np.load(cache) as d:
            absolute=d['absolute_count'].astype(np.int64)
            white=d['white_count'].astype(np.int64); black=d['black_count'].astype(np.int64)
        for w in WEIGHTS:
            a=np.load(cp/f'cfg_samples/cfg/w{w:g}/final.npy',mmap_mode='r')
            assert a.shape==(len(seeds),3,64,64)
            # Independent raw-image checks at spread-out seed indices for every class/weight.
            ids=np.linspace(0,len(seeds)-1,19,dtype=int); block=np.asarray(a[ids],dtype=np.float32)
            wi=WEIGHTS.index(w)
            for expected,mask in [(absolute[wi,ids],np.all(abs(block)>.95,axis=1)),(white[wi,ids],np.all(block>.95,axis=1)),(black[wi,ids],np.all(block<-.95,axis=1))]:
                np.testing.assert_array_equal(expected,mask.sum((1,2)))
        dominant=one_color_dominant_mask(white,black,.05)
        area=np.where(dominant,absolute,0)/4096.
        pure=np.where(dominant,white+black,0)/4096.
        directions.append(dict(class_idx=c,mean_shift=shift,mean_direction='positive' if shift>0 else 'negative',mu_projection=mup,sigma_T=sigma,lambda_1=eig[0],z_raw_mean=raw_z.mean(),z_raw_std=raw_z.std()))
        for coord,z in [('normalized',raw_z/sigma)]:
            aligned=np.sign(shift)*z
            for cutoff in (0.,1.,1.5,2.):
                for side,mask in [('toward',aligned>cutoff),('opposite',aligned < -cutoff)]:
                    n=int(mask.sum()); assert n>0
                    for wi,w in enumerate(WEIGHTS[1:],1):
                        metrics={'area':(area[0],area[wi]),'pure_bw_area':(pure[0],pure[wi])}
                        for t in (.05,.10,.20): metrics[f'count_gt_{int(t*100)}pct']=(area[0]>t,area[wi]>t)
                        for metric,(before,after) in metrics.items():
                            b=before[mask].astype(float); a=after[mask].astype(float)
                            rows.append(dict(class_idx=c,coordinate=coord,cutoff=cutoff,side=side,weight=w,metric=metric,n=n,before_sum=b.sum(),after_sum=a.sum(),delta_sum=(a-b).sum(),increased=int((a>b).sum()),decreased=int((a<b).sum()),unchanged=int((a==b).sum())))
        print(f'class {c}: verified',flush=True)
    df=pd.DataFrame(rows); df.to_csv(OUT/'per_class.csv',index=False)
    pd.DataFrame(directions).to_csv(OUT/'directions.csv',index=False)
    rng=np.random.default_rng(20260909)
    mult=rng.multinomial(50,np.full(50,1/50),size=5000)
    summary=[]; boot={}
    keys=['coordinate','cutoff','side','weight','metric']
    for key,g in df.groupby(keys,sort=True):
        g=g.sort_values('class_idx'); assert len(g)==50
        n=g.n.sum(); change=g.delta_sum.sum()/n
        draws=(mult@g.delta_sum.to_numpy())/(mult@g.n.to_numpy())
        boot[key]=draws
        lo,hi=np.quantile(draws,[.025,.975])
        summary.append(dict(zip(keys,key))|dict(n=int(n),before_sum=g.before_sum.sum(),after_sum=g.after_sum.sum(),delta_sum=g.delta_sum.sum(),before_percent=100*g.before_sum.sum()/n,after_percent=100*g.after_sum.sum()/n,delta_pp=100*change,ci_low_pp=100*lo,ci_high_pp=100*hi,increased=int(g.increased.sum()),decreased=int(g.decreased.sum()),unchanged=int(g.unchanged.sum()),classes_increased=int((g.delta_sum>0).sum()),classes_decreased=int((g.delta_sum<0).sum())))
    s=pd.DataFrame(summary); s.to_csv(OUT/'summary.csv',index=False)
    contrasts=[]
    for (coord,cut,w,metric),g in s.groupby(['coordinate','cutoff','weight','metric']):
        g=g.set_index('side'); delta=g.loc['toward','delta_pp']-g.loc['opposite','delta_pp']
        draw=100*(boot[(coord,cut,'toward',w,metric)]-boot[(coord,cut,'opposite',w,metric)])
        lo,hi=np.quantile(draw,[.025,.975])
        contrasts.append(dict(coordinate=coord,cutoff=cut,weight=w,metric=metric,toward_minus_opposite_delta_pp=delta,ci_low_pp=lo,ci_high_pp=hi))
    pd.DataFrame(contrasts).to_csv(OUT/'direction_contrasts.csv',index=False)
    for coord in ('normalized',):
        fig,axes=plt.subplots(4,4,figsize=(17,13))
        for ri,cut in enumerate((0.,1.,1.5,2.)):
            for ci,metric in enumerate(('count_gt_5pct','count_gt_10pct','count_gt_20pct','area')):
                ax=axes[ri,ci]
                for side,color,off in [('toward','#ca493c',-.035),('opposite','#2474b5',.035)]:
                    g=s[(s.coordinate==coord)&(s.cutoff==cut)&(s.metric==metric)&(s.side==side)].sort_values('weight')
                    y=g.delta_pp.to_numpy(); lo=g.ci_low_pp.to_numpy(); hi=g.ci_high_pp.to_numpy()
                    ax.errorbar(g.weight+off,y,yerr=np.array([np.maximum(y-lo,0),np.maximum(hi-y,0)]),fmt='o-',color=color,label=side,capsize=3)
                ax.axhline(0,color='gray',lw=.7); ax.grid(alpha=.2); ax.set_xticks([2,2.5,3,3.5]); ax.set_title(f'|z| > {cut:g}: '+metric.replace('_',' '))
                if ci==0: ax.set_ylabel('Change from w1 (percentage points)')
                if ri==3: ax.set_xlabel('CFG weight')
        axes[0,0].legend()
        fig.suptitle(f'One-color-dominant saturation: {coord} centered u1 coordinate\n50 classes, paired seeds; class bootstrap 95% CI',fontsize=15)
        fig.tight_layout(rect=[0,0,1,.95])
        for ext in ('png','pdf'):fig.savefig(OUT/f'changes_{coord}.{ext}',dpi=180)
        plt.close(fig)
    manifest=dict(coordinate="normalized", classes=classes,added_classes=[534,535,555],weights=WEIGHTS,n_per_class=len(seeds),sigma_T=sigma,seed_start=int(seeds[0]),seed_end=int(seeds[-1]),bootstrap_replicates=5000,bootstrap_seed=20260909,validation='Original 47 projections reproduced within 3e-5; 19 raw images/class/weight independently checked against all three count caches; all 250 image array shapes verified.',added_class_provenance=str(ROOT.parent/'_old/generate_cfg_final_next3.py'))
    (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2))
    print(s[(s.coordinate=='normalized')&(s.metric=='area')].to_string(index=False))

if __name__=='__main__': main()

"""Measure and render the common 50-class panel with inclusive same-sign RGB RIS."""
import argparse
import importlib.util
import json
import shutil
import sys
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.transforms import Bbox
import plot_app3_u4_u5 as app3
import recompute_same_sign_ris as recompute
from recompute_ratio5pct import composition

SOURCE = Path('/path/to/workspace/Linear_CFG/local-collapse-linear-regime/paper/figures/app3/source/update_50class_figures.py').parent
APP3 = SOURCE.parent
FIGURES = APP3.parent
FIG43 = FIGURES / '4.3'
EDM = SOURCE.parents[4] / 'edm'
DATA = Path('/path/to/outputs/Covariance_ImageNetGenerated')
RUN = SOURCE / 'same_sign_ris_50classes'
WEIGHTS = ['1', '2', '2.5', '3', '3.5']


def discover():
    classes = sorted(int(p.name[6:]) for p in DATA.glob('class_*')
                     if all((p / f'cfg_samples/cfg/w{w}/final.npy').is_file() for w in WEIGHTS))
    assert len(classes) == 50
    for cid in classes:
        for w in WEIGHTS:
            x = np.load(DATA / f'class_{cid}/cfg_samples/cfg/w{w}/final.npy', mmap_mode='r')
            assert x.shape == (10000, 3, 64, 64)
    RUN.mkdir(exist_ok=True)
    (RUN / 'classes.json').write_text(json.dumps(dict(class_ids=classes, required_weights=WEIGHTS,
        samples_per_class=10000, n_samples=500000, measured_weight=1,
        ris='all RGB >= 0.95 OR all RGB <= -0.95',
        ablation='centered initial-state mode removal followed by original conditional EDM sampler'), indent=2)+'\n')
    return classes


def replace(src, dest):
    backup = dest.parent / '_old/before_same_sign_50classes'
    backup.mkdir(parents=True, exist_ok=True)
    if dest.exists() and not (backup / dest.name).exists():
        shutil.copy2(dest, backup / dest.name)
    shutil.copy2(src, dest)


def style():
    plt.rcParams.update({'font.family':'DejaVu Serif','mathtext.fontset':'stix', 'font.size':12,
                         'axes.titlesize':14,'axes.linewidth':.8,'pdf.fonttype':42})


def bars43(table, method):
    fig = plt.figure(figsize=(17.,5.4), facecolor='white')
    ax = fig.add_axes([.058,.16,.255,.64])
    for offset, group in zip((-.26,0.,.26),app3.BAR_COLORS):
        sub = table[(table.group==group)&(table['mode']<=3)].sort_values('mode')
        heights = sub[f'{method}_percent'].to_numpy()
        bars = ax.bar(np.arange(1,4)+offset,heights,width=.245,color=app3.BAR_COLORS[group],
                      edgecolor='white',linewidth=.55,label=f'{app3.LEGEND_TEXT[group]} (n={int(sub.n_samples.iloc[0]):,})')
        np.testing.assert_array_equal([b.get_height() for b in bars],heights)
    ax.set(xlabel='Eigenmode',ylabel='Contribution ratio (%)',xticks=np.arange(1,4),
           xticklabels=[rf'$u_{{{i}}}$' for i in range(1,4)],ylim=(0,62),yticks=(0,15,30,45,60))
    ax.set_axisbelow(True)
    ax.grid(axis='y',ls='--',color='.83',lw=.8)
    for t in [*ax.get_xticklabels(),ax.xaxis.label,ax.yaxis.label]:
        t.set_fontsize(t.get_fontsize()*1.5)
    for t in ax.get_xticklabels():
        t.set_fontsize(t.get_fontsize()*1.3)
    ax.legend(loc='upper right',fontsize=15*.95,frameon=True,facecolor='white',edgecolor='.8',
              handlelength=1.5,handletextpad=.5,borderpad=.35,labelspacing=.25)
    fig.canvas.draw()
    bbox=ax.get_tightbbox(fig.canvas.get_renderer()).transformed(fig.dpi_scale_trans.inverted()).padded(.1)
    stem='eigenmode_contributions_u3_ratio5pct'+('_sample_mean' if method=='sample_mean' else '')
    for ext in ['png','pdf']:
        p=RUN/f'{stem}.{ext}'
        fig.savefig(p,dpi=300,bbox_inches=bbox,facecolor='white')
        replace(p,FIG43/p.name)
    plt.close(fig)
    p=RUN/f'{stem}.csv'
    table[table['mode']<=3].to_csv(p,index=False)
    replace(p,FIG43/p.name)


def contributions(classes):
    cache = RUN/'contributions_per_sample.npz'
    if not cache.exists():
        prior = SOURCE/'same_sign_ris'
        meta = json.loads((prior/'provenance.json').read_text())
        previous = meta['class_ids']
        blocks=[]
        with np.load(prior/'per_sample.npz') as raw:
            for cid in classes:
                if cid in previous:
                    for path in [DATA/f'class_{cid}/cfg_samples/cfg/w1/final.npy',EDM/f'ris_and_initial_noise_correlation/results/cache/class_{cid:03d}_top25.npz']:
                        records=[r for r in meta['sources'] if r['path']==str(path.resolve())]
                        assert len(records)==1 and records[0]['size']==path.stat().st_size and records[0]['mtime_ns']==path.stat().st_mtime_ns
                    pos=previous.index(cid)
                    block={k:raw[k][pos*10000:(pos+1)*10000] for k in ['counts','signed','denominator','residual']}
                else:
                    block=recompute.measure(cid,DATA/f'class_{cid}/cfg_samples/cfg/w1/final.npy',EDM/f'ris_and_initial_noise_correlation/results/cache/class_{cid:03d}_top25.npz',128)
                blocks.append(block)
                print('contribution',cid,flush=True)
        np.savez_compressed(cache,class_ids=classes,**{k:np.concatenate([b[k] for b in blocks]) for k in blocks[0]})
    with np.load(cache) as raw:
        np.testing.assert_array_equal(raw['class_ids'],classes)
        table=recompute.magnitude_table(raw['counts'],raw['signed'],raw['denominator'],20)
    table.to_csv(RUN/'magnitude_contributions.csv',index=False)
    style()
    for method in ['magnitude_pooled','sample_mean']:
        result=app3.draw_bars(RUN,table=table,method=method)
        records=[]
        for group,sub in table.groupby('group',sort=False):
            v=sub.sort_values('mode')[f'{method}_percent'].to_numpy()
            for mode,val in zip(['u1','u2','u3','u4','u5','residual'],np.r_[v,100-v.sum()]):
                records.append(dict(group=group,mode=mode,n_samples=int(sub.n_samples.iloc[0]),**{f'{method}_percent':val}))
        pd.DataFrame(records).to_csv(RUN/f"{result['stem']}.csv",index=False)
        for ext in ['png','pdf','csv']:
            p=RUN/f"{result['stem']}.{ext}"
            replace(p,APP3/p.name)
        bars43(table,method)
    print(table[['group','mode','n_samples','sample_mean_percent','magnitude_pooled_percent']].to_string(index=False),flush=True)


def measured_counts(classes):
    cache=RUN/'ablation_counts.npz'
    if cache.exists():
        with np.load(cache) as raw:
            np.testing.assert_array_equal(raw['class_ids'],classes)
            return raw['counts']
    blocks=[]
    for cid in classes:
        target=RUN/f'counts_class_{cid:03d}.npz'
        if target.exists():
            with np.load(target) as raw:
                blocks.append(raw['counts'])
            continue
        paths=[DATA/f'class_{cid}/cfg_samples/cfg/w1/final.npy']+[DATA/f'class_{cid}/centered_eigenmode_ablation/w1/u{i}_removed/final.npy' for i in range(1,6)]
        counts=np.zeros((6,10000,3),dtype=np.int64)
        for state,path in enumerate(paths):
            if not path.exists():
                generated=RUN/f'generated_counts/class_{cid:03d}_u{state}.npz'
                if not generated.exists():
                    print('Awaiting',generated,flush=True)
                    return None
                with np.load(generated) as raw:
                    assert int(raw['class_idx'])==cid and int(raw['rank'])==state
                    np.testing.assert_array_equal(raw['seed_values'],np.arange(10000))
                    counts[state]=raw['counts']
                continue
            images=np.load(path,mmap_mode='r')
            assert images.shape==(10000,3,64,64)
            for start in range(0,10000,256):
                x=np.asarray(images[start:start+256],dtype=np.float32)
                assert np.isfinite(x).all()
                white,black=(x>=.95).all(1),(x<=-.95).all(1)
                counts[state,start:start+len(x)]=np.stack([m.sum((1,2)) for m in (white|black,white,black)],axis=1)
        np.testing.assert_array_equal(counts[:,:,0],counts[:,:,1:].sum(2))
        np.savez_compressed(target,counts=counts)
        blocks.append(counts)
        print('ablation counts',cid,flush=True)
    counts=np.stack(blocks,axis=1)
    with np.load(RUN/'contributions_per_sample.npz') as raw:
        np.testing.assert_array_equal(counts[0].reshape(-1,3),raw['counts'])
    np.savez_compressed(cache,counts=counts,class_ids=classes)
    return counts


def projections(classes):
    import torch
    torch.set_num_threads(1)
    result=[]
    for cid in classes:
        path=EDM/f'ris_and_initial_noise_correlation/results/raw/class_{cid:03d}.npz'
        if path.exists():
            with np.load(path) as raw:
                np.testing.assert_array_equal(raw['seed_values'],np.arange(10000))
                z=raw['z_top'].astype(np.float64)
        else:
            with np.load(EDM/f'ris_and_initial_noise_correlation/results/cache/class_{cid:03d}_top25.npz') as raw:
                basis=torch.from_numpy(np.ascontiguousarray(raw['basis'][:,:5].astype(np.float32)))
            chunks=[]
            for start in range(0,10000,128):
                noise=torch.stack([torch.randn((3,64,64),generator=torch.Generator().manual_seed(s)).flatten() for s in range(start,min(start+128,10000))])
                chunks.append((noise@basis).numpy())
            z=np.concatenate(chunks).astype(np.float64)
        assert z.shape==(10000,5) and np.isfinite(z).all()
        result.append(z)
    z=np.stack(result)
    np.save(RUN/'projections.npy',z)
    return z


def curves(classes,counts):
    z=projections(classes)
    area=counts[:,:,:,0]/4096.
    one,two=composition(counts,20)
    components=np.stack([area,area*one,area*two],axis=1)
    np.testing.assert_array_equal(components[:,1]+components[:,2],area)
    spec=importlib.util.spec_from_file_location('area_analysis',EDM/'centered_eigenmode_ablation/plot_projection_ris_area_comparison.py')
    analysis=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(analysis)
    bins,summary=analysis.summarize(z,components,500,20260913)
    bins.to_csv(RUN/'area_bins.csv',index=False)
    summary.to_csv(RUN/'area_summary.csv',index=False)
    with patch.object(app3,'BINS_PATH',RUN/'area_bins.csv'),patch.object(app3,'SUMMARY_PATH',RUN/'area_summary.csv'),patch.object(app3,'SOURCE',RUN):
        normalized,totals=app3.load_normalized(z)
    render_curves(normalized,totals,z,classes)


def render_curves(normalized,totals,z,classes):
    style()
    outputs=[]
    for rank in [4,5]:
        evidence=app3.draw_single_curve(RUN,normalized,totals,z,rank)
        normalized[normalized['rank']==rank].to_csv(RUN/f"{evidence['stem']}.csv",index=False)
        for ext in ['png','pdf','csv']:
            p=RUN/f"{evidence['stem']}.{ext}"
            outputs.append((p,APP3/p.name))
    # Reuse the current section 4.3 renderer, including its enlarged typography.
    sys.path.insert(0,str(FIG43))
    import render_enlarged_labels as enlarged
    old_reader=pd.read_csv
    table=pd.read_csv(RUN/'magnitude_contributions.csv')
    def reader(path,*args,**kwargs):
        if str(path).endswith('w1_ris_top5_magnitude_contribution_ratio5pct_area_gt10pct_with_low_ris_lt1pct.csv'):
            return table.copy()
        return old_reader(path,*args,**kwargs)
    def current_data(_):
        return normalized[normalized['rank']<=3],totals[totals['rank']<=3],z,{'totals':totals[totals['rank']<=3].to_dict('records')}
    with patch.object(enlarged,'ROOT',RUN),patch.object(enlarged,'cached_data',current_data),patch.object(pd,'read_csv',reader):
        (RUN/'_old').mkdir(exist_ok=True)
        enlarged.main()
    # The u1-u3 pooled panel and combined panel come from the same current data.
    for stem in ['normalized_ablation_u3_ratio5pct_curves','eigenmode_contributions_u3_ratio5pct',enlarged.original.COMBINED_STEM]:
        for ext in ['png','pdf']:
            p=RUN/f'{stem}.{ext}'
            outputs.append((p,FIG43/p.name))
    for suffix,frame in [('bins',normalized),('totals',totals)]:
        path=RUN/f'normalized_ablation_u3_ratio5pct_curves_{suffix}.csv'
        frame[frame['rank']<=3].to_csv(path,index=False)
        outputs.append((path,FIG43/path.name))
    assert np.prod(z.shape[:2]) == len(classes)*10000
    assert (totals.n_pairs == np.prod(z.shape[:2])).all()
    for group in ['one_sided','two_sided']:
        before=totals[totals.group==group].baseline_mean_area.to_numpy()
        np.testing.assert_allclose(before,before[0])
    for src,dst in outputs:
        assert src.is_file() and src.stat().st_size>0
    for src,dst in outputs:
        replace(src,dst)
        assert src.read_bytes()==dst.read_bytes()
    (RUN/'complete.json').write_text(json.dumps(dict(class_ids=classes,n_samples=500000,
        definition='all RGB >= .95 OR all RGB <= -.95',weight=1,bootstrap=dict(repetitions=500,seed=20260913),
        estimand='E[area * state-specific group indicator | original z_i bin] / E[baseline area * baseline group indicator]',
        ablation_area_cutoff=None,contribution_area_cutoffs=dict(high=.1,low=.01),
        minority_majority_cutoff=.05,totals=totals.to_dict('records')),indent=2)+'\n')
    print(totals.to_string(index=False),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',choices=['contributions','counts','curves','all'],default='all')
    a=p.parse_args()
    classes=discover()
    if a.stage in ['contributions','all']:
        contributions(classes)
    if a.stage in ['counts','curves','all']:
        counts=measured_counts(classes)
        if counts is not None and a.stage in ['curves','all']:
            curves(classes,counts)
        elif counts is None and a.stage in ['curves','all']:
            raise RuntimeError('Full 50-class ablation results are required before exporting curves')

if __name__=='__main__':
    main()

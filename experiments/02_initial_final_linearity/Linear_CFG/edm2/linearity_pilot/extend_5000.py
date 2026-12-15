"""Append 3,000 independent samples per class and analyze all 5,000."""
import argparse
import json
from pathlib import Path
import pickle
import time
import numpy as np
import torch
import run

HERE=Path('/path/to/workspace/Linear_CFG/edm2/linearity_pilot/extend_5000.py').parent
ROOT=HERE.parent/'linearity'
PLAN_PATH=HERE/'plan_5000.json'


def worker(plan,shard):
    started=time.time(); device=torch.device('cuda'); torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    torch.backends.cudnn.benchmark=True
    with open(plan['checkpoint'],'rb') as f:
        net=pickle.load(f)['ema'].eval().requires_grad_(False).to(device)
    assert (net.img_channels,net.img_resolution,net.label_dim)==(4,64,1000)
    print('GPU:',torch.cuda.get_device_name(),flush=True)
    for c in plan['resources']['class_assignment'][shard]:
        old=ROOT/f'class_{c}'; extra=ROOT/'additional_3000'/f'class_{c}'
        out=ROOT/'n5000'/f'class_{c}'
        if (out/'complete.json').exists():
            print('Already complete',c,flush=True); continue
        assert json.loads((old/'complete.json').read_text())['n']==2000
        out.mkdir(parents=True,exist_ok=True); extra.mkdir(parents=True,exist_ok=True)
        if not (extra/'complete.json').exists():
            if (extra/'initial_noise.npy').exists() or (extra/'final_latent.npy').exists():
                raise RuntimeError(f'Inspect incomplete generation before retry: {extra}')
            seed=202609240000+c
            assert seed != json.loads((old/'complete.json').read_text())['seed']
            gen=torch.Generator(device=device).manual_seed(seed)
            torch.save(gen.get_state(),extra/'initial_rng_state.pt')
            shape=(3000,4,64,64)
            noise=np.lib.format.open_memmap(extra/'initial_noise.npy',mode='w+',dtype='float32',shape=shape)
            final=np.lib.format.open_memmap(extra/'final_latent.npy',mode='w+',dtype='float32',shape=shape)
            t=time.time()
            for i in range(0,3000,512):
                n=min(512,3000-i); state=gen.get_state()
                eps=torch.randn((n,4,64,64),generator=gen,device=device)
                noise[i:i+n]=eps.cpu().numpy(); del eps
                gen.set_state(state)
                y=run.edm2_sample_batch(net,n,c,device,generator=gen,use_fp16=False,compute_dtype=torch.float32)
                assert torch.isfinite(y).all()
                final[i:i+n]=y.cpu().numpy(); del y
                noise.flush(); final.flush()
                print(f'class {c}: {i+n}/3000 added; elapsed {time.time()-t:.1f}s',flush=True)
            del noise,final
            meta=dict(class_id=c,n=3000,seed=seed,generation_seconds=time.time()-t,
                      gpu=torch.cuda.get_device_name(),torch_version=torch.__version__,plan=plan)
            (extra/'complete.json').write_text(json.dumps(meta,indent=2))
        inputs=[(d/'initial_noise.npy',d/'final_latent.npy') for d in [old,extra]]
        elapsed=run.analyze(out,Path(plan['statistics_root'])/f'class_{c}',c,input_pairs=inputs)
        meta=dict(class_id=c,n=5000,analysis_seconds=elapsed,
                  input_manifests=[str(d/'complete.json') for d in [old,extra]],plan=plan)
        (out/'complete.json').write_text(json.dumps(meta,indent=2))
        print(f'class {c} COMPLETE: combined n=5000; analysis={elapsed:.1f}s',flush=True)
    (ROOT/'n5000'/f'worker_{shard}.json').write_text(json.dumps(dict(wall_seconds=time.time()-started)))


def reference_plot(plan):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MultipleLocator, FormatStrFormatter
    tables=[np.genfromtxt(ROOT/'n5000'/f'class_{c}'/'metrics.csv',delimiter=',',names=True) for c in plan['classes']]
    x=np.log(np.mean([a['eigenvalue'] for a in tables],axis=0)); order=np.argsort(x)
    with plt.rc_context({'font.family':'DejaVu Sans','mathtext.fontset':'cm'}):
        fig,ax=plt.subplots(figsize=(9.83,5.34),dpi=100)
        fig.subplots_adjust(left=.056,right=.944,bottom=.165,top=.981)
        right=ax.twinx(); lines=[]
        for k,color,axis,label in [('nrmse','#d62728',ax,'NRMSE'),('r2','#1f77b4',right,'R²')]:
            values=np.asarray([a[k] for a in tables]); mean=values.mean(0)
            lo,hi=np.percentile(values,[10,90],axis=0)
            axis.fill_between(x[order],lo[order],hi[order],color=color,alpha=.18,linewidth=0)
            line,=axis.plot(x[order],mean[order],color=color,linewidth=2.8,
                           marker='o',markersize=6,markerfacecolor='white',markeredgewidth=1.8,label=label)
            lines.append(line)
            axis.set_ylim(.14,1.02); axis.set_yticks([.2,.4,.6,.8,1.])
            axis.yaxis.set_major_formatter(FormatStrFormatter('%.1f'))
            axis.tick_params(axis='y',colors=color,labelsize=14,length=7,width=1.4,pad=5)
            for spine in axis.spines.values(): spine.set_linewidth(1.5)
        ax.margins(x=.05)
        ax.set_xlabel(r'$\log\lambda_i$',fontsize=28,labelpad=3)
        ax.tick_params(axis='x',labelsize=16,length=7,width=1.4,pad=5)
        ax.xaxis.set_major_locator(MultipleLocator(.5))
        ax.xaxis.set_major_formatter(FormatStrFormatter('%.1f'))
        ax.set_axisbelow(True); ax.grid(color='#d9d9d9',linewidth=1.1,alpha=.8)
        ax.spines['left'].set_color('#d62728'); right.spines['right'].set_color('#1f77b4')
        leg=ax.legend(handles=lines,loc='upper left',ncol=2,frameon=True,fontsize=16,
                      handlelength=1.5,columnspacing=.9,borderpad=.25,handletextpad=.7)
        leg.get_frame().set_edgecolor('#cccccc'); leg.get_frame().set_linewidth(2.5)
        for suffix in ['png','pdf','svg']:
            fig.savefig(ROOT/f'b_projection_linearity.{suffix}',dpi=100)
        plt.close(fig)
    metadata={'samples_per_class':5000,'classes':plan['classes'],'x':'natural log of mean eigenvalue by rank',
              'curves':'equal-weight class means','shading':'class 10th–90th percentiles',
              'reference':'paper/figures/4.1/b_projection_linearity.png',
              'annotations_and_arrows':False,'metrics':'n5000/all_metrics.csv'}
    (ROOT/'b_projection_linearity.json').write_text(json.dumps(metadata,indent=2))


def aggregate(plan):
    run.aggregate(plan)
    reference_plot(plan)
    root=ROOT/'n5000'
    rows=['# EDM2 w=1: 5,000 samples per class','',
          'Generated an additional 3,000 independent samples for each of ten classes; combined with the original 2,000 samples per class. Total: 50,000 samples. Existing pilot arrays and results are preserved.', '',
          'The figure ../b_projection_linearity.png follows the supplied reference style: red NRMSE, blue R², white-centered circle markers, dual matched y axes, log eigenvalue x axis, class 10th–90th percentile shading, and a two-column legend. Explanatory text and arrows are omitted.', '',
          'The shaded band reports class variability. Pointwise 95% paired-bootstrap confidence intervals are available in the CSV files and class_mean_linearity.png. Confidence intervals condition on the existing mean and covariance estimates.', '',
          '| Rank | Mean R² | Mean NRMSE |','|---:|---:|---:|']
    a=np.genfromtxt(root/'class_mean_metrics.csv',delimiter=',',names=True)
    for i in [0,4,9,19,49]: rows.append(f"| {i+1} | {a['r2'][i]:.4f} | {a['nrmse'][i]:.4f} |")
    rows+=['','Inputs: ../class_*/{initial_noise,final_latent}.npy (2,000 samples) and ../additional_3000/class_*/{initial_noise,final_latent}.npy (3,000 samples). Combined projections and all metrics are stored under this n5000 directory.','']
    (root/'REPORT.md').write_text('\n'.join(rows))
    print('Reference-style figure saved:',ROOT/'b_projection_linearity.png',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--shard',type=int,choices=range(3)); p.add_argument('--aggregate',action='store_true')
    args=p.parse_args(); plan=json.loads(PLAN_PATH.read_text())
    if args.aggregate: aggregate(plan)
    elif args.shard is not None: worker(plan,args.shard)
    else: p.error('Specify --shard or --aggregate')

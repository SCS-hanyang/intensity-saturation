"""Approved EDM2 conditional latent pilot; generation, paired metrics, bootstrap."""
import argparse
import csv
import json
import os
from pathlib import Path
import pickle
import sys
import time

import numpy as np
import torch

HERE = Path('/path/to/workspace/Linear_CFG/edm2/linearity_pilot/run.py').parent
sys.path.insert(0, str(HERE.parent))
from compute_class_stats_edm2 import edm2_sample_batch


def schedule():
    t = (80 ** (1 / 7) + np.arange(32) / 31 * (.002 ** (1 / 7) - 80 ** (1 / 7))) ** 7
    return np.r_[t, 0.]


def gains(lam):
    ts = schedule()
    b = np.ones_like(lam)
    for j, (s, t) in enumerate(zip(ts[:-1], ts[1:])):
        d = s / (lam + s*s) * b
        out = b + (t-s)*d
        if j < 31:
            out = b + .5*(t-s)*(d + t/(lam+t*t)*out)
        b = out
    return b, np.sqrt(lam/(lam+80**2))


def stats(a, b, p, weights=None):
    if weights is None:
        avg = lambda x: x.mean(axis=0)
    else:
        avg = lambda x: weights @ x / a.shape[0]
    ma, mb = avg(a), avg(b)
    va, vb = avg(a*a)-ma*ma, avg(b*b)-mb*mb
    cov = avg(a*b)-ma*mb
    return {'r2': cov**2/(va*vb),
            'nrmse': np.sqrt(avg((p-b)**2)/avg(b*b)),
            'slope': cov/va, 'intercept': mb-cov/va*ma,
            'bias': avg(p-b)}


def bootstrap(a, b, p, seed):
    rng = np.random.default_rng(seed)
    output = {k: [] for k in stats(a,b,p)}
    for start in range(0,2000,100):
        w = rng.multinomial(len(a), np.full(len(a),1/len(a)), size=100).astype(np.float64)
        for k,v in stats(a,b,p,w).items():
            output[k].append(v)
    return {k: np.concatenate(v) for k,v in output.items()}


def write_csv(path, fields):
    with path.open('w') as f:
        w=csv.writer(f); w.writerow(fields)
        w.writerows(zip(*fields.values()))


def plot(path, lam, metrics, bands=None, spread=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(8,4.8)); right=ax.twinx()
    order=np.argsort(lam); x=np.log(lam[order])
    for k,color,axis in [('nrmse','tab:red',ax),('r2','tab:blue',right)]:
        axis.plot(x,metrics[k][order],color=color,label=k.upper())
        if bands is not None:
            lo,hi=bands[k]
            axis.fill_between(x,lo[order],hi[order],alpha=.2,color=color)
        if spread is not None:
            lo,hi=spread[k]
            axis.plot(x,lo[order],':',color=color,alpha=.55)
            axis.plot(x,hi[order],':',color=color,alpha=.55)
        axis.set_ylabel('NRMSE' if k == 'nrmse' else r'$R^2$',color=color)
    ax.set_ylim(0, 1.05); right.set_ylim(0, 1.05)
    ax.set_xlabel('log eigenvalue (natural logarithm)'); ax.grid(alpha=.2)
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    handles=[Line2D([],[],color='tab:red',label='NRMSE'),
             Line2D([],[],color='tab:blue',label=r'$R^2$'),
             Patch(facecolor='gray',alpha=.2,label='95% sampling CI')]
    if spread is not None:
        handles.append(Line2D([],[],color='gray',linestyle=':',label='Class 10–90%'))
    ax.legend(handles=handles,loc='upper left',fontsize=9)
    fig.tight_layout(); fig.savefig(path,dpi=180); fig.savefig(path.with_suffix('.pdf')); plt.close(fig)


def analyze(out, source, class_id, input_pairs=None):
    start=time.time()
    mu=torch.load(source/'mean.pt',map_location='cpu',weights_only=True,mmap=True).numpy().astype(np.float64)
    obj=torch.load(source/'covariance.pt',map_location='cpu',weights_only=True,mmap=True)
    order=torch.argsort(obj[1],descending=True)[:50]
    u=obj[0][:,order].numpy().astype(np.float64)
    lam=obj[1][order].numpy().astype(np.float64)
    assert mu.shape==(16384,) and u.shape==(16384,50)
    assert np.all(lam>0) and np.max(np.abs(u.T@u-np.eye(50)))<1e-4
    del obj
    if input_pairs is None:
        input_pairs=[(out/'initial_noise.npy',out/'final_latent.npy')]
    aa=[]; bb=[]
    for noise_path, final_path in input_pairs:
        noise=np.load(noise_path,mmap_mode='r')
        final=np.load(final_path,mmap_mode='r')
        assert noise.shape == final.shape and noise.shape[1:] == (4,64,64)
        aa.append(noise.reshape(len(noise),-1) @ u)
        bb.append(final.reshape(len(final),-1) @ u - mu@u)
    a=np.concatenate(aa); b=np.concatenate(bb)
    gh,go=gains(lam)
    p=(80*a-mu@u)*gh
    po=(80*a-mu@u)*go
    assert all(np.isfinite(v).all() for v in [a,b,p,po])
    point=stats(a,b,p); boot=bootstrap(a,b,p,901_000+class_id)
    fields={'rank':np.arange(1,51),'eigenvalue':lam}
    bands={}
    for k,v in point.items():
        lo,hi=np.quantile(boot[k],[.025,.975],axis=0)
        fields[k]=v; fields[k+'_ci_low']=lo; fields[k+'_ci_high']=hi
        bands[k]=(lo,hi)
    fields.update(predicted_slope=80*gh,predicted_intercept=-(mu@u)*gh,
                  heun_gain=gh,ode_gain=go,ode_nrmse=stats(a,b,po)['nrmse'])
    write_csv(out/'metrics.csv',fields)
    np.savez(out/'projections.npz',a=a,b=b,predicted=p,predicted_ode=po,eigenvalues=lam)
    np.savez(out/'bootstrap.npz',**boot)
    plot(out/'linearity.png',lam,point,bands)
    return time.time()-start


def worker(plan, shard):
    started=time.time(); device=torch.device('cuda')
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    torch.backends.cudnn.benchmark=True
    print('GPU:',torch.cuda.get_device_name(), 'torch:',torch.__version__,flush=True)
    with open(plan['checkpoint'],'rb') as f:
        net=pickle.load(f)['ema'].eval().requires_grad_(False).to(device)
    assert (net.img_channels,net.img_resolution,net.label_dim)==(4,64,1000)
    root=Path(plan['output_root']); root.mkdir(parents=True,exist_ok=True)
    for c in plan['resources']['class_assignment'][shard]:
        out=root/f'class_{c}'
        if (out/'complete.json').exists():
            print('Completed class, skipping:',c,flush=True); continue
        out.mkdir(exist_ok=True)
        if (out/'initial_noise.npy').exists() or (out/'final_latent.npy').exists():
            raise RuntimeError(f'Incomplete existing output requires inspection: {out}')
        seed=202609230000+c
        gen=torch.Generator(device=device).manual_seed(seed)
        torch.save(gen.get_state(),out/'initial_rng_state.pt')
        shape=(2000,4,64,64)
        noise=np.lib.format.open_memmap(out/'initial_noise.npy',mode='w+',dtype='float32',shape=shape)
        final=np.lib.format.open_memmap(out/'final_latent.npy',mode='w+',dtype='float32',shape=shape)
        t=time.time()
        for i in range(0,2000,512):
            n=min(512,2000-i)
            state=gen.get_state()
            eps=torch.randn((n,4,64,64),generator=gen,device=device)
            noise[i:i+n]=eps.cpu().numpy(); del eps
            gen.set_state(state)
            result=edm2_sample_batch(net,n,c,device,generator=gen,use_fp16=False,compute_dtype=torch.float32)
            assert torch.isfinite(result).all()
            final[i:i+n]=result.cpu().numpy(); del result
            noise.flush(); final.flush()
            print(f'class {c}: {i+n}/2000; elapsed {time.time()-t:.1f}s',flush=True)
        generation_seconds=time.time()-t
        del noise,final
        analysis_seconds=analyze(out,Path(plan['statistics_root'])/f'class_{c}',c)
        metadata=dict(class_id=c,n=2000,seed=seed,generation_seconds=generation_seconds,
                      analysis_seconds=analysis_seconds,gpu=torch.cuda.get_device_name(),
                      torch_version=torch.__version__,plan=plan)
        (out/'complete.json').write_text(json.dumps(metadata,indent=2))
        print(f'class {c} COMPLETE; generation={generation_seconds:.1f}s analysis={analysis_seconds:.1f}s',flush=True)
    (root/f'worker_{shard}.json').write_text(json.dumps(dict(wall_seconds=time.time()-started,shard=shard)))


def aggregate(plan):
    root=Path(plan['output_root'])
    points=[]; boots=[]; metas=[]; rows=[]
    for c in plan['classes']:
        out=root/f'class_{c}'
        metas.append(json.loads((out/'complete.json').read_text()))
        table=np.genfromtxt(out/'metrics.csv',delimiter=',',names=True)
        points.append(table); boots.append(dict(np.load(out/'bootstrap.npz')))
        with (out/'metrics.csv').open() as f:
            for r in csv.DictReader(f): rows.append({'class':c,**r})
    with (root/'all_metrics.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]); writer.writeheader(); writer.writerows(rows)
    lam=np.mean([p['eigenvalue'] for p in points],axis=0)
    mean={k:np.mean([p[k] for p in points],axis=0) for k in ['r2','nrmse']}
    bands={k:np.quantile(np.mean([b[k] for b in boots],axis=0),[.025,.975],axis=0) for k in mean}
    spread={k:np.quantile([p[k] for p in points],[.1,.9],axis=0) for k in mean}
    plot(root/'class_mean_linearity.png',lam,mean,bands,spread)
    fields={'rank':np.arange(1,51),'mean_eigenvalue':lam}
    for k in mean:
        fields.update({k:mean[k],k+'_ci_low':bands[k][0],k+'_ci_high':bands[k][1],
                       k+'_class_p10':spread[k][0],k+'_class_p90':spread[k][1]})
    write_csv(root/'class_mean_metrics.csv',fields)
    summary={'n_total':sum(m['n'] for m in metas),'classes':metas,'storage_bytes':sum(p.stat().st_size for p in root.rglob('*') if p.is_file()),
             'mean_r2_rank1':float(mean['r2'][0]),'mean_r2_rank50':float(mean['r2'][-1]),
             'mean_nrmse_rank1':float(mean['nrmse'][0]),'mean_nrmse_rank50':float(mean['nrmse'][-1]),
             'max_class_r2_ci_halfwidth':float(max(np.max((p['r2_ci_high']-p['r2_ci_low'])/2) for p in points)),
             'max_class_nrmse_ci_halfwidth':float(max(np.max((p['nrmse_ci_high']-p['nrmse_ci_low'])/2) for p in points))}
    (root/'summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps({k:v for k,v in summary.items() if k!='classes'},indent=2))


def self_test():
    rng=np.random.default_rng(5); a=rng.normal(size=(2000,3)); b=2*a+1
    got=stats(a,b,b)
    assert np.allclose(got['r2'],1) and np.allclose(got['nrmse'],0)
    assert np.allclose(got['slope'],2) and np.allclose(got['intercept'],1)
    w=rng.multinomial(2000,np.full(2000,1/2000),size=3)
    assert np.allclose(stats(a,b,b,w)['r2'],1)
    lam=np.array([.1,1,10]); gh,go=gains(lam)
    assert np.all(gh>0) and np.max(np.abs(gh/go-1))<.1
    print('Self-test passed: paired metrics, bootstrap weights, Gaussian gains.')


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--shard',type=int,choices=range(3))
    p.add_argument('--aggregate',action='store_true'); p.add_argument('--self-test',action='store_true')
    args=p.parse_args()
    plan=json.loads((HERE.parent/'linearity_pilot_plan.json').read_text())
    if args.self_test: self_test()
    elif args.aggregate: aggregate(plan)
    elif args.shard is not None: worker(plan,args.shard)
    else: p.error('Select --shard, --aggregate, or --self-test')

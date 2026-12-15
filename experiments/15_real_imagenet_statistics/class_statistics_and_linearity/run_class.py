"""Paired real/generated-moment analysis of fixed held-out no-guidance outputs.

No network evaluations. Real covariance retains its entire empirical support;
the saturation predictor is NOT truncated to the 50 coefficient-analysis modes.
"""
import argparse
import hashlib
import json
import os
import socket
import time
from pathlib import Path

import numpy as np
import scipy.linalg
import torch

ROOT = Path(__file__).resolve().parents[1]
D = 3 * 64 * 64


def write_json(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2) + '\n')
    tmp.replace(path)


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(8 * 1024**2), b''):
            h.update(b)
    return h.hexdigest()


def schedule():
    s = (80.**(1/7) + torch.arange(32, dtype=torch.float64) / 31 *
         (.002**(1/7) - 80.**(1/7)))**7
    return torch.cat([s, torch.zeros(1, dtype=torch.float64)])


def gains(lam):
    l = torch.from_numpy(lam).double()
    b = torch.ones_like(l)
    s = schedule()
    for j in range(32):
        t, nxt = s[j:j+2]
        deriv = t / (l + t*t) * b
        new = b + (nxt-t)*deriv
        if j < 31:
            new = b + (nxt-t)*.5*(deriv + nxt/(l+nxt*nxt)*new)
        b = new
    return b.numpy(), np.sqrt(lam/(lam+80.**2))


def make_noise(seeds):
    return torch.stack([torch.randn((3,64,64), dtype=torch.float32,
        generator=torch.Generator(device='cpu').manual_seed(int(s))).reshape(-1)
        for s in seeds])


def metrics(q, a, mu_proj, lam):
    h, o = gains(lam)
    p = h*(80*q-mu_proj)
    po = o*(80*q-mu_proj)
    qc, ac = q-q.mean(0), a-a.mean(0)
    cross = (qc*ac).sum(0)
    slope = cross/(qc*qc).sum(0)
    return dict(r2_q=cross**2/((qc*qc).sum(0)*(ac*ac).sum(0)),
        nrmse=np.sqrt(np.mean((p-a)**2,0)/np.mean(a*a,0)),
        nrmse_ode=np.sqrt(np.mean((po-a)**2,0)/np.mean(a*a,0)),
        slope_q=slope, intercept_q=a.mean(0)-slope*q.mean(0),
        gain_heun=h, gain_ode=o, mu_proj=mu_proj, eigenvalues=lam)


def masks(x):
    im = x.reshape(-1,3,64,64)
    w, b = (im > .95).all(1), (im < -.95).all(1)
    return {'signed': w | b, 'absolute': (im.abs() > .95).all(1),
            'white': w, 'black': b}


def real_basis(c, covroot, out):
    cache = covroot/'cache'/f'train_{c:03d}.npy'
    refpath = covroot/'results'/f'class_{c:03d}'/'statistics.npz'
    ref = np.load(refpath)
    raw = np.load(cache, mmap_mode='r')
    x = torch.tensor(np.asarray(raw), device='cuda', dtype=torch.float64)/127.5-1
    n = len(x)
    mu = x.mean(0)
    x -= mu
    # N-by-N Gram avoids constructing a D-by-D real covariance. The resulting
    # thin basis represents every positive empirical eigenmode, including its
    # exact zero-gain complement in the endpoint ODE solution.
    gram = (x@x.T/n).cpu().numpy()
    vals, vecs = scipy.linalg.eigh(gram, driver='evd', check_finite=True)
    keep = vals > vals[-1]*1e-12
    vals, vecs = vals[keep][::-1].copy(), vecs[:,keep][:,::-1].copy()
    u = x.T@torch.from_numpy(vecs).to('cuda')
    u /= torch.from_numpy(np.sqrt(n*vals)).to('cuda')
    mean = mu.cpu().numpy()
    ud = u.cpu().numpy()
    # Align saved leading directions for readable paired coefficient checks.
    for j in range(11):
        if np.dot(ud[:,j], ref['real_vectors'][:,j]) < 0:
            ud[:,j] *= -1
    align = np.abs(np.sum(ud[:,:11]*ref['real_vectors'], axis=0))
    np.testing.assert_allclose(mean, ref['real_mean'], atol=2e-13, rtol=0)
    np.testing.assert_allclose(vals[:11], ref['real_values'], atol=1e-8, rtol=1e-9)
    assert align.min() > 1-1e-7, align
    assert 50 <= len(vals) <= n-1, (n, len(vals))  # Repeated/dependent training images may reduce rank.
    trace_error = abs(vals.sum()-float(ref['real_trace']))/float(ref['real_trace'])
    assert trace_error < 1e-10
    orth = float(np.max(np.abs(ud.T@ud-np.eye(len(vals)))))
    assert orth < 1e-7, orth
    np.savez(out/'real_basis.npz', mean=mean, eigenvalues=vals,
             vectors=ud.astype(np.float32), n=n)
    check = dict(n=n, rank=len(vals), gram_eigenvalue_cutoff_relative=1e-12,
                 top11_reference_cosines=align.tolist(), trace_relative_error=trace_error,
                 orthogonality_max_error=orth, cache_sha256=digest(cache),
                 reference_sha256=digest(refpath))
    del x,u,mu
    return mean.astype(np.float32), ud.astype(np.float32), vals, check


@torch.inference_mode()
def evaluate(source, mean, basis, eig, final, noise, out, batch, prior):
    n, k = len(final), 50
    mu = torch.from_numpy(mean).cuda()
    u = torch.from_numpy(basis).cuda()
    gain = torch.from_numpy(np.sqrt(np.maximum(eig,0)/(np.maximum(eig,0)+6400))).float().cuda()
    mu_proj = (mu@u[:,:k]).double().cpu().numpy()
    q, a = np.empty((n,k)), np.empty((n,k))
    counts = {f'{mask}_{kind}':np.zeros(n,dtype=np.int64)
              for mask in ('signed','absolute') for kind in ('actual','predicted','intersection')}
    counts.update(white=np.zeros(n,dtype=np.int64),black=np.zeros(n,dtype=np.int64))
    numeric = {}
    for start in range(0,n,batch):
        stop = min(start+batch,n)
        eps = noise[start:stop].cuda()
        actual = torch.from_numpy(np.array(final[start:stop],dtype=np.float32)).cuda().reshape(-1,D)
        assert bool(torch.isfinite(actual).all())
        q[start:stop] = (eps@u[:,:k]).double().cpu().numpy()
        a[start:stop] = ((actual-mu)@u[:,:k]).double().cpu().numpy()
        prediction = (((eps*80-mu)@u)*gain)@u.T+mu
        am, pm = masks(actual), masks(prediction)
        for mask in ('signed','absolute'):
            for kind,value in [('actual',am[mask]),('predicted',pm[mask]),
                               ('intersection',am[mask]&pm[mask])]:
                counts[f'{mask}_{kind}'][start:stop] = value.sum((1,2)).cpu().numpy()
        counts['white'][start:stop] = am['white'].sum((1,2)).cpu().numpy()
        counts['black'][start:stop] = am['black'].sum((1,2)).cpu().numpy()
        if start == 0:
            # Independent CPU float64 check of the complete spectral prediction.
            z = noise[:4].numpy().astype(np.float64)*80-mean.astype(np.float64)
            ub = basis.astype(np.float64)
            expected = ((z@ub)*np.sqrt(np.maximum(eig,0)/(np.maximum(eig,0)+6400)))@ub.T+mean
            observed = prediction[:4].cpu().numpy()
            err = float(np.max(np.abs(expected-observed)))
            assert err < 1e-4, (source,err)
            numeric['float32_prediction_max_error_vs_cpu_float64_4_samples'] = err
            numeric['threshold_channel_flips_4_samples'] = int(np.count_nonzero(
                (np.abs(expected)>.95) != (np.abs(observed)>.95)))
            del ub,z,expected,observed
        if (start//batch)%10 == 0:
            print(json.dumps(dict(source=source,completed=stop,total=n)),flush=True)
    m = metrics(q,a,mu_proj,eig[:k])
    if prior is not None:
        old = np.load(prior/'coeffs.npz')
        for key,value in [('alignment',q),('coeff_gen',a)]:
            err = float(np.max(np.abs(value-old[key])))
            numeric[f'archived_{key}_max_error'] = err
            np.testing.assert_allclose(value,old[key],atol=2e-4,rtol=2e-5)
        oldm = np.load(prior/'metrics.npz')
        for key in ('r2_q','nrmse','nrmse_ode'):
            err = float(np.max(np.abs(m[key]-oldm[key])))
            numeric[f'archived_{key}_max_error'] = err
            assert err < 2e-6, (key,err)
    np.savez(out/f'{source}_metrics.npz',**m)
    np.savez(out/f'{source}_coefficients.npz',seeds=np.arange(50000,60000),alignment=q,coeff_gen=a)
    np.savez(out/f'{source}_saturation.npz',seeds=np.arange(50000,60000),**counts)
    del mu,u,gain
    torch.cuda.empty_cache()
    return numeric


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--class-index',type=int)
    parser.add_argument('--batch-size',type=int,default=256)
    args = parser.parse_args()
    m = json.loads((ROOT/'manifest.json').read_text())
    c = args.class_index if args.class_index is not None else m['classes'][int(os.environ['SLURM_ARRAY_TASK_ID'])]
    assert c in m['classes']
    out = ROOT/'results'/f'class_{c:03d}'; out.mkdir(parents=True,exist_ok=True)
    if (out/'complete.json').exists():
        print('Already complete',c,flush=True); return
    started = time.perf_counter()
    torch.set_num_threads(6)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    assert torch.cuda.get_device_capability()[0] >= 10
    ind, covroot = Path(m['evaluation_root']),Path(m['real_statistics_root'])
    prior = ind/'results'/f'class_{c:03d}'
    complete = json.loads((prior/'complete.json').read_text())
    assert complete['seed_start']==50000 and complete['completed_samples']==10000
    seeds = np.load(prior/'coeffs.npz')['seeds']
    np.testing.assert_array_equal(seeds,np.arange(50000,60000))
    final = np.load(prior/'final.npy',mmap_mode='r')
    assert final.shape==(10000,3,64,64) and final.dtype==np.float16
    noise = make_noise(seeds)
    mean,basis,eig,realcheck = real_basis(c,covroot,out)
    print('REAL BASIS '+json.dumps(realcheck),flush=True)
    checks = {'real_basis':realcheck}
    checks['real_numeric'] = evaluate('real',mean,basis,eig,final,noise,out,args.batch_size,None)
    del mean,basis,eig
    statroot = Path(m['statistics_root'])/f'class_{c}'
    mean = torch.load(statroot/'mean.pt',map_location='cpu',weights_only=True).reshape(-1).float().numpy()
    assert digest(statroot/'mean.pt')==complete['mean_sha256']
    obj = torch.load(statroot/'covariance.pt',map_location='cpu',weights_only=False,mmap=True)
    basis, eig = obj[0].float().numpy(),obj[1].reshape(-1).double().numpy()
    assert basis.shape==(D,D) and eig.min()>=-1e-7 and np.all(np.diff(eig)<=0)
    ref = np.load(prior/'basis.npz')
    np.testing.assert_array_equal(basis[:,:50],ref['u_top'])
    np.testing.assert_array_equal(eig[:50],ref['lam_top'])
    checks['generated_numeric'] = evaluate('generated',mean,basis,eig,final,noise,out,args.batch_size,prior)
    realcounts=np.load(out/'real_saturation.npz'); gencounts=np.load(out/'generated_saturation.npz')
    for key in ('seeds','signed_actual','absolute_actual','white','black'):
        np.testing.assert_array_equal(realcounts[key],gencounts[key])
    checks['passed']=True
    write_json(out/'validation.json',checks)
    meta=dict(class_idx=c, samples=10000, seed_start=50000,seed_end=59999,
        elapsed_seconds=time.perf_counter()-started,host=socket.gethostname(),
        gpu=torch.cuda.get_device_name(),job_id=os.environ.get('SLURM_JOB_ID'),
        batch_size=args.batch_size,torch=torch.__version__,numpy=np.__version__,scipy=scipy.__version__,
        code_sha256=digest(Path(__file__)),source_final=str(prior/'final.npy'),
        source_final_sha256=digest(prior/'final.npy'),source_complete_sha256=digest(prior/'complete.json'),
        generated_mean_sha256=digest(statroot/'mean.pt'),
        generated_covariance_sha256=digest(statroot/'covariance.pt'),
        peak_memory_gib=torch.cuda.max_memory_allocated()/2**30,validation_passed=True)
    write_json(out/'complete.json',meta)
    print('COMPLETE '+json.dumps(meta),flush=True)


if __name__=='__main__':
    main()

"""Dense posterior-integrated covariance; leading six eigenpairs without a full SVD."""
import argparse,json,time
import numpy as np
import torch
from scipy.sparse.linalg import LinearOperator,eigsh
import experiment as e

@torch.inference_mode()
def main():
    p=argparse.ArgumentParser();p.add_argument('--n',type=int,required=True);p.add_argument('--part',choices=['full','even','odd'],required=True);a=p.parse_args()
    sig=e.check();hw=e.hw();torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    out=e.ROOT/'statistics'/f'n{a.n}'/a.part;out.mkdir(parents=True,exist_ok=True)
    if (out/'complete.json').exists():
        assert json.loads((out/'complete.json').read_text())['signature']==sig
        return
    start=time.time();n=0
    sx=torch.zeros(e.D,device='cuda',dtype=torch.float64)
    sv=torch.zeros_like(sx);sxx=torch.zeros((e.D,e.D),device='cuda',dtype=torch.float64)
    validation=[]
    for bi,(lo,hi) in enumerate(e.blocks(a.n)):
        cp=e.cache_path(lo,hi);meta=json.loads(cp.with_suffix('.json').read_text())
        assert meta['signature']==sig and meta['sha256']==e.sha(cp)
        z=np.load(cp);mm=z['mean'];vv=z['posterior_var_sum']
        assert mm.shape==(hi-lo,e.D)
        if a.part!='full':
            parity=0 if a.part=='even' else 1
            mm=mm[np.arange(lo,hi)%2==parity];vv=vv[parity]
        else:vv=vv.sum(0)
        x=torch.from_numpy(mm).cuda();xx=x.T@x
        if bi in [0,10]:
            j=torch.linspace(0,e.D-1,32,device='cuda').long()
            exact=x[:,j].double().T@x[:,j].double();observed=xx[j[:,None],j[None,:]].double()
            err=float((observed-exact).abs().max()/exact.abs().max().clamp_min(1e-30))
            assert err<3e-6,err
            validation.append(dict(block=bi,cpu_style_float64_product_relative_error=err))
        sx+=x.double().sum(0);sxx+=xx.double();sv+=torch.from_numpy(vv).cuda();n+=len(x)
        del x,xx
        if bi%50==0:print(json.dumps(dict(stage='moments',target=a.n,part=a.part,n=n,seconds=time.time()-start)),flush=True)
    assert n==(a.n if a.part=='full' else a.n//2)
    mu=sx/n;sxx/=n;sxx-=torch.outer(mu,mu);sxx.diagonal().add_(sv/n)
    assert bool(torch.isfinite(sxx).all())
    def mv(v):return (sxx@torch.from_numpy(np.array(v,dtype=np.float64)).cuda()).cpu().numpy()
    op=LinearOperator((e.D,e.D),matvec=mv,dtype=np.float64)
    lam,u=eigsh(op,k=6,which='LA',tol=1e-10,ncv=32,v0=np.random.default_rng(20261109).normal(size=e.D))
    lam=lam[::-1].copy();u=u[:,::-1].copy()
    residual=np.linalg.norm(mv(u)-u*lam,axis=0)/lam
    orth=float(np.max(np.abs(u.T@u-np.eye(6))))
    assert residual.max()<1e-8 and orth<1e-9 and lam.min()>0
    # Orient signs reproducibly; stopping and matching remain sign-invariant.
    for i in range(6):
        if u[np.argmax(np.abs(u[:,i])),i]<0:u[:,i]*=-1
    np.savez(out/'basis_top6.npz',mean=mu.cpu().numpy(),eigenvalues=lam,vectors=u,n=n,posterior_variance=(sv/n).cpu().numpy())
    if a.part=='full':np.save(out/'covariance.npy',sxx.cpu().numpy())
    e.atomic(out/'complete.json',dict(signature=sig,n=n,target=a.n,part=a.part,hardware=hw,
            eigen_residual=residual.tolist(),orthogonality_max_error=orth,numeric_checks=validation,
            covariance_trace=float(sxx.diagonal().sum()),posterior_variance_trace=float(sv.sum()/n),
            seconds=time.time()-start,basis_sha256=e.sha(out/'basis_top6.npz')))

if __name__=='__main__':main()

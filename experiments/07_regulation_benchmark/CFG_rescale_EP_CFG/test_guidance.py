"""Check operator identities, robust energy, batch independence and sharding."""
import json
import os
import experiment as c
import torch
from guidance import Guidance

def main():
    torch.set_num_threads(4);torch.manual_seed(123)
    dev='cuda' if torch.cuda.is_available() else 'cpu'
    x,u=[torch.randn(3,4,64,64,device=dev) for _ in range(2)]
    cfg=Guidance(c.pilots()[0])(x,u)
    assert torch.equal(cfg,u.double()+4*(x.double()-u.double()))
    task=dict(c.pilots()[1],phi=0.)
    assert torch.equal(Guidance(task)(x,u),cfg)
    full=Guidance(dict(task,phi=1.))(x,u)
    torch.testing.assert_close(full.std((1,2,3)),x.double().std((1,2,3)))
    for task in c.pilots():
        op=Guidance(task);out=op(x,u)
        torch.testing.assert_close(out,torch.cat([op(x[i:i+1],u[i:i+1]) for i in range(3)]))
        assert torch.isfinite(op(torch.zeros_like(x),torch.zeros_like(u))).all()
        if task['kind']=='epcfg':
            before=op.energy(x,45,55);after=op.energy(out,45,55)
            torch.testing.assert_close(before,after,atol=1e-4,rtol=2e-5)
            # Constant-valued input checks ties and squared-value (not signed) quantiles.
            torch.testing.assert_close(op(torch.ones_like(x),torch.zeros_like(x)),torch.ones_like(x).double())
        else:
            torch.testing.assert_close(Guidance(dict(task,weight=1.))(x,u),x.double())
    tiny=torch.tensor([[-4.,-2.,-1.,1.,3.]],device=dev).reshape(1,1,1,5)
    # Sorted squares are 1,1,4,9,16; 45th/55th quantiles bracket only 4.
    assert float(Guidance.energy(tiny,45,55))==4.
    for stage in ['pilot','full']:
        values=c.rows(stage);n=1 if stage=='pilot' else 3
        blocks=[b for s in range(n) for b in c.batches_for_shard(values,s,n)]
        indices=[int(r['index']) for b in blocks for r in b]
        assert sorted(indices)==list(range(len(values))) and len(set(indices))==len(values)
        for b in blocks: assert [int(r['index']) for r in b]==list(range(int(b[0]['index']),int(b[0]['index'])+len(b)))
    assert {r['noise_seed'] for r in c.rows('pilot')}.isdisjoint({r['noise_seed'] for r in c.rows('full')})
    # Integration: both Heun calls use guidance, actual r=5 damping is finite.
    import generate_50k_variants as gen
    import analyze_black_bg_real_edm2 as base
    class Net:
        label_dim=1000
        def __init__(self,scale):self.scale=scale
        def __call__(self,z,sigma,labels,**kw):return z*self.scale
    schedule=base.build_sigma_schedule(32,.002,80.,7.,device=torch.device(dev))
    active=list(range(1,32))
    for task in [c.pilots()[1],c.pilots()[3]]:
        op=Guidance(task)
        damping=gen.CubicPCDamping(str(c.BASIS),2.5,torch.device(dev),16384,schedule,active)
        z=gen.sample_batch(Net(.1),Net(.05),x,[0,1,2],schedule,op,frozenset(active),damping)
        assert op.calls==63 and damping.selected==list(range(5)) and torch.isfinite(z).all()
    result=dict(passed=True,device=dev,torch=torch.__version__,checks=['CFG identity','phi zero/one',
        'robust energy preservation','zero and constant inputs','squared percentiles','batch independence',
        'disjoint pilot seeds','complete nonoverlapping batch shards','Heun 63 calls with r5 z2.5 damping'])
    c.atomic_json(c.HERE/f'test_{dev}_{os.getenv("SLURM_JOB_ID","local")}.json',result)
    print(json.dumps(result))

if __name__=='__main__':main()

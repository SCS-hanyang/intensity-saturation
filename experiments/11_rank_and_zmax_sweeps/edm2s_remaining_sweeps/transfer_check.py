"""Check the frozen batch on the destination GPU before allowing continuation."""
import argparse
import numpy as np
import torch
import common as c
from runtime import Runtime
from benchmark import delta

def main():
    p=argparse.ArgumentParser();p.add_argument('--shard',type=int,required=True);p.add_argument('--hardware',required=True);a=p.parse_args()
    c.install_signals();c.check_protocol();rt=Runtime();checks=[]
    for method in c.METHODS[a.shard::3]:
        c.checkpoint_boundary();batch=c.selection(method)['batch']
        ref=torch.load(c.ROOT/'benchmark'/f'b{batch}_{method}_reference.pt',map_location='cpu',weights_only=True)
        rows=ref['rows'];task=c.tasks(method)[29]
        result=torch.cat([rt.sample(method,rows[i:i+batch],task) for i in range(0,len(rows),batch)])
        d=delta(result.cpu(),ref['latents']);pixels=rt.decode(result)
        pd=np.abs(pixels.astype(np.int16)-ref['pixels'].numpy().astype(np.int16))
        d.update(pixel_mean_abs=float(pd.mean()),pixel_max_abs=int(pd.max()))
        passed=d['relative_rmse']<=.001 and d['pixel_mean_abs']<=.1 and d['pixel_max_abs']<=3
        checks.append(dict(method=method,batch=batch,delta=d,passed=passed))
    c.atomic_json(c.ROOT/'transfers'/f'{a.hardware}_{a.shard}.json',dict(checks=checks,gpu=torch.cuda.get_device_name(),selection_sha256=c.sha(c.ROOT/'selection.json')))
    assert all(x['passed'] for x in checks), 'Destination GPU numerical check failed; production remains blocked'

if __name__=='__main__':main()

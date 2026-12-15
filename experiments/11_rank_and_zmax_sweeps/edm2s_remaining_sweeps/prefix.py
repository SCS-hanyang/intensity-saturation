"""One-time common interval prefix; same fixed batch grouping as production."""
import argparse
import os
import common as c
import torch
from runtime import Runtime

def main():
    p=argparse.ArgumentParser();p.add_argument('--shard',type=int,required=True);a=p.parse_args()
    c.install_signals();c.check_protocol();batch=c.selection('interval')['batch'];rows=c.rows();rt=Runtime()
    folder=c.IMAGE_ROOT/'prefix'/f'b{batch}';folder.mkdir(parents=True,exist_ok=True)
    for number,i in enumerate(range(0,len(rows),batch)):
        c.checkpoint_boundary()
        if number%3!=a.shard:continue
        chunk=rows[i:i+batch];path=folder/f'{i:05d}.pt'
        signature=dict(indices=[int(r['index']) for r in chunk],protocol_sha256=c.sha(c.ROOT/'protocol.json'),
                       selection_sha256=c.sha(c.ROOT/'selection.json'))
        if path.exists():
            data=torch.load(path,map_location='cpu',weights_only=True)
            assert all(data[k]==v for k,v in signature.items());continue
        state=rt.sample('interval',chunk,c.tasks('interval')[0],stop=13).cpu()
        tmp=path.with_suffix(f'.{os.getpid()}.tmp');torch.save(dict(**signature,state=state),tmp);tmp.replace(path)
        print('PREFIX',i,len(chunk),flush=True)
    c.atomic_json(c.ROOT/'benchmark'/f'prefix_shard{a.shard}.json',dict(status='complete',batch=batch))

if __name__=='__main__':main()

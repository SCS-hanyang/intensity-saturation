"""Check all 300k PNG hashes and paired completion records after workers exit."""
import json
import time
from PIL import Image
from experiment import ROOT, SPECS, name, image_rel, sha, atomic

def main():
    report=[]
    for model in SPECS:
        for ours in [False,True]:
            run=ROOT/name(model,ours);cfg=json.loads((run/'config.json').read_text())
            missing=[];size=0
            for i in range(50000):
                try:
                    r=json.loads((run/'records'/f'{i:08d}.json').read_text());p=run/image_rel(i)
                    assert r['index']==i and r['class_idx']==i//50 and r['config_hash']==cfg['config_hash']
                    assert p.stat().st_size==r['bytes'] and sha(p)==r['sha256']
                    size+=r['bytes']
                    if i%1000==0:
                        with Image.open(p) as img:
                            img.load();assert img.size==(512,512) and img.mode=='RGB'
                except (OSError,ValueError,KeyError,AssertionError):missing.append(i)
            result=dict(run=name(model,ours),complete=not missing,count=50000-len(missing),
                        missing_or_invalid=missing,bytes=size,config_hash=cfg['config_hash'],checked_at=time.time())
            atomic(run/'completion.json',result);report.append(result)
            print(json.dumps({k:v for k,v in result.items() if k!='missing_or_invalid'}),flush=True)
    atomic(ROOT/'completion_all.json',report)
    if not all(r['complete'] for r in report):raise RuntimeError('Incomplete generation; see completion_all.json')

if __name__=='__main__':main()

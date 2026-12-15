import json
import time
from experiment import HERE, ROOT, SPECS, name, atomic

def main():
    benchmarks={}
    for model in SPECS:
        b={}
        for hw,filename in [('bk','result.json'),('a40','result_a40.json')]:
            p=HERE/'smoke'/model/filename
            if p.exists():b[hw]=json.loads(p.read_text())['benchmark']
        benchmarks[model]=b
    rows=[]
    for model in SPECS:
        done=list((ROOT/'queue').glob(f'{model}_*.done.json')) if ROOT.exists() else []
        count=sum(len(json.loads(p.read_text())['indices']) for p in done)
        b=benchmarks[model];estimate=None
        if set(b)=={'bk','a40'}:
            # Each chunk executes both methods sequentially on the same GPU.
            rates={hw:1/sum(1/b[hw][method]['images_per_second'] for method in ['baseline','ours']) for hw in b}
            estimate=(50000-count)/(3*rates['bk']+8*rates['a40'])
        rows.append(dict(model=model,completed_pairs=count,remaining_pairs=50000-count,
                         ideal_remaining_seconds=estimate,benchmarks=b))
    out=dict(time=time.time(),models=rows,progress=[])
    if ROOT.exists():
        out['progress']=[json.loads(p.read_text()) for p in (ROOT/'progress').glob('*.json')]
    print(json.dumps(out,indent=2))
    atomic(HERE/'status_latest.json',out)

if __name__=='__main__':main()

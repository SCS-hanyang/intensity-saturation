"""Freeze experiment and reference artifacts before enqueueing."""
import csv
import json
import experiment as c
from pathlib import Path

def main():
    for stage in ['pilot','full']:
        n=5000 if stage=='pilot' else 50000;per=n//1000
        dest=c.manifest(stage)
        if not dest.exists():
            with dest.open('w',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=['index','noise_seed','class_idx','image']);writer.writeheader()
                for i in range(n):writer.writerow(dict(index=i,noise_seed=i+(1000000 if stage=='pilot' else 0),
                    class_idx=i//per,image=f'images/class{i//per:04d}/img{i:08d}.png'))
        c.rows(stage)
    # Same full-manifest byte format and exact content as the running FDG experiment.
    assert c.sha(c.manifest('full'))==c.sha(c.HERE.parent/'FDG/shared_manifest.csv')
    fdg=json.loads((c.HERE.parent/'FDG/protocol.json').read_text())
    deps={p:h for p,h in fdg['dependencies'].items() if '/FDG/' not in p}
    files=list(c.HERE.glob('*.py'))+[c.HERE/'run.sh',c.manifest('pilot'),c.manifest('full')]
    deps.update({str(p):c.sha(p) for p in files})
    protocol=dict(pilots=c.pilots(),pilot_images_each=5000,pilot_total=20000,final_images_each=50000,
                  final_total=200000,selection=dict(primary='fd_dinov2',tie_break=['fid','prefer phi=.7'],
                    candidates=[.5,.7],select_on='rescale alone',pilot_noise_seed_start=1000000),
                  ours=dict(r=5,z_max=2.5,active_steps=list(range(1,32))),
                  sampler=fdg['sampler'],batch=32,decode_split=16,production_shards_per_method=3,
                  max_concurrent_gpus=3,metrics=fdg['metrics'],output=str(c.OUT),dependencies=deps)
    c.immutable_json(c.HERE/'protocol.json',protocol)
    for task in c.pilots():c.immutable_json(c.HERE/'settings'/f'{task["run"]}.json',task)
    print('Prepared 4 x 5k pilots, 4 x 50k final settings,',len(deps),'dependency hashes')

if __name__=='__main__':main()

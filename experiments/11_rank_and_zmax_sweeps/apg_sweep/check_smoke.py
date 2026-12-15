"""Gate full submission on successful smoke generation and metric checks."""
import json
import statistics
import common as c
import numpy as np
from PIL import Image

def main():
    manifest=c.rows(); reports=[]
    for task in c.tasks()[:3]:
        run=c.OUT/task['run']; config=json.loads((run/'config.json').read_text())
        result=c.HERE/'_smoke'/task['run']
        payload=json.loads((result/'metrics.json').read_text())
        assert payload['protocol']['smoke_only'] and payload['metrics']['n_images']==512
        assert config['signature']['manifest_sha256']==c.sha(c.HERE/'shared_manifest.csv')
        assert config['guidance']==dict(kind='apg',weight=4.,eta=0.,radius=2.5,beta=-.75,
            momentum_per='eval',momentum_stores='pre-rescaling m_t, per paper section 4.6',
            reduction='per sample over channel, height, width',projection_dtype='float64')
        assert config['activation']['steps']==(list(range(1,32)) if task['n_pcs'] else [])
        files=list((run/'images').glob('*/*.png')); assert len(files)==512
        pixels=np.load(result/'pixels.npz')['pixel_metrics']
        for i in [0,31,100,511]:
            with Image.open(run/manifest[i]['image']) as im:
                assert im.mode=='RGB' and im.size==(512,512)
                a=np.asarray(im).astype(np.float64)
            lo=a.min(axis=-1);hi=a.max(axis=-1)
            white=(lo>=249).mean();black=(hi<=6).mean()
            sat=np.divide(hi-lo,hi,out=np.zeros_like(hi),where=hi!=0).mean()
            assert np.allclose(pixels[i,:3],[white,black,sat],atol=1e-6)
        progress=json.loads((run/'progress.json').read_text())
        reports.append(dict(run=task['run'],gpu=config['env']['gpu'],
            images_per_second=progress['images_per_second'],
            peak_gpu_bytes=progress['gpu_peak_bytes'],
            average_png_bytes=statistics.mean(f.stat().st_size for f in files),
            evaluation_seconds=payload['env']['seconds']))
    throughput=sum(r['images_per_second'] for r in reports)
    c.atomic_json(c.HERE/'smoke_validation.json',dict(status='passed',reports=reports,
        projected_generation_hours=720000/throughput/3600,
        projected_png_bytes=720000*statistics.mean(r['average_png_bytes'] for r in reports),
        note='First 512 selected images; startup and class composition may affect projections.'))
    print(json.dumps(reports,indent=2));print('SMOKE PASSED',flush=True)

if __name__=='__main__':
    main()

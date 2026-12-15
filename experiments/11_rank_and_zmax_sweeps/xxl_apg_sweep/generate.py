"""APG generation with explicit class/index/seed mapping and atomic resume."""
import argparse
import fcntl
import json
import os
import shutil
import socket
import time
from pathlib import Path
import common as c
import numpy as np
import torch
from PIL import Image
import generate_50k_variants as gen
import analyze_black_bg_real_edm2 as base

@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--task', type=int, required=True)
    p.add_argument('--limit', type=int)
    p.add_argument('--batch', type=int, default=32)
    p.add_argument('--decode-batch', type=int, default=16)
    a = p.parse_args()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    task = c.tasks()[a.task]
    run = c.OUT / task['run']
    run.mkdir(parents=True, exist_ok=True)
    lock = (run / 'generation.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    manifest = c.rows()
    signature = dict(task=task, protocol_sha256=c.sha(c.HERE/'protocol.json'),
                     manifest_sha256=c.sha(c.HERE/'shared_manifest.csv'),
                     generator_sha256=c.sha(__file__), batch=a.batch, decode_batch=a.decode_batch)
    config_path = run / 'config.json'
    config = json.loads(config_path.read_text()) if config_path.exists() else {}
    if config:
        assert config['signature'] == signature, 'Incompatible resume'
    else:
        assert not list(run.glob('images/*/*.png')), 'Images exist without configuration'
    shutil.copyfile(c.HERE/'shared_manifest.csv', run/'manifest.csv')
    shared = c.OUT/'shared_manifest.csv'
    if shared.exists():
        assert c.sha(shared) == signature['manifest_sha256']
    else:
        tmp = shared.with_name(f'shared_manifest.{os.getpid()}.tmp')
        shutil.copyfile(c.HERE/'shared_manifest.csv', tmp)
        tmp.replace(shared)
    batches = [manifest[i:i+a.batch] for i in range(0,len(manifest),a.batch)]
    missing = [r for batch in batches if any(not (run/r['image']).is_file() for r in batch) for r in batch]
    if not missing and config.get('status') == 'complete':
        print('Already complete', task['run'], flush=True)
        return
    if a.limit:
        assert a.limit % a.batch == 0
        missing = missing[:a.limit]
    for ci in range(1000):
        (run/f'images/class{ci:04d}').mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda')
    cond = base.load_edm2_model(str(c.COND), device, name='cond')
    uncond = base.load_edm2_model(str(c.UNCOND), device, name='uncond')
    schedule = base.build_sigma_schedule(32, .002, 80., 7., device=device)
    guidance = gen.build_guidance('apg', weight=2., eta=0., radius=2.5, beta=-.75, momentum_per='eval')
    active = frozenset(range(1,32))
    contraction = None
    if task['n_pcs']:
        basis = c.HERE/f'assets/basis_{task["pcs"]}.pt'
        payload = torch.load(basis, map_location='cpu', weights_only=False)
        assert payload['selected'] == list(range(task['n_pcs']))
        contraction = gen.CubicPCDamping(str(basis), task['z_max'], device, 16384, schedule, sorted(active))
    from training.encoders import StabilityVAEEncoder
    encoder = StabilityVAEEncoder()
    encoder.init(device)
    config.update(signature=signature, status='running', task=task,
                  guidance=guidance.config(), treatment=contraction.config() if contraction else {'kind':'none'},
                  activation={'steps':sorted(active) if contraction else [], 'sigma_window':None},
                  sampler={'kind':'deterministic Heun, no churn', 'num_steps':32, 'state_dtype':'float64',
                           'network_dtype':'float32', 'tf32':True},
                  env={'host':socket.gethostname(), 'gpu':torch.cuda.get_device_name(), 'torch':torch.__version__,
                       'slurm_job':os.getenv('SLURM_JOB_ID'), 'started_at':time.strftime('%Y-%m-%d %H:%M:%S')})
    c.atomic_json(config_path, config)
    started = time.time()
    done = 0
    for offset in range(0, len(missing), a.batch):
        chunk = missing[offset:offset+a.batch]
        seeds = [int(r['noise_seed']) for r in chunk]
        noise = gen.make_initial_noise(seeds, (4,64,64), device)
        latents = gen.sample_batch(cond, uncond, noise, [int(r['class_idx']) for r in chunk],
                                   schedule, guidance, active, contraction, None, False)
        assert torch.isfinite(latents).all()
        out = torch.cat([encoder.decode(v.float()) for v in latents.split(a.decode_batch)])
        assert out.dtype == torch.uint8 and out.shape[1:] == (3,512,512)
        images = out.permute(0,2,3,1).cpu().numpy()
        for r, im in zip(chunk, images):
            dest = run/r['image']
            tmp = dest.with_suffix(f'.{os.getpid()}.tmp')
            Image.fromarray(im).save(tmp, format='PNG')
            tmp.replace(dest)
        done += len(chunk)
        if offset == 0 or done % 512 == 0 or done == len(missing):
            elapsed = time.time()-started
            progress = dict(run=task['run'], generated_this_session=done,
                            total_present=20000-len([r for r in manifest if not (run/r['image']).is_file()]),
                            seconds=elapsed, images_per_second=done/elapsed,
                            gpu_peak_bytes=torch.cuda.max_memory_allocated(), updated_at=time.strftime('%Y-%m-%d %H:%M:%S'))
            c.atomic_json(run/'progress.json', progress)
            print(json.dumps(progress), flush=True)
    present = [run/r['image'] for r in manifest]
    complete = all(p.is_file() for p in present)
    if complete:
        assert len(list((run/'images').glob('*/*.png'))) == 20000
    config['status'] = 'complete' if complete else 'partial'
    config.setdefault('sessions', []).append(dict(images=done, seconds=time.time()-started,
        finished_at=time.strftime('%Y-%m-%d %H:%M:%S'), guidance_stats=guidance.stats(),
        treatment_stats=contraction.stats() if contraction else {}))
    c.atomic_json(config_path, config)
    print(config['status'], task['run'], flush=True)

if __name__ == '__main__':
    main()

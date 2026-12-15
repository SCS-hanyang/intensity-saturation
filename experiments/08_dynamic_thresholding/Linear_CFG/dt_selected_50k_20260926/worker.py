"""Generation-only 50k extension for the three selected percentile settings."""
import csv
import fcntl
import json
import os
from pathlib import Path
import socket
import subprocess
import time

HERE = Path('/path/to/workspace/Linear_CFG/dt_selected_50k_20260926/worker.py').parent
WORK = HERE.parents[1]
ROOT = Path('/path/to/outputs/generated_50k/dt_percentile_sweep')
TAGS = ['p0.95', 'p0.97', 'p0.99']
SHARDS = 25
STATE = HERE / 'state.json'
OWNER = dict(host=socket.gethostname(), job=os.environ.get('SLURM_JOB_ID'),
             array_task=os.environ.get('SLURM_ARRAY_TASK_ID'), pid=os.getpid())


def atomic(path, obj):
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(obj, indent=2))
    tmp.replace(path)


def tasks():
    for tag in TAGS:
        for shard in range(SHARDS):
            yield f'{tag}__{shard:02}', tag, shard


def claim():
    with (HERE / 'queue.lock').open('a') as lock:
        fcntl.lockf(lock, fcntl.LOCK_EX)
        state = json.loads(STATE.read_text()) if STATE.exists() else {}
        for key, tag, shard in tasks():
            if key not in state:
                state[key] = dict(status='running', owner=OWNER, started=time.time())
                atomic(STATE, state)
                return key, tag, shard
        return None


def record(key, code):
    with (HERE / 'queue.lock').open('a') as lock:
        fcntl.lockf(lock, fcntl.LOCK_EX)
        state = json.loads(STATE.read_text())
        state[key].update(status='done' if code == 0 else 'failed', exit_code=code, finished=time.time())
        atomic(STATE, state)


def finalize_ready():
    with (HERE / 'finalize.lock').open('a') as lock:
        fcntl.lockf(lock, fcntl.LOCK_EX)
        state = json.loads(STATE.read_text())
        for tag in TAGS:
            marker = HERE / f'{tag}_complete.json'
            if marker.exists() or not all(state.get(f'{tag}__{s:02}', {}).get('status') == 'done' for s in range(SHARDS)):
                continue
            run = ROOT / tag / 'cfg_dt'
            expected = [f'images/class{i // 50:04d}/img{i:08d}.png' for i in range(50000)]
            assert all((run / r).is_file() for r in expected)
            assert sum(1 for _ in (run / 'images').glob('*/*.png')) == 50000
            with (run / 'manifest.csv').open('w', newline='') as f:
                w = csv.writer(f)
                w.writerow(['index', 'noise_seed', 'class_idx', 'image'])
                w.writerows((i, i, i // 50, r) for i, r in enumerate(expected))
            cfg = json.loads((run / 'config.json').read_text())
            cfg.update(status='complete', png_count=50000)
            cfg['shard_stats'] = {p.name: json.loads(p.read_text()) for p in sorted(run.glob('dt_stats_shard*.json'))}
            assert len(cfg['shard_stats']) == SHARDS
            cfg['env']['finished_at'] = time.strftime('%Y-%m-%d %H:%M:%S')
            cfg['extension_provenance'] = str(HERE / 'preparation.json')
            atomic(run / 'config.json', cfg)
            atomic(marker, dict(run=str(run), n=50000, complete=True, finished=time.time()))
        if all((HERE / f'{tag}_complete.json').exists() for tag in TAGS):
            atomic(HERE / 'completion.json', dict(complete=True, n_total=150000,
                                                  tags=TAGS, finished=time.time()))


while True:
    task = claim()
    if task is None:
        break
    key, tag, shard = task
    cmd = [str(WORK / '.venv-iqa/bin/python'), '-u', str(HERE.parent / 'dt_full_range/generate_dt_full.py'),
           'cfg_dt', '--outroot', str(ROOT / tag), '--shards', str(SHARDS), '--shard', str(shard),
           '--batch', '64', '--decode_batch', '16', '--dt_percentile', tag[1:], '--cfg_weight', '4', '--num_steps', '32']
    print(json.dumps(dict(task=key, owner=OWNER, command=cmd)), flush=True)
    with (HERE / 'logs' / f'{key}.log').open('a') as log:
        result = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
    record(key, result.returncode)
    print(key, 'exit', result.returncode, flush=True)
    finalize_ready()
finalize_ready()
state = json.loads(STATE.read_text())
assert not [k for k, v in state.items() if v['status'] == 'failed'], 'Inspect failed task logs'

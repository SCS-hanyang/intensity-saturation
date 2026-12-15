"""Competing cross-host processes must never successfully claim the same mkdir."""
import os
import socket
import time
from pathlib import Path
from experiment import ROOT, atomic

worker=f'{socket.gethostname()}_{os.getpid()}'
root=ROOT/'claim_test';root.mkdir(exist_ok=True)
won=[]
for i in range(100):
    try:(root/f'{i:03d}.claim').mkdir()
    except FileExistsError:continue
    won.append(i)
    atomic(root/f'{i:03d}.claim'/'owner.json',dict(worker=worker))
    time.sleep(.02)
atomic(root/f'{worker}.json',dict(worker=worker,won=won))
print(worker,won,flush=True)

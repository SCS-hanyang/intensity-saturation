from pathlib import Path
import json,hashlib,os
ROOT=Path('/path/to/workspace/Linear_CFG/brightness_guidance_3models_20260925/experiment.py').parent;LINEAR=ROOT.parent;WORK=LINEAR.parent
N=50000;CHUNK=5000
MODELS={'edm2s':('EDM2-S','edm2-s','generated_50k','cfgpp_lam1p22','cfgpp_lam1p22_cubic_z2','a8910ff798a22c57c2e0d09b80a408c336b87c3cafd0165d63c516c62e31fe64'),
'edm2xxl':('EDM2-XXL','edm2-xxl','generated_50k_edm2-xxl','cfgpp_only','cfgpp_cubic_z2','74a43b4d99ccca4e13e081b0b019c045233c298e4836d3365b8ff31306d9a323'),
'dit':('DiT-XL/2','dit-xl2','generated_50k_dit-xl2','cfgpp_lam0p09','cfgpp_lam0p09_cubic_z2','55331ed1d80c51be35609dd6d454c68c3cadbfb03786724a2b55a0fdf9d8f932')}
PAIRS={}
for model,sp in MODELS.items():
 for guide in ['apg','cfgpp','interval']:
  if guide=='apg':roots=[Path('/path/to/outputs')/sp[2]/n for n in ['apg_only','apg_cubic_z2']]
  elif guide=='cfgpp':roots=[Path('/path/to/outputs')/sp[2]/n for n in sp[3:5]]
  else:roots=[Path('/path/to/outputs/generated_50k_limited_interval')/(sp[1]+'-limited_interval'+s) for s in ['', '_with_ours']]
  PAIRS[f'{model}_{guide}']=dict(model=model,guide=guide,host='node2' if guide=='apg' else 'main',roots=roots)
def atomic(p,v):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+f'.{os.getpid()}.tmp');tmp.write_text(json.dumps(v,indent=2));os.replace(tmp,p)
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def save(p,**v):
 import numpy as np
 p=Path(p);tmp=p.with_name(p.name+f'.{os.getpid()}.tmp')
 with tmp.open('wb') as f:np.savez(f,**v)
 os.replace(tmp,p)
def done(key):return ROOT/'done'/f'{key}.json'
def taskkey(stage,pair,shard=None):return f'{stage}__{pair}'+('' if shard is None else f'__{shard:02d}')

"""Prepare exact 50-class cohort; reuse caches and measure three terminal classes.
No diffusion model is loaded or evaluated. Inferred metadata is stored separately.
"""
from pathlib import Path
import sys, json, shutil, argparse, hashlib
import numpy as np
import torch
ROOT=Path('/path/to/workspace/Linear_CFG/edm/linearity_analysis/results_paper/scripts/prepare_and_terminal.py').parents[1]
ANALYSIS=ROOT.parent
DATA=Path('/path/to/outputs/Covariance_ImageNetGenerated')
OLD_ENDPOINT=ANALYSIS.parent/'eigenvectors_linearity/results'
sys.path.insert(0,str(ANALYSIS.parent/'eigenvectors_linearity'))
import analyze_eigen_linearity as terminal

def save(path,obj):
 path.parent.mkdir(parents=True,exist_ok=True)
 path.write_text(json.dumps(obj,indent=2)+'\n')

def main():
 classes=sorted(int(p.name[6:]) for p in DATA.glob('class_*') if all((p/'cfg_samples/cfg'/w/'final.npy').is_file() for w in ['w1','w2','w2.5','w3','w3.5']))
 assert len(classes)==50
 manifest={'classes':classes,'class_count':50,'data_root':str(DATA),'trajectory_seeds':[100000,101023],'terminal_seeds':[0,9999],'terminal_new_classes':[534,535,555],'generated_images':0,'denoiser_evaluations':0,'copied_files':[]}
 def copy(src,dst):
  dst.parent.mkdir(parents=True,exist_ok=True)
  shutil.copy2(src,dst)
  manifest['copied_files'].append({'source':str(src),'destination':str(dst.relative_to(ROOT)),'sha256':hashlib.sha256(dst.read_bytes()).hexdigest()})
 for c in classes:
  tag=f'class_{c:03d}'
  for group,files in [('_shared',['basis.npz','trajectory_coefficients.npz','metadata.json']),('denoiser_linearity',['metrics.npz','pair_coefficients.npz','metadata.json'])]:
   for f in files: copy(ANALYSIS/'results'/group/'per_class'/tag/f,ROOT/group/'per_class'/tag/f)
  if c not in [534,535,555]:
   for suffix in ['metrics.npz','coeffs.npz','summary.json']:
    copy(OLD_ENDPOINT/'per_class'/f'{tag}_{suffix}',ROOT/'terminal_consistency/per_class'/f'{tag}_{suffix}')
 save(ROOT/'cohort_manifest.json',manifest)
 configs=[]
 for c in classes:
  p=DATA/f'class_{c}/cfg_samples/config.json'
  if p.exists():
   cfg=json.loads(p.read_text());configs.append(cfg)
   assert all(cfg[k]==v for k,v in {'num_steps':32,'sigma_min':0.002,'sigma_max':80.0,'rho':7.0,'seed_offset':0,'n_samples':10000}.items())
 assert len(configs)==47
 base=configs[0]
 terminal.DATA_ROOT=DATA
 original_loader=terminal.load_class_config
 def load_config(paths):
  if paths['config'].exists(): return original_loader(paths)
  c=int(paths['dir'].name[6:]);assert c in [534,535,555]
  cfg=dict(base);cfg['class_idx']=c
  cfg['metadata_status']='inferred from matching settings in 47 classes per user instruction; not original generation metadata'
  cfg['reference_class']=base['class_idx']
  save(ROOT/'terminal_consistency/inferred_metadata'/f'class_{c}_config.json',cfg)
  return cfg
 terminal.load_class_config=load_config
 torch.set_num_threads(4)
 latents=terminal.make_latents(10000)
 args=argparse.Namespace(top_k=50,max_samples=10000,batch_size=512,save_coeffs=True)
 for c in [534,535,555]:
  print('Measuring terminal class',c,flush=True)
  summary=terminal.analyze_class(c,latents,args,ROOT/'terminal_consistency',torch.device('cpu'))
  print(json.dumps(summary),flush=True)
 print('Preparation and terminal measurements completed',flush=True)
if __name__=='__main__':main()

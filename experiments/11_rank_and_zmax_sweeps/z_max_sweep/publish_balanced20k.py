"""Publish balanced 20k metrics including FD_DINOv2 and both sweep orientations."""
import csv,json,shutil,os,hashlib,subprocess,sys
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR','/tmp/user-balanced20k-plots')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
H=Path('/path/to/workspace/z_max_sweep/publish_balanced20k.py').parent;W=H/'evaluation_balanced20k';ROOT=H.parent
PCS=['0-0','0-1','0-2','0-3','0-4'];ZS=[1,1.5,1.75,2,2.25,2.5,3]
METRICS=[('fid','FID ↓'),('fd_dinov2','FD_DINOv2 ↓'),('kid_x1000','KID × 1,000 ↓'),('precision','Precision ↑'),('recall','Recall ↑'),('eca10','ECA@10 ↓'),('saturation','HSV saturation')]
PLOT_METRICS=[item for item in METRICS if item[0]!='kid_x1000']
COLORS=['#0072B2','#E69F00','#009E73','#CC79A7','#D55E00','#56B4E9','#222222']
def csvwrite(path,rows,fields=None):
 with path.open('w') as f:
  w=csv.DictWriter(f,fieldnames=fields or list(rows[0]));w.writeheader();w.writerows(rows)
def save(fig,path):
 for ext in ['png','pdf','svg']:fig.savefig(path.with_suffix('.'+ext),dpi=160,bbox_inches='tight',facecolor='white')
 plt.close(fig)
def archive(folder):
 dest=folder/'_archive_balanced10k';marker=dest/'archive_complete.json'
 if marker.exists():return
 dest.mkdir(exist_ok=True)
 for name in ['results','plots','provenance','README.md','summary.md','kid_summary.md','plot.py','analyze.py','summarize.py','publish_kid.py','plot_kid.py','run.log']:
  source=folder/name
  if source.is_dir():shutil.copytree(source,dest/name,dirs_exist_ok=True)
  elif source.exists():shutil.copy2(source,dest/name)
 marker.write_text(json.dumps({'previous_protocol':'1000 classes x10 =10000','new_protocol':'1000 classes x20 =20000'}))
def main():
 subprocess.run([sys.executable,str(W/'validate.py')],check=True)
 plan=json.loads((W/'plan.json').read_text())['tasks'];payloads=[]
 for t in plan:
  p=W/'results'/f'{t["run"]}.json'
  if p.exists():payloads.append(json.loads(p.read_text()))
 baseline=next(p['metrics'] for p in payloads if p['metrics']['run']=='cfg_only')
 rows=sorted([p['metrics'] for p in payloads if p['metrics']['run']!='cfg_only'],key=lambda r:(r['n_pcs'],r['z_max']))
 assert len(rows)==35 and len(payloads)==36 and all(p['metrics']['n_images']==20000 for p in payloads)
 assert len({p['provenance']['reference_sha256'] for p in payloads})==1
 assert len({p['provenance']['subset_indices_sha256'] for p in payloads})==1
 missing=[t['run'] for t in plan if not (W/'results'/f'{t["run"]}.json').exists()]
 protocol={'n_cubic_runs':len(rows),'missing':missing,'images_per_method':20000,'classes':1000,'images_per_class':20,'real_reference':str(W/'real_20k.pt'),'reference_sha256':payloads[0]['provenance']['reference_sha256'],'seed_pairing':'same classes/counts; baseline generation seeds differ from cubic','official_fid_reference':'EDM2 img512.pkl full ImageNet stats','evaluator':str(H/'evaluate_balanced20k.py'),'fd_dinov2_evaluator':str(H/'evaluate_dinov2_20k.py'),'fd_dinov2_reference':'same shared real20k, DINOv2 ViT-L/14 CLS 1024-d'}
 summary='\n'.join(['# Balanced 20k comparison','',f'{len(rows)}/35 cubic settings + CFG-only. 1,000 classes ×20 images per method and shared real reference. CFG weight 4.0.','', 'Selection: cubic combines the previous balanced 10k selection with all 10k newly appended images; CFG-only uses its first 20 indices per class. FID and FD_DINOv2 use shared real20k statistics; FD_DINOv2 uses DINOv2 ViT-L/14 1024-d CLS features with EDM2 preprocessing; fid_official additionally uses official full ImageNet statistics. Cubic methods share seeds; baseline uses different generation seeds. KID ×1000 is the mean of 100 subsets of 1000; ± is subset SD, not a confidence interval. ECA@10 = mean(max(f_white+f_black−0.10,0)), white RGB≥249 and black RGB≤6. HSV saturation is mean pixel S. FID and precision/recall use the same Inception features, PR k=3.','',f'Pending settings: {", ".join(missing) if missing else "none"}.','', '| Method | FID | FD_DINOv2 | KID ×1000 ± SD | Precision | Recall | ECA@10 | HSV S |','|---|---:|---:|---:|---:|---:|---:|---:|']+[f'| {r["run"]} | {r["fid"]:.4f} | {r["fd_dinov2"]:.4f} | {r["kid_x1000"]:.4f} ± {r["kid_std_x1000"]:.4f} | {r["precision"]:.4f} | {r["recall"]:.4f} | {r["eca10"]:.6f} | {r["saturation"]:.4f} |' for r in [baseline,*rows]])+'\n'
 plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10})
 for folder,orientation in [(H,'z'),(ROOT/'pc_sweep','pc')]:
  archive(folder)
  wrapper="import runpy\nif __name__ == '__main__': runpy.run_path('/path/to/workspace/z_max_sweep/publish_balanced20k.py', run_name='__main__')\n"
  for filename in (['plot.py','analyze.py','summarize.py','publish_kid.py','plot_kid.py'] if orientation=='z' else ['plot.py']):
   (folder/filename).write_text(wrapper)
  # Entire old protocol was archived; replace previous evaluation tables/plots from active directories.
  for name in ['results','plots','provenance']:
   target=folder/name
   if target.exists():shutil.rmtree(target)
   target.mkdir()
  result=folder/'results';plots=folder/'plots'
  for p in payloads:
   name=p['metrics']['run']
   for source in (W/'results').glob(name+'*'):
    if source.name==name+'.json' or source.name.startswith(name+'_'):shutil.copy2(source,result/source.name)
  (result/'metrics.json').write_text(json.dumps(rows,indent=2));(result/'cfg_only_baseline.json').write_text(json.dumps(baseline,indent=2))
  csvwrite(result/'metrics.csv',rows);csvwrite(result/'metrics_with_cfg_only.csv',[baseline,*rows]);csvwrite(result/'kid_metrics.csv',[{k:r[k] for k in ['run','pcs','z_max','n_images','kid','kid_std','kid_full','kid_x1000','kid_std_x1000','kid_full_x1000','fid']} for r in [baseline,*rows]])
  csvwrite(result/'delta_vs_cfg_only.csv',[dict(run=r['run'],pcs=r['pcs'],z_max=r['z_max'],**{key:r[key]-baseline[key] for key,_ in [*METRICS,('fid_official','FID official')]}) for r in rows])
  (result/'summary.md').write_text(summary);(result/'kid_summary.md').write_text(summary);(folder/'summary.md').write_text(summary);(folder/'kid_summary.md').write_text(summary)
  (folder/'provenance/code_sha256.json').write_text(json.dumps({str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [H/'evaluate_balanced20k.py',H/'publish_balanced20k.py',W/'validate.py',H/'evaluate_10k.py',H/'evaluate_kid.py',ROOT/'Linear_CFG/edm2/metrics_common.py']},indent=2));shutil.copy2(W/'validation.json',folder/'provenance/validation.json');(folder/'provenance/evaluation.json').write_text(json.dumps(protocol,indent=2));shutil.copy2(W/'real_manifest.json',folder/'provenance/real_manifest.json')
  lookup={(r['pcs'],r['z_max']):r for r in rows}
  for key,_ in [*METRICS,('fid_official','FID official')]:
   with (result/f'{key}_matrix.csv').open('w') as f:
    w=csv.writer(f)
    if orientation=='z':
     w.writerow(['PC',*ZS,'CFG only'])
     for pc in PCS:w.writerow([pc,*[lookup.get((pc,z),{}).get(key,'') for z in ZS],baseline[key]])
    else:
     w.writerow(['z_max',*PCS,'CFG only'])
     for z in ZS:w.writerow([z,*[lookup.get((pc,z),{}).get(key,'') for pc in PCS],baseline[key]])
  groups=PCS if orientation=='z' else ZS
  def draw(ax,key,label,group,color):
   xs=ZS if orientation=='z' else list(range(1,6))
   ys=[lookup.get((group,x) if orientation=='z' else (PCS[int(x)-1],group),{}).get(key,np.nan) for x in xs]
   ax.plot(xs,ys,'o-',color=color,label=f'r={PCS.index(group)+1}' if orientation=='z' else f'z_max={group:g}',markersize=4)
  def style(ax,key,label):
   ax.axhline(baseline[key],color='#555555',ls='--',label='CFG-only (20k)');ax.set_title(label,loc='left');ax.grid(alpha=.2)
   vals=[baseline[key]]+[r[key] for r in rows];pad=max((max(vals)-min(vals))*.12,.0001);ax.set_ylim(min(vals)-pad,max(vals)+pad)
   if orientation=='z':ax.set_xticks(ZS);ax.set_xlabel('z_max',fontsize=15);ax.tick_params(axis='x',labelrotation=45)
   else:ax.set_xticks(range(1,6));ax.set_xlabel('r',fontsize=15)
   ax.spines[['top','right']].set_visible(False)
  def footer(fig):fig.text(.5,.005,f'1,000 classes ×20 images · CFG weight 4 · {len(rows)}/35 settings · baseline seeds differ',ha='center',fontsize=10)
  fig,axes=plt.subplots(2,3,figsize=(17,9))
  for ax,(key,label) in zip(axes.flat,PLOT_METRICS):
   for group,color in zip(groups,COLORS):draw(ax,key,label,group,color)
   style(ax,key,label)
  
  for ax in list(axes.flat)[len(PLOT_METRICS):]:ax.axis('off')
  fig.suptitle('CFG cubic: z_max sweep' if orientation=='z' else 'CFG cubic: r sweep',fontsize=18);footer(fig);fig.tight_layout(rect=[0,.035,1,.95]);save(fig,plots/('cfg_cubic_zmax_overview' if orientation=='z' else 'cfg_cubic_pc_overview'))
  fig,axes=plt.subplots(len(groups),len(PLOT_METRICS),figsize=(26,3*len(groups)),squeeze=False)
  for i,(group,color) in enumerate(zip(groups,COLORS)):
   for ax,(key,label) in zip(axes[i],PLOT_METRICS):draw(ax,key,label,group,color);style(ax,key,label)
   axes[i,0].set_ylabel(f'r={PCS.index(group)+1}' if orientation=='z' else f'z_max={group:g}')
  footer(fig);fig.tight_layout(rect=[0,.025,1,1]);save(fig,plots/('cfg_cubic_zmax_by_pc' if orientation=='z' else 'cfg_cubic_pc_by_zmax'))
  for group,color in zip(groups,COLORS):
   fig,axes=plt.subplots(2,3,figsize=(16,8))
   for ax,(key,label) in zip(axes.flat,PLOT_METRICS):draw(ax,key,label,group,color);style(ax,key,label)
   for ax in list(axes.flat)[len(PLOT_METRICS):]:ax.axis('off')
   fig.suptitle(f'r={PCS.index(group)+1}: z_max sweep' if orientation=='z' else f'z_max={group:g}: r sweep',fontsize=17);footer(fig);fig.tight_layout(rect=[0,.035,1,.95]);save(fig,plots/(f'cfg_cubic_pcs{group}' if orientation=='z' else f'cfg_cubic_pc_z{group:g}'.replace('.','p')))
  (folder/'run.log').write_text(json.dumps(protocol,indent=2)+'\n')
  (folder/'README.md').write_text(summary+'\nPrevious 1000-class ×10 results are archived in `_archive_balanced10k`.\nEvaluator: `/path/to/workspace/z_max_sweep/evaluate_balanced20k.py`.\nRepublish both sweeps: `.venv/bin/python z_max_sweep/publish_balanced20k.py`.\n')
 (W/'published.json').write_text(json.dumps(protocol,indent=2));print(json.dumps(protocol),flush=True)
if __name__=='__main__':main()

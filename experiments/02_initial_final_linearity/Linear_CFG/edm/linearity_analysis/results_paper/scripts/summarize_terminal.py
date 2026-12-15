"""A.6 on 50 classes and descriptive comparison of inferred-metadata classes."""
from pathlib import Path
import sys,json,csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path('/path/to/workspace/Linear_CFG/edm/linearity_analysis/results_paper/scripts/summarize_terminal.py').parents[1];OUT=ROOT/'terminal_consistency';sys.path.insert(0,str(ROOT.parent))
from build_causal_report import load_endpoint,make_endpoint_loss_figure

def save(path,obj):path.write_text(json.dumps(obj,indent=2)+'\n')
def csvsave(path,rows):
 with path.open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def r2(x,y):
 x=x-x.mean(0);y=y-y.mean(0)
 return (x*y).sum(0)**2/((x*x).sum(0)*(y*y).sum(0))

def main():
 (OUT/'tables').mkdir(exist_ok=True);(OUT/'figures').mkdir(exist_ok=True)
 data=load_endpoint(OUT);assert data['class_count']==50
 summary={k:v for k,v in data.items() if not isinstance(v,np.ndarray)}
 summary.update(classes=data['class_ids'].tolist(),seeds=[0,9999],samples_per_class=10000,reused_classes=47,newly_measured_classes=[534,535,555],guidance_weight=1,metadata_assumption='classes 534,535,555 use the settings of the other 47 classes; original metadata absent')
 ranks=[];rows=[];vectors=[]
 for c,lam,loss in zip(data['class_ids'],data['lambdas'],data['losses']):
  with np.load(OUT/'per_class'/f'class_{c:03d}_metrics.npz') as p:
   assert int(p['n_samples'])==10000
   assert all(np.isfinite(p[k]).all() for k in ['lambda','r2_q','nrmse','magnitude_ratio'])
   q=p['r2_q'];vectors.append(q.copy())
   fit=np.polyfit(np.log(lam),loss,1);pred=np.polyval(fit,np.log(lam));fit_r2=1-((pred-loss)**2).sum()/((loss-loss.mean())**2).sum()
   s=json.loads((OUT/'per_class'/f'class_{c:03d}_summary.json').read_text())
   row={'class_idx':int(c),'group':'new3' if c in [534,535,555] else 'reference47','r2_rank1':float(q[0]),'r2_top10_mean':float(q[:10].mean()),'r2_top50_mean':float(q.mean()),'loss_loglambda_slope':float(fit[0]),'loss_loglambda_fit_r2':float(fit_r2),'magnitude_ratio_top50':float(p['magnitude_ratio'].mean()),'nrmse_top50':float(p['nrmse'].mean()),'mean_rel_diff':s['mean_rel_diff']}
  with np.load(OUT/'per_class'/f'class_{c:03d}_coeffs.npz') as p:
   x=p['alignment'].astype(float);y=p['coeff_gen'].astype(float)
   reconstructed=r2(x,y);assert np.max(np.abs(reconstructed-q))<1e-6
   row['shuffled_r2_top50_mean']=float(r2(x[np.random.default_rng(20260923+int(c)).permutation(len(x))],y).mean())
  rows.append(row)
  for i in range(50):ranks.append({'class_idx':int(c),'rank':i+1,'lambda':float(lam[i]),'terminal_r2':float(q[i]),'decorrelation_loss':float(loss[i])})
 csvsave(OUT/'tables/per_class_summary.csv',rows);csvsave(OUT/'tables/per_class_rank.csv',ranks)
 rankrows=[{'rank':i+1,'mean_lambda':float(data['lambdas'][:,i].mean()),'mean_terminal_r2':float(1-data['losses'][:,i].mean()),'mean_decorrelation_loss':float(data['losses'][:,i].mean())} for i in range(50)]
 csvsave(OUT/'tables/rank_summary.csv',rankrows);summary['rank_summary']=rankrows;save(OUT/'summary.json',summary)
 make_endpoint_loss_figure(data,OUT/'figures/terminal_decorrelation_loss.png')
 ref=[r for r in rows if r['group']=='reference47'];new=[r for r in rows if r['group']=='new3'];comparison=[]
 metrics=['r2_rank1','r2_top10_mean','r2_top50_mean','loss_loglambda_slope','loss_loglambda_fit_r2','magnitude_ratio_top50','nrmse_top50','mean_rel_diff']
 for key in metrics:
  values=np.array([r[key] for r in ref]);lo,hi=np.percentile(values,[5,95])
  for row in new:
   v=row[key];comparison.append({'metric':key,'class_idx':row['class_idx'],'value':v,'reference47_min':float(values.min()),'reference47_p05':float(lo),'reference47_median':float(np.median(values)),'reference47_p95':float(hi),'reference47_max':float(values.max()),'empirical_percentile':float(100*((values<v).sum()+.5*(values==v).sum())/len(values)),'inside_reference_range':bool(values.min()<=v<=values.max()),'inside_reference_p05_p95':bool(lo<=v<=hi)})
 csvsave(OUT/'tables/new3_vs_reference47.csv',comparison)
 outside=[r for r in comparison if not r['inside_reference_range']]
 comparison_summary={'reference_count':47,'new_classes':[534,535,555],'outside_reference_range':outside,'comparison':comparison,'interpretation':'Descriptive class-level comparison only. Strong matched-seed correlations versus shuffled seeds support the assumed pairing, but neither distributional similarity nor these projections prove identical generation settings. No model regeneration was performed.'}
 save(OUT/'new3_comparison.json',comparison_summary)
 v=np.stack(vectors);mask=np.array([c not in [534,535,555] for c in data['class_ids']]);fig,axes=plt.subplots(1,2,figsize=(12,4.5),layout='constrained')
 for ax,stop in zip(axes,[10,50]):
  rank=np.arange(1,stop+1);low,high=np.percentile(v[mask,:stop],[5,95],axis=0)
  ax.fill_between(rank,low,high,alpha=.2,color='gray',label='Reference 47: 5–95% by class')
  ax.plot(rank,np.median(v[mask,:stop],axis=0),color='black',label='Reference 47: median')
  for c in [534,535,555]:ax.plot(rank,v[data['class_ids']==c,:stop][0],label=f'Class {c}')
  ax.set(xlabel='Eigenvalue rank',ylabel='Terminal R²',title=f'Top {stop} eigenvectors');ax.grid(alpha=.2)
 axes[0].legend(fontsize=8);fig.savefig(OUT/'figures/new3_vs_reference47.png',dpi=180);fig.savefig(OUT/'figures/new3_vs_reference47.pdf');plt.close(fig)
 lines=['# 추가 3개 클래스와 기존 47개 비교','', '534, 535, 555는 기존 47개와 동일한 생성 설정(32-step Heun, w=1, sigma 80→0.002, rho=7, CPU float32 noise, seed 0–9999)을 적용했다. 원본 metadata는 없으므로 inferred_metadata에 가정의 출처를 별도 저장했다.','','| 지표 | 기존 47개 중앙값 [최소, 최대] | 534 | 535 | 555 |','|---|---:|---:|---:|---:|']
 for key in metrics:
  a=np.array([r[key] for r in ref]);lines.append(f'| {key} | {np.median(a):.4f} [{a.min():.4f}, {a.max():.4f}] | '+' | '.join(f'{r[key]:.4f}' for r in new)+' |')
 lines+=['',f'8개 요약 지표 × 3개 클래스 중 기존 47개 최소–최대 범위를 벗어난 항목: {len(outside)}개.']
 for r in outside:lines.append(f'- class {r["class_idx"]}, {r["metric"]}: {r["value"]:.6f} (47개 범위 {r["reference47_min"]:.6f}–{r["reference47_max"]:.6f})')
 lines+=['','초기 noise와 이미지 행의 대응을 확인하기 위해 동일한 coefficients에서 행을 무작위 섞은 대조값도 계산했다.','', '| 클래스 | 대응된 seed의 평균 R² (top50) | 섞은 seed의 평균 R² (top50) |','|---|---:|---:|']
 for r in new:lines.append(f'| {r["class_idx"]} | {r["r2_top50_mean"]:.6f} | {r["shuffled_r2_top50_mean"]:.6f} |')
 lines+=['','세 클래스는 높은 초기–최종 선형 관계와 음의 loss–log(lambda) 기울기를 보인다. 분포 비교와 섞은 seed 대조는 설정 및 seed 대응의 일관성을 지지하지만, 원본 생성 설정이 완전히 동일했음을 증명하지는 않는다. 클래스별 분포 차이가 있으므로 개별 percentile 이탈만으로 설정 불일치라고 판단하지 않는다.','','![47개 대비 3개 클래스](figures/new3_vs_reference47.png)']
 (OUT/'NEW3_COMPARISON_KO.md').write_text('\n'.join(lines)+'\n')
 print(json.dumps(summary,indent=2));print('Outside reference range:',outside)
if __name__=='__main__':main()

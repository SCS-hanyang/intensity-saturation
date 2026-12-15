"""Render final PC-wise direction agreement using equation_accuracy definitions."""
from pathlib import Path
import csv,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
HERE=Path('/path/to/workspace/Linear_CFG/local-collapse-linear-regime/paper/figures/app16/source/plot_final_directions.py').parent
z=np.load(HERE/'data/final_directions_top5.npz'); weights=z['weights'][1:]; ranks=np.arange(1,6)
assert len(z['class_ids'])==50
ratio=z['empirical_variance'][:,1:,:]/z['empirical_variance'][:,0:1,:]
shift=z['empirical_mean'][:,1:,:]-z['empirical_mean'][:,0:1,:]
h=z['h']; delta=z['delta_pc']
assert ratio.shape==shift.shape==(50,4,5)
items=[('variance','Variance increase',h>1,ratio>1),('variance','Variance decrease',h<1,ratio<1),('mean_shift','Positive mean shift',delta>0,shift>0),('mean_shift','Negative mean shift',delta<0,shift<0)]
summary=[]; panels=[]
for metric,title,selection,correct in items:
    counts=np.broadcast_to(selection.sum(0),(4,5)).copy()
    matches=(selection[:,None,:]&correct).sum(0)
    accuracy=np.divide(matches,counts,out=np.full((4,5),np.nan),where=counts>0)
    panels.append((title,accuracy,counts))
    for wi,w in enumerate(weights):
        for ri,r in enumerate(ranks): summary.append([metric,title,float(w),int(r),int(matches[wi,ri]),int(counts[wi,ri]),float(accuracy[wi,ri])])
assert np.all((h>1).sum(0)+(h<1).sum(0)==50)
assert np.all((delta>0).sum(0)+(delta<0).sum(0)==50)

def draw(indices,name,title):
    rows=len(indices)//2
    fig,axes=plt.subplots(rows,2,figsize=(11.5,3.65*rows+.65),squeeze=False,layout='constrained')
    for ax,index in zip(axes.flat,indices):
        label,acc,count=panels[index]
        im=ax.imshow(acc,vmin=0,vmax=1,cmap='RdYlGn',aspect='auto')
        for wi in range(4):
            for ri in range(5):
                val=acc[wi,ri]; text=f'{val:.2f}\n({count[wi,ri]})' if np.isfinite(val) else 'N/A\n(0)'
                ax.text(ri,wi,text,ha='center',va='center',fontsize=12,color='white' if val<.25 or val>.82 else 'black')
        ax.set_title(label,fontsize=14,pad=10)
        ax.set_xticks(np.arange(5),labels=ranks); ax.set_yticks(np.arange(4),labels=[f'{w:g}' for w in weights])
        ax.set_xlabel('Class eigenvectors rank',fontsize=12); ax.set_ylabel('CFG weight',fontsize=12); ax.tick_params(labelsize=12)
    cb=fig.colorbar(im,ax=axes.ravel().tolist(),fraction=.026,pad=.025); cb.set_label('Direction agreement across classes',fontsize=12)
    for ext in ['png','pdf','svg']: fig.savefig(HERE.parent/f'{name}.{ext}',dpi=250)
    plt.close(fig)
draw([0,1],'top5_pcwise_h_direction','Final variance direction · 50 classes')
draw([2,3],'top5_pcwise_mean_shift_direction','Final mean-shift direction · 50 classes')
draw([2,3,0,1],'top5_pcwise_final_directions','Final variance and mean-shift directions · 50 classes')
# Aggregate paired sign agreement over all 50 classes for each weight and PC.
overall_rows=[]
overall_values=[]
for label,predicted,empirical in [('Mean shift',delta,shift),('Variance scaling',h-1,ratio-1)]:
    correct=np.sign(predicted[:,None,:])==np.sign(empirical)
    matches=correct.sum(axis=0)
    acc=matches/len(z['class_ids'])
    counts=np.full(acc.shape,len(z['class_ids']),dtype=int)
    panels.append((label,acc,counts))
    overall_values.append(acc)
    for wi,w in enumerate(weights):
        for ri,r in enumerate(ranks):
            overall_rows.append([label,float(w),int(r),int(matches[wi,ri]),int(counts[wi,ri]),float(acc[wi,ri])])
# Confirm combined values equal the class-count-weighted sign-group accuracies.
for overall,groups in [(overall_values[0],[2,3]),(overall_values[1],[0,1])]:
    weighted=sum(panels[i][1]*panels[i][2] for i in groups)/50
    np.testing.assert_allclose(overall,weighted,atol=1e-14)
draw([4,5],'top5_pcwise_final_overall_agreement','')
with (HERE/'data/final_direction_overall_agreement_top5.csv').open('w',newline='') as f:
    wr=csv.writer(f); wr.writerow(['metric','weight','rank','matching_classes','total_classes','agreement']); wr.writerows(overall_rows)
np.savez_compressed(HERE/'data/final_direction_overall_agreement_top5.npz',weights=weights,ranks=ranks,class_ids=z['class_ids'],mean_shift_agreement=overall_values[0],variance_scaling_agreement=overall_values[1])
with (HERE/'data/final_direction_summary_top5.csv').open('w',newline='') as f:
    wr=csv.writer(f); wr.writerow(['metric','predicted_direction','weight','rank','matching_classes','group_classes','agreement']); wr.writerows(summary)
with (HERE/'data/final_direction_per_class_top5.csv').open('w',newline='') as f:
    wr=csv.writer(f); wr.writerow(['class_id','weight','rank','h','predicted_variance_ratio','empirical_variance_ratio','variance_direction_agreement','delta_pc','empirical_mean_shift','mean_shift_direction_agreement'])
    for ci,c in enumerate(z['class_ids']):
        for wi,w in enumerate(weights):
            for ri,r in enumerate(ranks):
                wr.writerow([c,w,r,h[ci,ri],h[ci,ri]**(w-1),ratio[ci,wi,ri],int(np.sign(h[ci,ri]-1)==np.sign(ratio[ci,wi,ri]-1)),delta[ci,ri],shift[ci,wi,ri],int(np.sign(delta[ci,ri])==np.sign(shift[ci,wi,ri]))])
report=dict(classes=50,samples_per_class_condition=10000,ranks=ranks.tolist(),weights=weights.tolist(),checkpoint='final',variance_increase_group_counts=(h>1).sum(0).tolist(),variance_decrease_group_counts=(h<1).sum(0).tolist(),mean_positive_group_counts=(delta>0).sum(0).tolist(),mean_negative_group_counts=(delta<0).sum(0).tolist(),overall_variance_agreement_by_weight=[float(np.mean(np.sign(h-1)==np.sign(ratio[:,wi]-1))) for wi in range(4)],overall_mean_shift_agreement_by_weight=[float(np.mean(np.sign(delta)==np.sign(shift[:,wi]))) for wi in range(4)])
(HERE/'final_directions_validation.json').write_text(json.dumps(report,indent=2)+'\n'); print(json.dumps(report,indent=2))

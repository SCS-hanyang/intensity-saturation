"""Plot paired per-class NRMSE(CFG) minus NRMSE(no guidance)."""
from pathlib import Path
import csv
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, FormatStrFormatter

HERE=Path('/path/to/workspace/Linear_CFG/local-collapse-linear-regime/paper/figures/app16/source/make_difference_figure.py').parent
cfg=np.load(HERE/'data/cfg_inputs.npz')
base=np.load(HERE/'data/no_guidance_inputs.npz')
np.testing.assert_array_equal(cfg['class_ids'],base['class_ids'])
np.testing.assert_array_equal(cfg['lambda_c'],base['lambda_c'])
np.testing.assert_array_equal(cfg['n_samples'],base['n_samples'])
cn=np.sqrt(cfg['squared_error_equation']/cfg['target_energy'])
bn=np.sqrt(base['squared_error']/base['target_energy'])
difference=cn-bn[:,None,:]
assert difference.shape==(50,4,30) and np.isfinite(difference).all()
mean=difference.mean(axis=0)
lo,hi=np.percentile(difference,[10,90],axis=0)
np.testing.assert_allclose(mean,cn.mean(axis=0)-bn.mean(axis=0)[None,:],atol=1e-14)
x=np.log(cfg['lambda_c'].mean(axis=0)); order=np.argsort(x)
np.savez_compressed(HERE/'data/nrmse_difference_top30.npz',class_ids=cfg['class_ids'],weights=cfg['weights'],ranks=np.arange(1,31),log_mean_eigenvalue=x,cfg_nrmse=cn,no_guidance_nrmse=bn,difference=difference,mean=mean,q10=lo,q90=hi)
with plt.rc_context({'font.family':'DejaVu Sans','mathtext.fontset':'cm'}):
    fig,ax=plt.subplots(figsize=(9.83,5.0),dpi=100)
    fig.subplots_adjust(left=.10,right=.983,bottom=.15,top=.98)
    for i,(weight,color) in enumerate(zip(cfg['weights'],['#6497ba','#5a9fc9','#2879b0','#084b83'])):
        ax.fill_between(x[order],lo[i,order],hi[i,order],color=color,alpha=.16,linewidth=0)
        ax.plot(x[order],mean[i,order],color=color,linewidth=2.8,marker='o',markersize=6,markerfacecolor='white',markeredgewidth=1.8,label=f'CFG, $w={weight:g}$')
    ax.axhline(0,color='#777777',linewidth=1.2,linestyle='--',zorder=1)
    ymin=min(0,float(lo.min())); ymax=float(hi.max()); pad=.06*(ymax-ymin)
    ax.set_ylim(ymin-pad,ymax+pad)
    ax.set_ylabel(r'$\Delta$NRMSE (CFG − no guidance)',fontsize=17)
    ax.set_xlabel(r'$\log\lambda_i$',fontsize=23,labelpad=3)
    ax.yaxis.set_major_locator(MultipleLocator(.1)); ax.yaxis.set_major_formatter(FormatStrFormatter('%.1f'))
    ax.xaxis.set_major_locator(MultipleLocator(.5)); ax.xaxis.set_major_formatter(FormatStrFormatter('%.1f'))
    ax.tick_params(axis='both',labelsize=15,length=7,width=1.4,pad=5)
    for spine in ax.spines.values(): spine.set_linewidth(1.5)
    ax.margins(x=.05); ax.set_axisbelow(True); ax.grid(color='#d9d9d9',linewidth=1.1,alpha=.8)
    leg=ax.legend(loc='upper right',frameon=True,fontsize=14,handlelength=1.6,borderpad=.35,labelspacing=.35)
    leg.get_frame().set_edgecolor('#cccccc'); leg.get_frame().set_linewidth(2)
    for ext in ['png','pdf','svg']: fig.savefig(HERE.parent/f'b_projection_linearity_difference.{ext}',dpi=300)
    plt.close(fig)
with (HERE/'data/nrmse_difference_summary_top30.csv').open('w',newline='') as f:
    writer=csv.writer(f); writer.writerow(['weight','rank','n_classes','log_mean_eigenvalue','mean_difference','q10_difference','q90_difference'])
    for i,w in enumerate(cfg['weights']):
        for r in range(30): writer.writerow([w,r+1,50,x[r],mean[i,r],lo[i,r],hi[i,r]])
with (HERE/'data/nrmse_difference_per_class_top30.csv').open('w',newline='') as f:
    writer=csv.writer(f); writer.writerow(['class_id','weight','rank','cfg_nrmse','no_guidance_nrmse','difference'])
    for c,cid in enumerate(cfg['class_ids']):
        for i,w in enumerate(cfg['weights']):
            for r in range(30): writer.writerow([cid,w,r+1,cn[c,i,r],bn[c,r],difference[c,i,r]])
report=dict(definition='NRMSE(CFG) - NRMSE(no guidance), paired by class and rank',classes=50,ranks=30,weights=cfg['weights'].tolist(),shading='10th–90th percentiles of per-class differences',mean_difference_range_by_weight={str(w):[float(mean[i].min()),float(mean[i].max())] for i,w in enumerate(cfg['weights'])})
(HERE/'difference_validation.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))

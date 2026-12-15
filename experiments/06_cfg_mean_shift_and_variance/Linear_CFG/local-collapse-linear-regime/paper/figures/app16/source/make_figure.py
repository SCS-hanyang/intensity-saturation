"""Recompute top-30 CPC coefficients, NRMSE, class summaries, and figure."""
from pathlib import Path
import csv
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, FormatStrFormatter
from cpc_equation import analytic_cfg_affines

HERE=Path('/path/to/workspace/Linear_CFG/local-collapse-linear-regime/paper/figures/app16/source/make_figure.py').parent
OUT=HERE.parent
cfg=np.load(HERE/'data/cfg_inputs.npz')
base=np.load(HERE/'data/no_guidance_inputs.npz')
gains=[]; shifts=[]
for i in range(len(cfg['class_ids'])):
    gain,shift=analytic_cfg_affines(cfg['lambda_c'][i],cfg['lambda_uc_projected'][i],cfg['weights']-1,float(cfg['sigma_max']),2048)
    np.testing.assert_allclose(gain,cfg['equation_gain'][i],rtol=1e-12,atol=1e-12)
    np.testing.assert_allclose(shift,cfg['equation_shift'][i],rtol=1e-12,atol=1e-12)
    gains.append(gain); shifts.append(shift)
cn=np.sqrt(cfg['squared_error_equation']/cfg['target_energy'])
bn=np.sqrt(base['squared_error']/base['target_energy'])
np.testing.assert_allclose(cn,cfg['nrmse_equation'],rtol=1e-12)
assert cn.shape==(50,4,30) and bn.shape==(50,30)
np.testing.assert_array_equal(cfg["class_ids"],base["class_ids"])
assert np.isfinite(cn).all() and np.isfinite(bn).all()
np.savez_compressed(HERE/'data/recomputed_results.npz',cfg_nrmse=cn,no_guidance_nrmse=bn,equation_gain=gains,equation_shift=shifts)
series=[('No guidance',base,bn,'#d62728')]+[(f'CFG, $w={w:g}$',cfg,cn[:,i],color) for i,(w,color) in enumerate(zip(cfg['weights'],['#084b83','#2879b0','#5a9fc9','#9ecae1']))]
summary=[]; per_class=[]
with plt.rc_context({'font.family':'DejaVu Sans','mathtext.fontset':'cm'}):
    fig,ax=plt.subplots(figsize=(9.83,5.0),dpi=100)
    fig.subplots_adjust(left=.088,right=.983,bottom=.15,top=.98)
    for label,data,values,color in series:
        x=np.log(data['lambda_c'].mean(0)); order=np.argsort(x)
        mean=values.mean(0); lo,hi=np.percentile(values,[10,90],axis=0)
        ax.fill_between(x[order],lo[order],hi[order],color=color,alpha=.16,linewidth=0)
        ax.plot(x[order],mean[order],color=color,linewidth=2.8,marker='o',markersize=6,markerfacecolor='white',markeredgewidth=1.8,label=label)
        for r in range(30):
            summary.append([label,r+1,len(values),x[r],mean[r],lo[r],hi[r]])
            for j,c in enumerate(data['class_ids']):
                per_class.append([label,int(c),r+1,int(data['n_samples'][j]),data['lambda_c'][j,r],values[j,r]])
    ax.set_ylim(.14,1.04); ax.set_yticks([.2,.4,.6,.8,1.])
    ax.set_ylabel('NRMSE',fontsize=18)
    ax.set_xlabel(r'$\log\lambda_i$',fontsize=23,labelpad=3)
    ax.yaxis.set_major_formatter(FormatStrFormatter('%.1f'))
    ax.xaxis.set_major_locator(MultipleLocator(.5)); ax.xaxis.set_major_formatter(FormatStrFormatter('%.1f'))
    ax.tick_params(axis='both',labelsize=15,length=7,width=1.4,pad=5)
    for spine in ax.spines.values(): spine.set_linewidth(1.5)
    ax.margins(x=.05); ax.set_axisbelow(True); ax.grid(color='#d9d9d9',linewidth=1.1,alpha=.8)
    leg=ax.legend(loc='upper right',ncol=1,frameon=True,fontsize=14,handlelength=1.6,borderpad=.35,labelspacing=.35)
    leg.get_frame().set_edgecolor('#cccccc'); leg.get_frame().set_linewidth(2)
    for ext in ['png','pdf','svg']: fig.savefig(OUT/f'b_projection_linearity.{ext}',dpi=300)
    plt.close(fig)
for filename,header,rows in [('summary_top30.csv',['condition','rank','n_classes','log_mean_eigenvalue','mean_nrmse','q10','q90'],summary),('per_class_top30.csv',['condition','class_id','rank','n_samples','eigenvalue','nrmse'],per_class)]:
    with (HERE/'data'/filename).open('w',newline='') as f:
        w=csv.writer(f); w.writerow(header); w.writerows(rows)
report={'ranks':30,'cfg_classes':50,'no_guidance_classes':50,'samples_per_class':10000,'weights':cfg['weights'].tolist(),'max_gain_difference':float(np.max(np.abs(np.asarray(gains)-cfg['equation_gain']))),'max_shift_difference':float(np.max(np.abs(np.asarray(shifts)-cfg['equation_shift']))),'nrmse_source':'Fresh evaluation of raw samples for all 50 classes; NRMSE reconstructed from saved SSE and target energy','no_guidance_source':'Fresh evaluation of raw w1 samples for the same 50 classes','reference':'/tmp/ris_before_height_expansion/b_projection_linearity.png','x':'natural log of mean eigenvalue by rank, identical 50-class cohort','shading':'10th–90th class percentiles','aggregation':'unweighted arithmetic mean of per-class NRMSE'}
(HERE/'validation.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))

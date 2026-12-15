import pathlib,csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=pathlib.Path(__file__).resolve().parent
rows=list(csv.DictReader((P/'data.csv').open()))
x=np.array([float(r['eca_base']) for r in rows]);d=np.array([float(r['eca_reduction']) for r in rows]);names=[r['method'] for r in rows]
colors=['#287fa6','#bf5139','#2e9873','#8b63b8','#222222','#d49a00','#ce69a8']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
for key,label,stem,ylim in [('hps_delta','Δ HPSv2.1','eca_vs_hps',(-.10,.32)),('precision_delta_pp','Δ Precision (percentage points)','eca_vs_precision',(-.15,1.65))]:
 y=np.array([float(r[key]) for r in rows])
 fig,ax=plt.subplots(figsize=(10,7.2));fig.subplots_adjust(left=.12,right=.96,bottom=.29,top=.86)
 ax.scatter(x,y,s=d*37000,c=colors,edgecolors='white',linewidth=1.1,zorder=3,alpha=.95)
 ax.axvline(.02656453,c='#888',ls='--',lw=1.1);ax.axhline(0,c='#888',ls=':',lw=1)
 ax.text(.0278,ylim[1]-.025*(ylim[1]-ylim[0]),'ImageNet train mean\nECA@10 = 0.02656453',va='top',fontsize=10,color='#666')
 offsets=([(15,5),(12,12),(15,7),(25,12),(15,12),(25,-19),(13,1)] if key=='hps_delta' else [(18,-12),(-65,18),(16,9),(25,18),(18,10),(25,-18),(15,4)])
 for i,(xx,yy,name,off) in enumerate(zip(x,y,names,offsets)):
  ax.annotate(name,(xx,yy),xytext=off,textcoords='offset points',fontsize=11,arrowprops=dict(arrowstyle='-',color='#aaa',lw=.7) if i in [3,5] else None)
 ax.set(xlabel='Baseline ECA@10',ylabel=label,xlim=(-.004,.113),ylim=ylim);ax.grid(alpha=.14)
 fig.suptitle('ECA reduction and '+('HPSv2.1' if key=='hps_delta' else 'precision')+' change',fontsize=18,y=.97)
 fig.text(.54,.895,'EDM2-S · 50,000 paired images per method',ha='center',fontsize=12,color='#555')
 handles=[ax.scatter([],[],s=v*37000,facecolors='#ddd',edgecolors='#777') for v in [.005,.015,.030]]
 ax.legend(handles,['0.005','0.015','0.030'],title='Absolute ECA reduction (bubble area)',ncol=3,loc='upper center',bbox_to_anchor=(.5,-.17),frameon=False,handletextpad=1.5,columnspacing=2.5)
 fig.text(.5,.015,'Δ = Ours − baseline. Ours: r=5; z_max=2 (CFG/APG/CFG++/interval), 2.5 (FDG/rescale/EP-CFG).\nTrain mean is a reference, not a threshold: original-resolution train images vs. 512×512 generated images.',ha='center',fontsize=8,color='#555')
 for ext in ['png','pdf','svg']:fig.savefig(P/f'{stem}.{ext}',dpi=200,bbox_inches='tight')
 plt.close(fig)
print('Saved two separate figures.')

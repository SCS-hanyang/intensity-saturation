"""Five publication-scale alternatives, all derived from the same 24 measurements."""
from pathlib import Path
import csv,os,json,hashlib
ROOT=Path('/path/to/workspace/Linear_CFG/brightness_guidance_3models_20260925/plot_paper_variants.py').parent;OUT=ROOT/'figures/paper_variants';OUT.mkdir(exist_ok=True)
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.mplcache'))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap,TwoSlopeNorm
from matplotlib.backends.backend_pdf import PdfPages
from PIL import Image,ImageOps,ImageDraw,ImageFont
SRC=ROOT/'figures/brightness_absolute_gap_reduction_data.csv'
rows=list(csv.DictReader(SRC.open()));assert len(rows)==24
for r in rows:
 for k in ['before','after','reduction_pct']:r[k]=float(r[k])
 assert np.isclose(r['reduction_pct'],100*(1-abs(r['after'])/abs(r['before'])))
D={(r['model'],r['guidance'],r['metric']):r for r in rows}
M=['EDM2-S','EDM2-XXL','DiT-XL/2'];G=['CFG','APG','CFG++','guidance interval'];K=['fid','recall']
TEAL='#17836f';ORANGE='#c26a38';INK='#27323c';GRAY='#81909c';BLUE='#316f9c'
MC=['#316f9c','#bd6540','#7955a0'];MARK=['o','s','^','D']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.titlesize':10,'axes.labelsize':8,
 'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#9ba7af','axes.linewidth':.65,
 'xtick.labelsize':7.5,'ytick.labelsize':8,'xtick.major.width':.6,'ytick.major.width':.6,
 'text.color':INK,'axes.labelcolor':INK,'xtick.color':INK,'ytick.color':INK,
 'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','savefig.facecolor':'white'})
pdf=PdfPages(OUT/'all_options.pdf');manifest=[]
def star(r):return '*' if r['reduction_pct']<0 and r['cubic_better_after']=='True' else ''
def save(fig,stem,title):
 for ext in ['png','pdf','svg']:fig.savefig(OUT/f'{stem}.{ext}',dpi=300,bbox_inches='tight',pad_inches=.08)
 pdf.savefig(fig,bbox_inches='tight',pad_inches=.08);plt.close(fig);manifest.append(dict(stem=stem,title=title))
def grid(ax):ax.set_axisbelow(True);ax.grid(color='#e6eaed',lw=.55);ax.spines['left'].set_visible(False)

# A: compact matrix with a symmetric color scale.
fig,axs=plt.subplots(1,3,figsize=(7.2,3.2),sharey=True)
cmap=LinearSegmentedColormap.from_list('gap',[ORANGE,'#fcfcfb',TEAL]);norm=TwoSlopeNorm(vmin=-150,vcenter=0,vmax=150)
for j,(ax,m) in enumerate(zip(axs,M)):
 a=np.array([[D[m,g,k]['reduction_pct'] for k in K] for g in G]);im=ax.imshow(a,cmap=cmap,norm=norm,aspect='auto')
 ax.set_title(m,pad=9,fontweight='bold');ax.set_xticks([0,1],['FID','Recall']);ax.set_yticks(range(4),G);ax.tick_params(length=0)
 for y,g in enumerate(G):
  for x,k in enumerate(K):
   r=D[m,g,k];v=r['reduction_pct'];ax.text(x,y,f'{v:+.1f}%{star(r)}',ha='center',va='center',fontsize=8.5,color='white' if abs(v)>100 else INK)
 for sp in ax.spines.values():sp.set_visible(False)
 ax.set_xticks(np.arange(-.5,2,1),minor=True);ax.set_yticks(np.arange(-.5,4,1),minor=True);ax.grid(which='minor',color='white',lw=2);ax.tick_params(which='minor',length=0)
fig.subplots_adjust(left=.19,right=.99,top=.88,bottom=.36,wspace=.20)
cax=fig.add_axes([.32,.18,.53,.035]);cb=fig.colorbar(im,cax=cax,orientation='horizontal',ticks=[-150,-100,-50,0,50,100,150]);cb.set_label('Absolute gap reduction (%)',labelpad=3)
fig.text(.59,.01,'FID: 9/12 reduced   |   Recall: 11/12 reduced   |   * wider gap favoring Ours',fontsize=7,ha='center')
save(fig,'A_heatmap','A · Compact annotated heatmap')

# B: grouped dot plots, positive and negative directions visible on a common scale.
fig,axs=plt.subplots(2,3,figsize=(7.2,4.4),sharex=True,sharey=True)
for row,k in enumerate(K):
 for col,m in enumerate(M):
  ax=axs[row,col];grid(ax);ax.axvspan(0,100,color='#eff7f4');ax.axvline(0,color=INK,lw=.8)
  for y,g in enumerate(G):
   r=D[m,g,k];v=r['reduction_pct'];color=TEAL if v>0 else ORANGE
   ax.plot([0,v],[y,y],color=color,lw=1.4);ax.scatter(v,y,s=26,color=color,marker='o' if k=='fid' else 's',zorder=4)
   ax.annotate(f'{v:+.0f}{star(r)}',(v,y),xytext=(4,0),textcoords='offset points',va='center',ha='left',fontsize=7)
  ax.set_yticks(range(4),G);ax.set_ylim(3.5,-.6);ax.set_xlim(-170,145);ax.set_xticks([-150,-75,0,75]);ax.tick_params(axis='y',length=0)
  if row==0:ax.set_title(m,fontweight='bold')
  if col==0:ax.set_ylabel('FID' if row==0 else 'Recall',fontweight='bold')
  if row==1:ax.set_xlabel('Gap reduction (%)')
fig.subplots_adjust(left=.21,right=.99,top=.92,bottom=.13,wspace=.15,hspace=.25)
fig.text(.21,.01,'Positive: narrower gap.  * Wider gap favors Ours after correction.  20/24 gaps reduced.',fontsize=7)
save(fig,'B_lollipop','B · Model-wise lollipop plots')

# C: before/after absolute metric gaps in original units, no relative normalization.
fig,axs=plt.subplots(1,2,figsize=(7.2,5.0),sharey=True);yy=np.arange(12)+np.repeat([0,.65,1.3],4)
labels=[g for m in M for g in G]
for ax,k in zip(axs,K):
 grid(ax)
 for i,(m,g) in enumerate((m,g) for m in M for g in G):
  r=D[m,g,k];a=abs(r['before']);b=abs(r['after']);color=TEAL if b<a else ORANGE
  ax.annotate('',(b,yy[i]),(a,yy[i]),arrowprops=dict(arrowstyle='->',color=color,lw=1.1,shrinkA=1,shrinkB=3,mutation_scale=7))
  ax.scatter(a,yy[i],s=22,facecolors='white',edgecolors=GRAY,linewidths=.9,zorder=4)
  ax.scatter(b,yy[i],s=24,color=color,zorder=5)
  if star(r):ax.annotate('*',(b,yy[i]),xytext=(3,3),textcoords='offset points',fontsize=8)
 ax.set_yticks(yy,labels);ax.set_ylim(yy[-1]+.6,-1.0);ax.tick_params(axis='y',length=0)
 ax.set_xlim(-.012,.47) if k=='fid' else ax.set_xlim(-.055,2.27)
 ax.set_title('FID absolute gap' if k=='fid' else 'Recall absolute gap',fontweight='bold')
 ax.set_xlabel('|Variant − only| (FID)' if k=='fid' else '|Variant − only| (percentage points)')
 for j,m in enumerate(M):ax.text(0,yy[4*j]-.72,m,transform=ax.get_yaxis_transform(),fontsize=8,fontweight='bold')
fig.legend(handles=[Line2D([],[],marker='o',mfc='white',mec=GRAY,lw=0,label='Original Ours'),Line2D([],[],marker='o',color=TEAL,lw=0,label='Corrected: narrower'),Line2D([],[],marker='o',color=ORANGE,lw=0,label='Corrected: wider')],loc='lower center',bbox_to_anchor=(.57,.047),ncol=3,frameon=False,fontsize=7)
fig.subplots_adjust(left=.21,right=.99,top=.93,bottom=.17,wspace=.18)
fig.text(.21,.005,'Arrows show the correction.  * Wider absolute gap favors Ours after correction.',fontsize=7)
save(fig,'C_paired_gaps','C · Before/after paired absolute gaps')

# D: parity view; each point is a model/guidance pair, all 24 values retained.
fig,axs=plt.subplots(1,2,figsize=(7.2,3.8))
for ax,k,lim in zip(axs,K,[.46,2.22]):
 grid(ax);ax.fill([0,lim,lim],[0,0,lim],color='#eff7f4');ax.plot([0,lim],[0,lim],ls='--',color=GRAY,lw=.9)
 for j,m in enumerate(M):
  for l,g in enumerate(G):
   r=D[m,g,k];ax.scatter(abs(r['before']),abs(r['after']),s=42,marker=MARK[l],color=MC[j],edgecolor='white',lw=.5,zorder=4)
   if r['reduction_pct']<0:
    ax.annotate(star(r) or '!',(abs(r['before']),abs(r['after'])),xytext=(4,4),textcoords='offset points',fontsize=9,fontweight='bold')
 ax.set_xlim(0,lim);ax.set_ylim(0,lim);ax.set_aspect('equal');ax.set_title(('FID: 9/12' if k=='fid' else 'Recall: 11/12')+' below diagonal',fontweight='bold')
 unit='FID' if k=='fid' else 'pp';ax.set_xlabel(f'Original absolute gap ({unit})');ax.set_ylabel(f'Corrected absolute gap ({unit})')
 ax.text(.97,.06,'Narrower gap',transform=ax.transAxes,ha='right',color=TEAL,fontsize=8)
handles=[Line2D([],[],color=c,marker='o',lw=0,label=m) for c,m in zip(MC,M)]+[Line2D([],[],color=INK,marker=q,lw=0,label=g) for q,g in zip(MARK,G)]
fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,.048),ncol=4,frameon=False,fontsize=7,columnspacing=1.1)
fig.subplots_adjust(left=.09,right=.985,top=.91,bottom=.27,wspace=.30)
fig.text(.09,.008,'* Wider gap favoring Ours.  ! Wider gap with worse FID (DiT guidance interval).',fontsize=7)
save(fig,'D_parity','D · Before/after parity scatter')

# E: two metrics together; points in upper right have narrower gaps in both metrics.
fig,axs=plt.subplots(1,3,figsize=(7.2,3.05),sharex=True,sharey=True)
for ax,m in zip(axs,M):
 grid(ax);ax.fill([0,110,110,0],[0,0,112,112],color='#e9f5ef');ax.axhline(0,color=GRAY,lw=.8);ax.axvline(0,color=GRAY,lw=.8)
 for i,g in enumerate(G):
  x=D[m,g,'fid']['reduction_pct'];y=D[m,g,'recall']['reduction_pct']
  ax.scatter(x,y,s=35,color=TEAL if x>0 and y>0 else ORANGE,marker=MARK[i],edgecolor='white',lw=.5,zorder=4)
  # Full method labels remain in the legend; numerals distinguish every marker.
  ax.annotate(str(i+1),(x,y),xytext=(4,4),textcoords='offset points',fontsize=8,fontweight='bold')
 ax.set_title(m,fontweight='bold');ax.set_xlim(-145,118);ax.set_ylim(-48,112);ax.set_xticks([-100,0,100]);ax.set_yticks([-40,0,40,80]);ax.set_xlabel('FID gap reduction (%)')
axs[0].set_ylabel('Recall gap reduction (%)')
handles=[Line2D([],[],marker=q,color=INK,lw=0,label=f'{i+1}: {g}') for i,(q,g) in enumerate(zip(MARK,G))]
fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.54,.055),ncol=4,frameon=False,fontsize=7)
fig.subplots_adjust(left=.095,right=.985,top=.87,bottom=.30,wspace=.12)
fig.text(.095,.01,'Upper-right quadrant: both gaps reduced (9/12 pairs). Colors encode gap reduction, not metric quality.',fontsize=7)
save(fig,'E_joint_reduction','E · Joint FID/recall reduction')
pdf.close()
# Selection sheet: raster composition is only a contact sheet of code-rendered plots.
w=1600;pad=36;tiles=[]
font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',26)
for rec in manifest:
 im=Image.open(OUT/(rec['stem']+'.png')).convert('RGB');im.thumbnail((w//2-pad*2,600))
 tile=Image.new('RGB',(w//2,660),'#f6f7f8');draw=ImageDraw.Draw(tile);draw.text((pad,12),rec['title'],font=font,fill=INK)
 tile.paste(im,((w//2-im.width)//2,65+(580-im.height)//2));tiles.append(tile)
canvas=Image.new('RGB',(w,3*660),'white')
for i,t in enumerate(tiles):canvas.paste(t,((i%2)*(w//2),(i//2)*660))
canvas.save(OUT/'selection_sheet.png')
(OUT/'provenance.json').write_text(json.dumps(dict(source=str(SRC),sha256=hashlib.sha256(SRC.read_bytes()).hexdigest(),n=24,reduced=20,variants=manifest),indent=2))
print(json.dumps(manifest,indent=2))

#!/usr/bin/env python3
"""Compact appendix grid with shared axes and curve-relative variance arrows."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch
from matplotlib.legend_handler import HandlerPatch

ROOT = Path('/path/to/workspace/Linear_CFG/local-collapse-linear-regime/paper/figures/app9/source/generate_figure.py').parents[1]
WEIGHTS = [1.,2.,2.5,3.,3.5]
COLORS = ['#404040','#5000ad','#ae209c','#ef695b','#ffc522']

class ArrowHandler(HandlerPatch):
    def create_artists(self, legend, handle, xd, yd, width, height, fontsize, trans):
        kind = handle.get_gid()
        if kind == 'mean':
            start,end = (0,height/2),(width,height/2)
        elif kind == 'down':
            start,end = (width/2,height),(width/2,0)
        else:
            start,end = (width/2,0),(width/2,height)
        return [FancyArrowPatch(start,end,transform=trans,arrowstyle='-|>',
            mutation_scale=6,lw=.7,color='black',shrinkA=0,shrinkB=0)]


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--rows',type=int,required=True)
    parser.add_argument('--cols',type=int,required=True)
    args=parser.parse_args()
    curves=pd.read_csv(ROOT/'source/curves.csv')
    arrows=pd.read_csv(ROOT/'source/arrows.csv').query('rank==1').set_index('class_idx')
    names=json.loads((ROOT/'source/class_names.json').read_text())
    classes=sorted(curves.class_idx.unique())
    assert len(classes)==50 and args.rows*args.cols>=50
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':6,'axes.linewidth':.5,
        'pdf.fonttype':42,'ps.fonttype':42,'mathtext.fontset':'dejavusans'})
    height=8.0 if args.rows<=13 else 10.0
    fig,axes=plt.subplots(args.rows,args.cols,figsize=(6.75,height),squeeze=False)
    fig.subplots_adjust(left=.065,right=.995,bottom=.053,top=.92,wspace=.045,hspace=.045)
    order=[]; audit=[]
    for i,c in enumerate(classes):
        row,col=divmod(i,args.cols)
        ax=axes[row,col]
        for j,w in enumerate(WEIGHTS):
            g=curves[(curves.class_idx==c)&(curves.weight==w)].sort_values('bin_index')
            x=g.mean_z.to_numpy(); y=g.mean_coverage.to_numpy()
            ax.plot(x,y,color=COLORS[j],ls='--' if j==0 else '-',lw=.72,zorder=3)
            if j==0: refx,refy=x,y
        ax.set(xlim=(-3.5,3.5),ylim=(0,1))
        for lo,hi in [(0,.25),(.5,.75)]: ax.axhspan(lo,hi,color='.965',lw=0,zorder=0)
        a=arrows.loc[c]
        direction=int(np.sign(a.mean_shift))
        style=dict(arrowstyle='-|>,head_length=.4,head_width=.22',lw=.75,
                   color='black',mutation_scale=5,shrinkA=0,shrinkB=0)
        ax.annotate('',xy=(.5+.12*direction,.86),xytext=(.5-.12*direction,.86),
                    xycoords='axes fraction',arrowprops=style,zorder=5)
        vd=int(np.sign(a.lambda_difference))
        for tail in (-3.1,3.1):
            baseline=float(np.interp(tail,refx,refy))
            gap=.025; length=.18
            available=baseline if vd>0 else 1-baseline
            length=min(length,available*.65)
            gap=min(gap,available*.2)
            tip=baseline-vd*gap
            start=tip-vd*length
            assert 0<=min(start,tip)<max(start,tip)<=1
            vertical_style = dict(style, lw=1.05, mutation_scale=6)
            ax.annotate('',xy=(tail,tip),xytext=(tail,start),arrowprops=vertical_style,zorder=5)
            audit.append(dict(class_idx=int(c),tail=tail,variance_direction=vd,w1_reference_y=baseline,arrow_start_y=start,arrow_tip_y=tip))
        # Only perimeter panels carry ticks; all titles and per-panel labels are omitted.
        bottom=i+args.cols>=len(classes)
        ax.set_xticks([-3,0,3] if bottom else [])
        yticks = ([.25,.75] + ([1.] if row==0 else []) + ([0.] if bottom else [])) if col==0 else []
        ax.set_yticks(yticks)
        ax.tick_params(axis='both',length=2,pad=1,labelsize=5.5)
        order.append(dict(position=i+1,row=row+1,column=col+1,class_idx=int(c),class_name=names[str(c)]))
    for ax in axes.flat[len(classes):]: ax.set_visible(False)
    fig.text(.53,.012,r'$z_1=u_1^\top(x_T-\mu_c)/\sigma_T$',ha='center',fontsize=8)
    fig.text(.009,.49,'Saturation area',va='center',rotation=90,fontsize=8)
    handles=[Line2D([],[],color=COLORS[j],ls='--' if j==0 else '-',lw=1.1,
                    label=r'$w=1$ (no guidance)' if j==0 else f'$w={w:g}$') for j,w in enumerate(WEIGHTS)]
    # One shared legend block, weight row followed by arrow row.
    for kind,label in [('mean','Mean shift'),('down','Variance suppression'),('up','Variance amplification')]:
        h=FancyArrowPatch((0,0),(1,0),label=label); h.set_gid(kind);handles.append(h)
    # Matplotlib fills legend columns vertically: five weights, then three arrows.
    handles.extend([Line2D([],[],ls="",label=" "),Line2D([],[],ls="",label=" ")])
    sequence=[0,5,1,6,2,7,3,8,4,9]
    fig.legend(handles=[handles[i] for i in sequence],loc='upper center',
        bbox_to_anchor=(.52,.994),ncol=5,frameon=False,fontsize=6.1,
        handlelength=1.8,columnspacing=1.2,labelspacing=.7,handler_map={FancyArrowPatch:ArrowHandler()})
    stem=ROOT/'linear_cfg_saturation_u1_appendix'
    for ext in ('png','pdf'): fig.savefig(stem.with_suffix('.'+ext),dpi=350)
    plt.close(fig)
    pd.DataFrame(order).to_csv(ROOT/'class_order.csv',index=False)
    pd.DataFrame(audit).to_csv(ROOT/'source/arrow_placement.csv',index=False)
    (ROOT/'source/layout.json').write_text(json.dumps(dict(rows=args.rows,columns=args.cols,
        order='row-major: left to right, then top to bottom',n_classes=50,
        width_inches=6.75,height_inches=height,ylim=[0,1],
        arrow_style='Equal nominal lengths; down arrows above w1 curve, up arrows below w1 curve; boundary-adaptive shortening',
        inputs='Exact original u1 bin means; all RIS; no composition filter'),indent=2)+'\n')
    caption='Mean saturation area versus centered initial-noise projection along the leading conditional covariance eigenvector, for 50 ImageNet classes and guidance weights w = 1, 2, 2.5, 3, and 3.5. Saturation requires all RGB absolute values to exceed 0.95. Horizontal arrows indicate the class-conditional mean-shift direction; downward and upward arrows indicate variance suppression and amplification, respectively. All panels share the same axis limits. Classes in row-major order (left to right, then top to bottom): '+ '; '.join(f"{r['class_name']} ({r['class_idx']})" for r in order)+'.'
    (ROOT/'caption.txt').write_text(caption+'\n')
    print(stem)

if __name__=='__main__': main()

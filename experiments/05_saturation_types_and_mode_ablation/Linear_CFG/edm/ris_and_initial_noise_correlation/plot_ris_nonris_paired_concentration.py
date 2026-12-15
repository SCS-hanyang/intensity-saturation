#!/usr/bin/env python3
"""Visualize within-image concentration differences using the validated paired summary."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D

from analyze_cfg_weight_signed_ris_balance import DEFAULT_RESULTS_ROOT, WEIGHTS, RIS_COVERAGE_THRESHOLDS

STEM='ris_nonris_paired_concentration'
SETS=('all_50','retained_40')
CATEGORIES=('both_black_white','one_color_dominant')
TITLES=('Both black and white','One-color-dominant')
COLORS=('#2368ad','#db802a')


def effect_plot(d,root):
    fig,axes=plt.subplots(2,3,figsize=(14.5,8.7),sharex=True,sharey=True)
    # Common data-derived axis covers every displayed 10th–90th-percentile interval, and zero.
    lower=min(0,np.floor(d.delta_p10.min()*2)/2)
    upper=max(0,np.ceil(d.delta_p90.max()*2)/2)
    label_x=upper+.48
    for ci,category in enumerate(CATEGORIES):
        for ti,t in enumerate(RIS_COVERAGE_THRESHOLDS):
            ax=axes[ci,ti]
            ax.axvspan(lower,0,color='#f8eee8',zorder=0)
            ax.axvspan(0,upper+.78,color='#f0f5f8',zorder=0)
            ax.axvline(0,color='#333333',lw=1.3,ls='--',zorder=1)
            for wi,w in enumerate(WEIGHTS):
                for si,name in enumerate(SETS):
                    r=d[(d.category==category)&(d.ris_min_coverage==t)&(d.weight==w)&(d.class_set==name)].iloc[0]
                    y=4-wi+(.14 if si==0 else -.14)
                    ax.plot([r.delta_p10,r.delta_p90],[y,y],color=COLORS[si],alpha=.65,lw=1.2,zorder=2)
                    ax.plot([r.delta_p25,r.delta_p75],[y,y],color=COLORS[si],lw=4,solid_capstyle='round',zorder=3)
                    ax.scatter(r.delta_median,y,s=32,facecolor='white',edgecolor=COLORS[si],lw=1.6,zorder=4)
                    ax.text(label_x,y,f'{r.delta_median:+.2f}',color=COLORS[si],ha='center',va='center',fontsize=9)
            ax.set_title(f'{TITLES[ci]}  |  RIS ≥ {t:.0%}',fontsize=12,pad=12)
            ax.set_xlim(lower,upper+.78); ax.set_ylim(-.5,4.5)
            ax.set_xticks(np.arange(np.ceil(lower),upper+1))
            ax.set_yticks(range(5),[f'{w:g}' for w in reversed(WEIGHTS)])
            ax.tick_params(labelsize=9)
            ax.spines[['top','right','left']].set_visible(False)
            ax.tick_params(axis='y',length=0)
            ax.grid(axis='x',alpha=.13)
            if ci==1: ax.set_xlabel('Within-image difference in effective mode count',fontsize=10)
            if ti==0: ax.set_ylabel('CFG weight',fontsize=11)
    fig.suptitle('How much more concentrated is RIS within the same image?',fontsize=19,y=.985)
    fig.text(.5,.93,r'$\Delta = N_{\mathrm{eff}}(\mathrm{non\!\! -\!\! RIS}) - N_{\mathrm{eff}}(\mathrm{RIS})$',ha='center',fontsize=16)
    fig.text(.5,.885,'Negative: non-RIS is more concentrated     |     0: equal concentration     |     Positive: RIS is more concentrated',ha='center',fontsize=10)
    handles=[Line2D([],[],color=color,marker='o',markerfacecolor='white',lw=3,label=label)
             for color,label in zip(COLORS,('All 50 classes','Retained 40 classes (same w1 filter)'))]
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,.065),ncol=2,frameon=False,fontsize=11)
    fig.text(.5,.041,'Dot / right-hand value: median     •     Thick segment: 25–75%     •     Thin segment: 10–90% of paired samples',ha='center',fontsize=10)
    fig.text(.5,.016,'Ranges show sample variation, not confidence intervals; the outer 20% is outside the whiskers. Each sample is differenced before aggregation.',ha='center',fontsize=9,color='#555555')
    fig.text(.5,-.007,'Same measured u1–u25 component-magnitude concentration, samples, masks and class filter. Positive values do not imply one-mode dominance.',ha='center',fontsize=9,color='#555555')
    fig.subplots_adjust(left=.065,right=.985,top=.815,bottom=.17,hspace=.33,wspace=.15)
    for ext in ('png','pdf'):
        fig.savefig(root/'figures'/f'{STEM}_difference.{ext}',dpi=210,bbox_inches='tight')
    plt.close(fig)


def probability_plot(d,root):
    fig,axes=plt.subplots(1,2,figsize=(13.8,5.5),sharey=True)
    norm=TwoSlopeNorm(vmin=0,vcenter=50,vmax=100)
    for ci,category in enumerate(CATEGORIES):
        ax=axes[ci]
        matrix=np.empty((5,6))
        for wi,w in enumerate(WEIGHTS):
            for si,name in enumerate(SETS):
                for ti,t in enumerate(RIS_COVERAGE_THRESHOLDS):
                    r=d[(d.category==category)&(d.ris_min_coverage==t)&(d.weight==w)&(d.class_set==name)].iloc[0]
                    matrix[wi,3*si+ti]=100*r.fraction_ris_more_concentrated
        im=ax.imshow(matrix,cmap='RdBu',norm=norm,aspect='auto')
        for (y,x),v in np.ndenumerate(matrix):
            ax.text(x,y,f'{v:.1f}%',ha='center',va='center',fontsize=12,color='white' if abs(v-50)>28 else '#18242b')
        ax.axvline(2.5,color='white',lw=4)
        ax.set_yticks(range(5),[f'{w:g}' for w in WEIGHTS])
        ax.set_xticks(range(6),['≥5%','≥10%','≥20%']*2)
        ax.set_xlabel('Sample RIS-area threshold',fontsize=10)
        if ci==0: ax.set_ylabel('CFG weight',fontsize=11)
        ax.set_title(TITLES[ci],fontsize=13,pad=37)
        ax.text(.25,1.035,'All 50 classes',transform=ax.transAxes,ha='center',fontsize=11)
        ax.text(.75,1.035,'Retained 40 classes',transform=ax.transAxes,ha='center',fontsize=11)
        ax.spines[:].set_visible(False); ax.tick_params(length=0,labelsize=10)
    fig.suptitle('In what fraction of images is RIS more concentrated?',fontsize=19,y=.99)
    fig.text(.5,.91,r'Percentage of paired samples with $N_{\mathrm{eff}}(\mathrm{RIS}) < N_{\mathrm{eff}}(\mathrm{non\!\! -\!\! RIS})$',ha='center',fontsize=11)
    fig.subplots_adjust(left=.055,right=.985,bottom=.29,top=.735,wspace=.1)
    cax=fig.add_axes([.31,.14,.38,.03])
    cbar=fig.colorbar(im,cax=cax,orientation='horizontal',ticks=[0,25,50,75,100])
    cbar.set_label('RIS more concentrated (%)  |  50% neutral reference',fontsize=9)
    cbar.ax.tick_params(labelsize=9)
    fig.text(.5,.015,'Frequency describes consistency of direction, not the magnitude of the difference. All paired samples are included.',ha='center',fontsize=9,color='#555555')
    for ext in ('png','pdf'):
        fig.savefig(root/'figures'/f'{STEM}_frequency.{ext}',dpi=210,bbox_inches='tight')
    plt.close(fig)


def main():
    root=DEFAULT_RESULTS_ROOT
    source=root/'tables/ris_nonris_concentration_class_filter_paired.csv'
    d=pd.read_csv(source)
    d=d[(d.scope=='u1_u25')&d.category.isin(CATEGORIES)].copy()
    assert len(d)==60
    assert not d.duplicated(['class_set','category','ris_min_coverage','weight']).any()
    q=d[['delta_p10','delta_p25','delta_median','delta_p75','delta_p90']].to_numpy()
    assert np.isfinite(q).all() and (np.diff(q,axis=1)>=0).all()
    assert d.fraction_ris_more_concentrated.between(0,1).all()
    assert (d.n_paired>0).all()
    effect_plot(d,root)
    probability_plot(d,root)
    (root/'tables'/f'{STEM}.md').write_text(
        '# Paired concentration visualization\n\n'
        'Source: `ris_nonris_concentration_class_filter_paired.csv`. No measurements, source data, masks, projections, class selection or concentration definitions are changed. All 60 plotted cohort summaries are read directly from the validated existing paired table.\n\n'
        'Difference: delta = N_eff(non-RIS) - N_eff(RIS), evaluated separately in every image before taking quantiles. This is not the difference of two cohort medians. Positive means RIS has fewer effective modes and hence greater concentration. Dots and numbers show median differences; thick intervals show sample 25th–75th percentiles, thin intervals show 10th–90th percentiles. These are sample spread, not confidence intervals. The outer 20% of the sample distribution is not represented by the whiskers. A common axis includes zero and all displayed intervals.\n\n'
        'Frequency: fraction of valid paired images with delta > 0. All images with both concentration indices defined contribute; exact ties do not count as positive. The color range is fixed at 0–100%, with a neutral midpoint of 50%, identically across panels. This measures directional consistency, not effect size.\n\n'
        'Both black/white and one-color-dominant cohorts, RIS >=5%, >=10%, >=20%, all five CFG weights, all 50 classes and the same retained 40 classes are included. Concentration remains based on absolute component-magnitude shares within u1–u25; it is not total RIS explained magnitude.\n\n'
        'Validation: all 60 cohort keys are unique and present, every quantile sequence is finite and ordered, every frequency is within [0,1], and every cohort has paired observations.\n')
    print('Saved paired difference and frequency figures; existing measurements unchanged.')


if __name__=='__main__':
    main()

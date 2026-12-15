"""Reproduce the three-panel paper figure from the accompanying source tables."""
from pathlib import Path
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter, FuncFormatter
from matplotlib.transforms import Bbox
import numpy as np
import pandas as pd

SOURCE=Path('/path/to/workspace/Linear_CFG/local-collapse-linear-regime/paper/figures/4.2/source/cfg_eigenmode_associations/generate_figure.py').parent
OUT=SOURCE.parents[1]
WEIGHTS=[1,2,2.5,3,3.5]
COLORS=['#252525','#8f21e7','#ef2f9b','#ff643d','#ffbd00']
THRESHOLD=.10


def main():
    plt.rcParams.update({'font.family':'serif','font.serif':['Liberation Serif','DejaVu Serif'],
        'mathtext.fontset':'stix','font.size':11,'axes.labelsize':11,'axes.titlesize':13,
        'xtick.labelsize':10,'ytick.labelsize':10,'axes.linewidth':.8,
        'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none'})
    projections=[pd.read_csv(SOURCE/f'projection_{name}.csv') for name in ['one_color','both']]
    occurrence=pd.read_csv(SOURCE/'occurrence.csv')
    occurrence=occurrence[np.isclose(occurrence.ris_min_coverage,THRESHOLD)].sort_values('weight')
    magnitude=pd.read_csv(SOURCE/'magnitude.csv')
    magnitude=magnitude[np.isclose(magnitude.ris_min_coverage,THRESHOLD)]
    np.testing.assert_array_equal(occurrence.weight,WEIGHTS)
    assert occurrence.n_total_samples.eq(500000).all() and occurrence.n_classes.eq(50).all()
    assert occurrence.pixel_threshold.eq(.95).all() and occurrence.minority_to_majority_min_ratio.eq(.05).all()
    np.testing.assert_array_equal(occurrence.n_ris_samples,
        occurrence.n_one_color_dominant+occurrence.n_balanced_black_white+occurrence.n_no_pure_black_or_white)
    categories=['one_color_dominant','both_black_white']
    for category,column in zip(categories,['n_one_color_dominant','n_balanced_black_white']):
        mag=magnitude[magnitude.category==category].sort_values('weight')
        np.testing.assert_array_equal(mag.weight,WEIGHTS)
        np.testing.assert_array_equal(mag.n_ris_samples,occurrence[column])
        np.testing.assert_allclose(mag[['u1_percent','u2_u9_percent','rest_percent']].sum(axis=1),100,atol=1e-8)
        for part in ['u1','u2_u9','rest']:
            np.testing.assert_allclose(mag[f'{part}_percent'],100*mag[f'{part}_signed_magnitude']/mag.total_absolute_magnitude,atol=1e-10)

    fig=plt.figure(figsize=(11.4,7.1),facecolor='white')
    # Four projection axes on the left, occurrence and contribution on the right.
    projection_axes=[];panel_a=[];panel_b=[];panel_c=[]
    panel_a.append(fig.text(.025,.975,'(a) Initial projection and saturation',fontsize=14,weight='bold',va='top'))
    for row,(table,label) in enumerate(zip(projections,['One color','Both black\nand white'])):
        y=.60 if row==0 else .155
        panel_a.append(fig.text(.014,y+.13,label,fontsize=11.5,weight='bold',va='center',ha='left'))
        for ri in range(2):
            ax=fig.add_axes([.165+ri*.275,y,.205,.255])
            projection_axes.append(ax);panel_a.append(ax)
            for weight,color in zip(WEIGHTS,COLORS):
                d=table[(table.weight==weight)&(table['rank']==ri+1)].sort_values('bin_index')
                assert len(d)==14 and int(d.n_samples.sum())==500000
                assert d.n_classes.eq(50).all() and d.ris_threshold.eq(.95).all()
                assert np.all(np.diff(d.mean_z)>0) and np.isfinite(d.mean_coverage).all()
                ax.plot(d.mean_z,d.mean_coverage,color=color,lw=1.6,ls='--' if weight==1 else '-',
                        solid_capstyle='round',label=rf'$w={weight:g}$')
            ax.set(xlim=(-3.5,3.5),ylim=(0,.5 if row==0 else .25),xticks=np.arange(-3,4),
                   yticks=np.arange(0,.501,.1) if row==0 else np.arange(0,.251,.05),
                   title=rf'$u_{{{ri+1}}}$',xlabel='Initial projection',ylabel='Mean RIS coverage')
            ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
            ax.spines[['top','right']].set_visible(False)
            ax.tick_params(length=3,pad=3)
    handles=[Line2D([],[],color=color,lw=1.6,ls='--' if w==1 else '-',label=rf'$w={w:g}$') for w,color in zip(WEIGHTS,COLORS)]
    legend=fig.legend(handles=handles,ncol=5,frameon=False,loc='upper center',bbox_to_anchor=(.398,.935),
                      columnspacing=1.5,handlelength=2.1,handletextpad=.6,fontsize=10)
    panel_a.append(legend)

    panel_b.append(fig.text(.735,.975,'(b) Occurrence',fontsize=14,weight='bold',va='top'))
    ax=fig.add_axes([.785,.61,.198,.275]);panel_b.append(ax)
    for col,color,label in [('n_one_color_dominant','#079b9e','One color'),('n_balanced_black_white','#be1955','Both')]:
        ax.plot(occurrence.weight,occurrence[col],color=color,marker='o',ms=4,lw=1.6,label=label)
    ax.set(xlim=(.85,3.65),ylim=(0,155000),xticks=WEIGHTS,yticks=[0,50000,100000,150000],
           title=r'RIS area $\geq 10\%$',xlabel='CFG weight',ylabel='Samples with RIS')
    ax.set_xticklabels([f'{w:g}' for w in WEIGHTS])
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value,pos:'0' if value==0 else f'{value/1000:g}k'))
    ax.tick_params(length=3,pad=3)
    ax.legend(loc='upper left',fontsize=10,frameon=True,edgecolor='.8',facecolor='white',borderpad=.4,handlelength=1.7)

    panel_c.append(fig.text(.735,.505,'(c) Eigenmode contribution',fontsize=12.5,weight='bold',va='top'))
    ax=fig.add_axes([.785,.165,.198,.235]);panel_c.append(ax)
    selected_weights=[1,2.5,3.5]
    positions=[0,1,2.35,3.35,4.7,5.7]
    selected=[]
    for w in selected_weights:
        for category in categories:
            d=magnitude[(magnitude.weight==w)&(magnitude.category==category)]
            assert len(d)==1
            selected.append(d.iloc[0])
    selected=pd.DataFrame(selected)
    base=np.zeros(6)
    for column,color,label in [('u1_percent','#008ffc',r'$u_1$'),('u2_u9_percent','#ff9128',r'$u_2$ to $u_9$'),('rest_percent','#aaaaaa','Rest')]:
        vals=selected[column].to_numpy()
        assert (vals>=0).all()
        ax.bar(positions,vals,width=.75,bottom=base,color=color,label=label,edgecolor='white',linewidth=.35)
        base+=vals
    np.testing.assert_allclose(base,100,atol=1e-8)
    ax.set(ylim=(0,100),xlim=(-.55,6.25),xticks=positions,yticks=np.arange(0,101,20),ylabel='Relative contribution')
    ax.set_xticklabels(['One','Both']*3,fontsize=8.5)
    ax.yaxis.set_major_formatter(PercentFormatter(100,decimals=0))
    ax.tick_params(length=2.5,pad=3)
    ax.spines[['top','right']].set_visible(False)
    for center,w in zip([.5,2.85,5.2],selected_weights):
        ax.text(center,-.22,rf'$w={w:g}$',transform=ax.get_xaxis_transform(),ha='center',va='top',fontsize=11)
    panel_c.append(fig.text(.884,.462,r'RIS pixels (area $\geq 10\%$)',ha='center',fontsize=11))
    leg=ax.legend(ncol=3,loc='lower center',bbox_to_anchor=(.48,1.015),frameon=False,
                  fontsize=9,handlelength=1.1,handletextpad=.45,columnspacing=.9,borderaxespad=0)
    caption=fig.text(.5,.04,'50 classes; 10,000 samples per class. One color: minority/majority < 5%; both: ≥ 5%.',
                     ha='center',fontsize=10)
    fig.canvas.draw()
    renderer=fig.canvas.get_renderer()
    for artist in fig.texts:
        box=artist.get_window_extent(renderer)
        assert box.x0>=0 and box.x1<=fig.bbox.x1 and box.y0>=0 and box.y1<=fig.bbox.y1
    for ext in ['png','pdf','svg']:
        fig.savefig(OUT/f'cfg_eigenmode_associations.{ext}',dpi=300,facecolor='white')
    # Export the same rendered panels as individual assembly assets.
    renderer=fig.canvas.get_renderer()
    for tag,artists in [('a',panel_a),('b',panel_b),('c',panel_c)]:
        boxes=[artist.get_tightbbox(renderer) for artist in artists]
        bbox=Bbox.union([box for box in boxes if box is not None]).transformed(fig.dpi_scale_trans.inverted()).padded(.06)
        for ext in ['png','pdf']:
            fig.savefig(OUT/f'cfg_eigenmode_associations_panel_{tag}.{ext}',dpi=300,bbox_inches=bbox,facecolor='white')
    plt.close(fig)
    projection_data=pd.concat([d.assign(category=category) for d,category in zip(projections,['one_color','both'])])
    projection_data=projection_data[projection_data['rank'].isin([1,2])]
    projection_data.to_csv(SOURCE/'plotted_projection_data.csv',index=False)
    occurrence.to_csv(SOURCE/'plotted_occurrence_data.csv',index=False)
    selected.to_csv(SOURCE/'plotted_contribution_data.csv',index=False)
    manifest=dict(output='cfg_eigenmode_associations',classes=50,samples_per_class=10000,samples_per_weight=500000,
        projection_weights=WEIGHTS,projection_ranks=[1,2],contribution_weights=selected_weights,
        pixel_threshold=.95,occurrence_and_contribution_min_ris_coverage=THRESHOLD,
        category_definition='B and W are all-channel pure-black/pure-white counts; max(B,W)>0; one color: min/max<0.05; both: min/max>=0.05',
        projection_definition='Mean of RIS area fraction times category indicator over all samples in each projection bin',
        projection_rendering='Original 14 bin means connected by line segments; reference w=1 dashed; saved x means and coverage unchanged',
        occurrence_definition='Number of category samples with RIS area >=10%, shown at their numeric CFG weight',
        contribution_definition='Signed RIS magnitude attribution: sum_RIS sign(x)*component / sum_RIS abs(x); u1, ranks2-9, residual including rank10',
        contribution_units='Each category/weight bar normalized to 100%',
        validation='All cohort counts agree between occurrence and contribution tables; all stacked shares agree with signed magnitude totals and sum to 100%; each projection curve uses all 500000 samples')
    (SOURCE/'figure_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(occurrence[['weight','n_one_color_dominant','n_balanced_black_white']].to_string(index=False))
    print(selected[['category','weight','u1_percent','u2_u9_percent','rest_percent']].to_string(index=False))
    print(OUT/'cfg_eigenmode_associations.png')


if __name__=='__main__':main()

#!/usr/bin/env python3
"""Compare three restrained direction encodings using the same class 143 curves."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from generate_selected_projection_ris import draw_panel

ROOT = Path('/path/to/workspace/Linear_CFG/local-collapse-linear-regime/paper/figures/4.2/source/generate_arrow_style_comparison.py').parent.parent

def main():
    plt.rcParams.update({"font.size": 8, "mathtext.fontset": "stix", "pdf.fonttype": 42})
    with np.load(ROOT / "source/combined_projection_ris.npz") as archive:
        data = {k: archive[k] for k in archive.files}
    index = int(np.flatnonzero(data["classes"] == 143)[0])
    fig, axes = plt.subplots(1, 3, figsize=(9, 2.8), sharey=True)
    for i, ax in enumerate(axes):
        draw_panel(ax, data, index)
        for annotation in list(ax.texts):
            if getattr(annotation, "arrow_patch", None) is not None:
                annotation.remove()
        for line in list(ax.lines):
            if line.get_linestyle() == ":":
                line.remove()
            else:
                line.set_linewidth(1)
                line.set_markersize(0)
        ax.set_ylim(0, 1)
        ax.set_yticks([0, .5, 1])
        ax.set_xlabel(r"$z_1$")
        if i: ax.set_ylabel("")
        ax.set_title(["(a) Math glyphs", "(b) Fine filled arrows", "(c) Chevrons"][i], fontsize=10, pad=12)
        if i == 0:
            for x,y,glyph in [(.5,.83,r"$\longrightarrow$"),(.18,.67,r"$\downarrow$"),(.82,.67,r"$\downarrow$")]:
                ax.text(x,y,glyph,transform=ax.transAxes,fontsize=23,ha="center",va="center",color="0.2")
        elif i == 1:
            for start,end in [((.41,.83),(.59,.83)),((.18,.75),(.18,.59)),((.82,.75),(.82,.59))]:
                ax.annotate("",xy=end,xytext=start,xycoords="axes fraction",
                            arrowprops=dict(arrowstyle="-|>,head_length=0.5,head_width=0.25",lw=.65,
                                            mutation_scale=7,color="0.2",shrinkA=0,shrinkB=0))
        else:
            # Short open chevrons emphasize direction without implying a magnitude.
            for xs,ys in [([.48,.52,.48],[.87,.83,.79]),([.15,.18,.21],[.69,.64,.69]),([.79,.82,.85],[.69,.64,.69])]:
                ax.plot(xs,ys,transform=ax.transAxes,color="0.2",lw=1.0,solid_capstyle="round",solid_joinstyle="round")
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="upper center",ncol=5,frameon=False,fontsize=8)
    fig.tight_layout(rect=(0,0,1,.86),w_pad=1.6)
    for ext in ("png","pdf"):
        fig.savefig(ROOT / f"arrow_style_comparison.{ext}",dpi=260,bbox_inches="tight")
    plt.close(fig)

if __name__ == "__main__":
    main()

"""Shared formatting for the app17 recall-matched figures."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.transforms import Bbox


def plot_metric(rows, metric, label, out):
    plt.rcParams.update({'font.size': 10, 'axes.edgecolor': '#b5b4ae',
                         'grid.color': '#e8e7e3', 'grid.linewidth': .6})
    fig, ax = plt.subplots(figsize=(8.5, 5), dpi=180)
    x = list(range(len(rows)))
    ax.plot(x, [r['baseline_'+metric] for r in rows], 'o-',
            color='#2a78d6', label='CFG (matched)', lw=1.6)
    orange, = ax.plot(x, [r['ours_'+metric] for r in rows], 's-',
                     color='#eb6834', label='CFG + Ours (fixed)', lw=1.6)
    annotations = []
    for i, row in enumerate(rows):
        suffix = '' if row['within_tolerance'] else '*'
        annotations.append(ax.annotate(
            f"{row['baseline_weight']:g}{suffix}",
            (i, row['baseline_'+metric]), xytext=(0, -15),
            textcoords='offset points', ha='center', fontsize=8*1.3,
            color='#2a78d6'))
    ax.set_xticks(x, [f"{r['ours_weight']:g}" for r in rows], rotation=45)
    ax.tick_params(axis='both', labelsize=10, colors='#555555')
    ax.set_xlabel('CFG weight', fontsize=10*1.5)
    ax.set_ylabel(label, fontsize=10*1.5)
    ax.grid(axis='y')
    ax.margins(y=.25)
    if metric == 'eca10':
        ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    orange_path = orange.get_path().transformed(ax.transData)
    marker_radius = (orange.get_markersize()/2 + 1.5)*fig.dpi/72
    marker_boxes = [Bbox.from_extents(px-marker_radius, py-marker_radius,
                                     px+marker_radius, py+marker_radius)
                    for px, py in orange_path.vertices]
    moved = []
    for i, annotation in enumerate(annotations):
        box = annotation.get_window_extent(renderer).padded(2*fig.dpi/72)
        if (orange_path.intersects_bbox(box, filled=False)
                or any(box.overlaps(marker) for marker in marker_boxes)):
            annotation.set_position((0, 10))
            annotation.set_verticalalignment('bottom')
            moved.append(rows[i]['ours_weight'])
    fig.canvas.draw()
    for ext in ('png', 'pdf'):
        fig.savefig(out/f'recall_matched_{metric}.{ext}', dpi=180)
    plt.close(fig)
    print(f'Saved {metric}; labels moved above CFG at x={moved}')

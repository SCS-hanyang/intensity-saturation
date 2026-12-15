"""Export individual panels at their original physical size and typography."""
from pathlib import Path
import contextlib
import io
import runpy
from unittest.mock import patch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.transforms import Bbox

SOURCE = Path('/path/to/workspace/Linear_CFG/local-collapse-linear-regime/paper/figures/app6/tmp/source/export_cfg_mechanism_panels.py').parent
OUT = SOURCE.parent.parent
# Build the existing figure without overwriting its summary exports.
with patch.object(Figure, 'savefig'), contextlib.redirect_stdout(io.StringIO()):
    state = runpy.run_path(str(SOURCE / 'plot_cfg_mechanism_summary.py'))
fig = state['fig']
axes = list(fig.axes)
axes[0].set_ylabel('Magnitude increase (%)')
axes[1].set_ylabel('Contribution (%)')
axes[3].set_ylabel('Contribution change (pp)')
axes[-1].set_ylabel('Saturated area (%)')
titles = [text for text in fig.texts if text.get_text().startswith(('(a) ', '(b) ', '(c) ', '(d) '))]
assert len(axes) == 6 and len(titles) == 4
panels = [
    ('leading_mode_magnitudes', [0]),
    ('regional_contribution_profiles', [1, 2]),
    ('regional_contribution_changes', [3, 4]),
    ('saturated_area', [5]),
]
original_positions = [ax.get_position().bounds for ax in axes]
for index, (name, selected) in enumerate(panels):
    for j, ax in enumerate(axes):
        ax.set_visible(j in selected)
    for text in fig.texts:
        text.set_visible(False)
    title = titles[index]
    title.set_text(title.get_text()[4:])
    title.set_visible(False)
    for legend in fig.legends:
        legend.set_visible(index == 1)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes = [axes[j].get_tightbbox(renderer) for j in selected]
    boxes.extend(legend.get_window_extent(renderer) for legend in fig.legends if legend.get_visible())
    bbox = Bbox.union(boxes).transformed(fig.dpi_scale_trans.inverted()).padded(.12)
    for ext in ['png', 'pdf']:
        fig.savefig(OUT / f'cfg_mechanism_{name}.{ext}', dpi=240, bbox_inches=bbox, facecolor='white')
    for j in selected:
        assert axes[j].get_position().bounds == original_positions[j]
    assert title.get_fontsize() == 12
    print(f'{name}: {bbox.width:.2f} × {bbox.height:.2f} inches; title 12 pt; axes size preserved')

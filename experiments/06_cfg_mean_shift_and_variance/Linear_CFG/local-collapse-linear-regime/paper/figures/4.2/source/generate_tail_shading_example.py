#!/usr/bin/env python3
"""Create the saturation figure with uniform tail-direction arrows."""
from pathlib import Path
import numpy as np
from PIL import Image
from matplotlib.figure import Figure
from matplotlib.ticker import FormatStrFormatter
from matplotlib.patches import FancyArrowPatch, Rectangle
from matplotlib.legend_handler import HandlerPatch
import generate_combined_figure as combined


class MeanShiftHandler(HandlerPatch):
    def create_artists(self, legend, orig_handle, xdescent, ydescent,
                       width, height, fontsize, trans):
        label = orig_handle.get_label()
        start = (-xdescent, height / 2 - ydescent)
        end = (width - xdescent, height / 2 - ydescent)
        mutation_scale, linewidth = 6, .7
        if label in ('variance decrease', 'variance increase'):
            center_y = height / 2 - ydescent
            original_gap = width / 2 + legend.handletextpad * fontsize
            arrow_x = width / 2 - xdescent + original_gap * .5
            start = (arrow_x, center_y + fontsize * .6)
            end = (arrow_x, center_y - fontsize * .6)
            mutation_scale, linewidth = 4, .5
            if label == 'variance increase':
                start, end = end, start
        arrow = FancyArrowPatch(start, end,
                                arrowstyle="-|>,head_length=.4,head_width=.165",
                                mutation_scale=mutation_scale, linewidth=linewidth, color="black",
                                shrinkA=0, shrinkB=0, transform=trans)
        return [arrow]


def main():
    original_savefig = Figure.savefig

    def save_example(fig, filename, *args, **kwargs):
        if not getattr(fig, '_tail_shading_added', False):
            selections = combined.read_rows('combined_selected_saturation_images.csv')
            image_axes = {ax.get_gid(): ax for ax in fig.axes if ax.images}
            assert len(image_axes) == len(selections) == 12
            for row in selections:
                ax = image_axes[f"{row['example_id']}_w{row['weight']}"]
                if not Path(row['source_array']).exists():
                    cached = combined.ROOT / 'source_images' / 'Figure2_shaded' / f"{ax.get_gid()}.png"
                    with Image.open(cached) as image:
                        ax.images[0].set_data(np.asarray(image).copy())
                    continue
                raw = np.asarray(np.load(row['source_array'], mmap_mode='r')
                                 [int(row['sample_index'])], dtype=np.float32)
                mask = np.all(np.abs(raw) > .95, axis=0)
                np.testing.assert_allclose(mask.mean(), float(row['satu_area']), rtol=0, atol=0)
                overlay = np.zeros((*mask.shape, 4), dtype=float)
                overlay[..., :3] = (1, .2, .2)
                overlay[..., 3] = mask * .12
                black_mask = np.all(raw < -.95, axis=0)
                overlay[..., 3][black_mask] = .25
                ax.imshow(overlay, interpolation='nearest', aspect='auto')
            for legend in fig.legends:
                for text in legend.get_texts():
                    text.set_fontsize(5.5)
                    text.set_text(text.get_text().replace("reference", "no guidance"))
            plots = [ax for ax in fig.axes if ax.get_xlabel() == r'$z_1$']
            # Reclaim the space released by smaller labels within the same canvas.
            def expand_x(x):
                return .078 + (x - .086) * (.989 - .078) / (.989 - .086)

            for ax in plots:
                ax.yaxis.set_major_formatter(FormatStrFormatter('%g'))
                ax.xaxis.label.set_fontsize(ax.xaxis.label.get_fontsize() * .9)
                ax.yaxis.label.set_fontsize(ax.yaxis.label.get_fontsize() * .9)
                for label in ax.get_xticklabels() + ax.get_yticklabels():
                    label.set_fontsize(label.get_fontsize() * .9)
            for text in fig.texts:
                if text.get_text() in ("no\nguidance", "CFG", "Decreased intensity saturation", "Increased intensity saturation"):
                    text.set_fontsize(text.get_fontsize() * .9)
                    text.set_x(expand_x(text.get_position()[0]))
            for ax in fig.axes:
                if ax.images:
                    pos = ax.get_position().frozen()
                    ax.set_position([expand_x(pos.x0), pos.y0 - .003,
                                     expand_x(pos.x1) - expand_x(pos.x0), pos.height + .006])
            for box in fig.artists:
                if isinstance(box, Rectangle):
                    x, y = box.get_xy()
                    new_right = expand_x(x + box.get_width())
                    box.set_x(expand_x(x))
                    box.set_width(new_right - expand_x(x))
                    box.set_y(y - .003)
                    box.set_height(box.get_height() + .006)
            positions = [ax.get_position().frozen() for ax in plots]
            gap = (positions[1].x0 - positions[0].x1) / 2
            width = (positions[-1].x1 - (positions[0].x0 - .008) - 2 * gap) / 3
            for i, ax in enumerate(plots):
                pos = positions[i]
                x = positions[0].x0 - .008 + i * (width + gap)
                ax.set_position([x, pos.y0 - .006, width, pos.height + .009])
                title = next(t for t in fig.texts if t.get_text().startswith(f"({chr(97+i)})"))
                title.set_x(x + width / 2)
                title.set_y(pos.y1 + (title.get_position()[1] - pos.y1) / 3)
                title.set_fontweight("normal")
                title.set_fontsize(title.get_fontsize() * .9)
                # Verified against torchvision's ImageNet-1K category list.
                title.set_text(f"({chr(97+i)}) {('Oystercatcher', 'Skunk', 'Ballpoint pen')[i]}")
            for panel_index, ax in enumerate(plots):
                if ax.get_xlabel() != r'$z_1$':
                    continue
                for annotation in list(ax.texts):
                    if getattr(annotation, 'arrow_patch', None) is not None:
                        start_x, _ = annotation.get_position()
                        end_x, _ = annotation.xy
                        if np.isclose(start_x, end_x):
                            annotation.remove()
                        else:
                            center_x = (start_x + end_x) / 2
                            annotation.set_position((center_x + 1.2 * (start_x - center_x),
                                                     annotation.get_position()[1]))
                            annotation.xy = (center_x + 1.2 * (end_x - center_x), annotation.xy[1])
                            annotation.arrow_patch.set_arrowstyle(
                                "-|>", head_length=.4, head_width=.165)
            # All panels retain total saturation from combined_projection_ris.npz:
            # mean pixel fraction with all RGB absolute values > 0.95, all samples.
            # Panels (a) and (b) use 1.5 times the base gap; lengths remain equal.
            base_arrow_gap, arrow_length = .035, .09
            for panel_index, ax in enumerate(plots):
                arrow_gap = base_arrow_gap * (1.5 if panel_index < 2 else 1)
                x, y = ax.lines[0].get_data()
                direction = -1 if panel_index < 2 else 1
                for z in (-3.1, 3.1):
                    reference_y = float(np.interp(z, x, y))
                    local_gap = arrow_gap + (.10 if panel_index == 1 and z > 0 else 0)
                    tip_y = reference_y - direction * local_gap
                    tail_y = tip_y - direction * arrow_length
                    assert 0 < min(tip_y, tail_y) < max(tip_y, tail_y) < 1
                    arrow = ax.annotate(
                        "", xy=(z, tip_y), xytext=(z, tail_y),
                        xycoords="data", textcoords="data",
                        arrowprops=dict(arrowstyle="-|>,head_length=.4,head_width=.22",
                                        color="black", linewidth=1.0, mutation_scale=6,
                                        shrinkA=0, shrinkB=0), zorder=10)
                    arrow.set_gid("tail_variance_arrow")
                    np.testing.assert_allclose(abs(arrow.xy[1] - reference_y), local_gap)
            fig.legend(handles=[FancyArrowPatch((0, 0), (1, 0), label='Mean shift'),
                                FancyArrowPatch((0, 1), (0, 0), label='variance decrease'),
                                FancyArrowPatch((0, 0), (0, 1), label='variance increase')],
                       loc='center', bbox_to_anchor=(.54,.932), ncol=3, frameon=False,
                       handler_map={FancyArrowPatch: MeanShiftHandler()},
                       fontsize=5.5, handlelength=1.8)
            fig._tail_shading_added = True
        path = Path(filename).with_name('linear_cfg_saturation_tail_shading' + Path(filename).suffix)
        return original_savefig(fig, path, *args, **kwargs)

    Figure.savefig = save_example
    try:
        combined.main()
    finally:
        Figure.savefig = original_savefig


if __name__ == '__main__':
    main()

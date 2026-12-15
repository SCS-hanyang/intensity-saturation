#!/usr/bin/env python3
"""Create a separate mechanism-label example while preserving the main figure."""
from pathlib import Path

from matplotlib.figure import Figure
import generate_combined_figure as combined


def main():
    original_savefig = Figure.savefig

    def save_example(fig, filename, *args, **kwargs):
        if not getattr(fig, "_mechanism_labels_added", False):
            for ax in fig.axes:
                for annotation in ax.texts:
                    arrow = getattr(annotation, "arrow_patch", None)
                    if arrow is not None:
                        start = annotation.get_position()
                        end = annotation.xy
                        center = tuple((a + b) / 2 for a, b in zip(start, end))
                        annotation.set_position(tuple(c + (a - c) / 3 for a, c in zip(start, center)))
                        annotation.xy = tuple(c + (b - c) / 3 for b, c in zip(end, center))
                        arrow.set_arrowstyle("->", head_length=.38, head_width=.20)
                        arrow.set_mutation_scale(2)
                        arrow.set_linewidth(.65)
                        arrow.set_capstyle("round")
                        arrow.set_joinstyle("round")
                        arrow.set_color("0.15")
            fig.text(.54, .932,
                     "→ Mean shift    |    ↓ Variance suppression    |    ↑ Variance amplification",
                     ha="center", va="center", fontsize=5.5, color="0.25")
            fig._mechanism_labels_added = True
        path = Path(filename).with_name("linear_cfg_saturation_mechanism_example" + Path(filename).suffix)
        return original_savefig(fig, path, *args, **kwargs)

    Figure.savefig = save_example
    try:
        combined.main()
    finally:
        Figure.savefig = original_savefig
    print(combined.ROOT / "linear_cfg_saturation_mechanism_example.png")


if __name__ == "__main__":
    main()

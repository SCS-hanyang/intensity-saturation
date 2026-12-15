"""Regenerate the three original app17 figures from measured matching data."""
import json
from pathlib import Path
from plot_style import plot_metric

SOURCE = Path('/path/to/workspace/Linear_CFG/local-collapse-linear-regime/paper/figures/app17/source/plot_matched_metrics.py').parent
rows = json.loads((SOURCE/'matching.json').read_text())['rows']
for metric, label in [('eca10', 'ECA@10 (lower is better)'),
                      ('precision', 'Precision (higher is better)'),
                      ('saturation', 'HSV saturation (lower is better)')]:
    plot_metric(rows, metric, label, SOURCE.parent)

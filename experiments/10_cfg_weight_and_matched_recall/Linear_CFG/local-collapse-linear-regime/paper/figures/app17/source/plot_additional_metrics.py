"""Plot FD DINOv2 and completed HPSv2.1 using the fixed Ours recall matching."""
import csv,json
from pathlib import Path
from plot_style import plot_metric
SOURCE=Path('/path/to/workspace/Linear_CFG/local-collapse-linear-regime/paper/figures/app17/source/plot_additional_metrics.py').parent
OUT=SOURCE.parent
pairs=json.loads((SOURCE/'matching.json').read_text())['rows']
records={r['run']:r for r in json.loads((SOURCE/'metrics_20k.json').read_text())}
for metric,label in [('fd_dinov2','FD DINOv2 (lower is better)'),('hpsv2_1','HPSv2.1 (higher is better)')]:
    rows=[];missing=[]
    for p in pairs:
        row={k:p[k] for k in ['baseline_run','ours_run','baseline_weight','ours_weight','baseline_recall','ours_recall','recall_delta','within_tolerance']}
        for prefix in ('baseline','ours'):
            run=p[prefix+'_run']
            if metric=='fd_dinov2': value=records[run][metric]
            else:
                path=OUT/'results'/run/'hps.json'
                if not path.exists(): missing.append(run);continue
                payload=json.loads(path.read_text());assert payload['n']==20000
                value=payload[metric]
            row[prefix+'_'+metric]=value
        if 'baseline_'+metric in row and 'ours_'+metric in row:
            row['delta_'+metric]=row['ours_'+metric]-row['baseline_'+metric];rows.append(row)
    if missing:
        print(f'{metric}: awaiting {len(set(missing))} runs');continue
    with (OUT/f'recall_matched_{metric}.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    plot_metric(rows, metric, label, OUT)

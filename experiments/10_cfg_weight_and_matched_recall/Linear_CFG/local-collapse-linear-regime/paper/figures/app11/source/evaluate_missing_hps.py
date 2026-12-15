"""Reuse app17 evaluator for the five additional same-weight comparison runs."""
import json,sys
from pathlib import Path
SOURCE=Path('/path/to/workspace/Linear_CFG/local-collapse-linear-regime/paper/figures/app11/source/evaluate_missing_hps.py').parent
sys.path.insert(0,str(SOURCE.parent.parent/'app17/source'))
import evaluate_hps

def selected():
    return json.loads((SOURCE/'missing_hps_runs.json').read_text())

if __name__=='__main__':
    evaluate_hps.OUT=SOURCE.parent
    evaluate_hps.selected=selected
    evaluate_hps.main()

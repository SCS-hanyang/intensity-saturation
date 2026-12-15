"""Fixed paper cases and configurable asset locations."""

import json
from pathlib import Path
from . import ROOT

MODELS = ("edm2-s", "edm2-xxl", "dit-xl2")
GUIDANCE = ("cfg", "apg", "cfgpp", "interval")
VARIANTS = ("base", "ours")


def cases():
    return json.loads((ROOT / "configs/cases.json").read_text())


def get_case(case_id):
    for case in cases():
        if case["id"] == case_id:
            return case
    raise ValueError(f"Unknown case: {case_id}")


def assets(path):
    path = Path(path).resolve()
    data = json.loads(path.read_text())

    def resolve(value):
        p = Path(value).expanduser()
        return str((path.parent / p).resolve()) if not p.is_absolute() else str(p)

    for spec in data["models"].values():
        for key in list(spec):
            spec[key] = resolve(spec[key])
    for key in list(data["evaluation"]):
        data["evaluation"][key] = resolve(data["evaluation"][key])
    return data


def validate_case(case):
    canonical = get_case(case["id"])
    if case != canonical:
        raise ValueError("Case settings differ from the fixed paper protocol.")

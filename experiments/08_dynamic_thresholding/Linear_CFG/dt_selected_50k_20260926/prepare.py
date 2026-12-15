"""Preserve all pilot PNGs in the 50k output using same-filesystem hard links."""
import hashlib
import json
import os
from pathlib import Path

HERE = Path('/path/to/workspace/Linear_CFG/dt_selected_50k_20260926/prepare.py').parent
BASE = Path('/path/to/outputs')
TAGS = ['p0.95', 'p0.97', 'p0.99']
records = {}
for tag in TAGS:
    source = BASE / 'generated_10k/dt_percentile_sweep' / tag / 'cfg_dt'
    target = BASE / 'generated_50k/dt_percentile_sweep' / tag / 'cfg_dt'
    cfg = json.loads((source / 'config.json').read_text())
    assert cfg['status'] == 'complete' and cfg['png_count'] == 10000
    assert cfg['treatment']['percentile'] == float(tag[1:])
    assert cfg['guidance'] == {'kind': 'cfg', 'weight': 4.0}
    snapshot = HERE / 'provenance' / tag
    snapshot.mkdir(parents=True, exist_ok=True)
    (snapshot / 'pilot_config.json').write_text((source / 'config.json').read_text())
    (snapshot / 'pilot_manifest.csv').write_bytes((source / 'manifest.csv').read_bytes())
    if (target / 'config.json').exists():
        prior = json.loads((target / 'config.json').read_text())
        for k in ['guidance', 'treatment', 'activation', 'sampler']:
            assert prior[k] == cfg[k], (tag, k)
        (snapshot / 'prior_50k_config.json').write_text((target / 'config.json').read_text())
    before = sum(1 for _ in (target / 'images').glob('*/*.png'))
    linked = overlap = 0
    for c in range(1000):
        for j in range(10):
            i = c * 50 + j
            rel = f'images/class{c:04d}/img{i:08d}.png'
            src, dst = source / rel, target / rel
            assert src.is_file()
            dst.parent.mkdir(parents=True, exist_ok=True)
            if dst.exists():
                assert os.path.samefile(src, dst) or hashlib.sha256(src.read_bytes()).digest() == hashlib.sha256(dst.read_bytes()).digest(), (tag, i)
                overlap += 1
            else:
                os.link(src, dst)
                linked += 1
    after = sum(1 for _ in (target / 'images').glob('*/*.png'))
    assert after == before + linked
    records[tag] = dict(pilot_images=10000, prior_50k_images=before, overlap=overlap,
                        linked_from_pilot=linked, available_images=after, to_generate=50000-after,
                        source=str(source), target=str(target))
(HERE / 'preparation.json').write_text(json.dumps(records, indent=2))
print(json.dumps(records, indent=2))

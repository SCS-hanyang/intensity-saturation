"""Compare generated conditional/unconditional top-five eigenspaces, no generation."""
from pathlib import Path
import csv
import json
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path('/path/to/outputs/Covariance_ImageNetGenerated')
classes = json.loads((ROOT / 'manifest.json').read_text())['classes']
assert len(classes) == len(set(classes)) == 50

def basis(path):
    u, s, vh = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
    values = s[:6].double().numpy().copy()
    assert np.all(values[:-1] >= values[1:])
    v = u[:, :5].double().numpy().copy()
    assert v.shape == (12288, 5) and np.isfinite(v).all()
    error = float(np.max(np.abs(v.T @ v - np.eye(5))))
    # Stored low-precision eigenvectors need QR before measuring subspace overlap.
    assert np.linalg.matrix_rank(v) == 5
    q = np.linalg.qr(v)[0]
    assert np.max(np.abs(q.T @ q - np.eye(5))) < 1e-12
    return q, error

uncond_path = SOURCE / 'uncond/covariance.pt'
qu, uncond_error = basis(uncond_path)
rows = []
for c in classes:
    path = SOURCE / f'class_{c}/covariance.pt'
    qc, error = basis(path)
    cross = qu.T @ qc
    overlap = float(np.sum(cross**2) / 5)
    assert np.isclose(overlap, np.mean(np.linalg.svd(cross, compute_uv=False)**2), atol=1e-12)
    assert 0 <= overlap <= 1 + 1e-12
    rows.append(dict(class_id=c, overlap=overlap, gram_error=error, conditional_path=str(path)))

a = np.array([r['overlap'] for r in rows])
summary = dict(comparison='Generated class-conditional versus generated unconditional, EDM ImageNet-64 RGB',
               k=5, class_count=len(classes), classes=classes,
               definition='||Q_uncond.T @ Q_class||_F^2 / 5; QR-orthonormalized top-five stored U columns',
               mean=float(a.mean()), variance_population_ddof0=float(a.var(ddof=0)),
               variance_sample_ddof1=float(a.var(ddof=1)), median=float(np.median(a)),
               std_population=float(a.std(ddof=0)), min=float(a.min()), max=float(a.max()),
               unconditional_path=str(uncond_path), unconditional_gram_error=uncond_error,
               max_conditional_gram_error=max(r['gram_error'] for r in rows))
with (ROOT / 'tables/generated_conditional_unconditional_top5.csv').open('w') as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
(ROOT / 'generated_conditional_unconditional_top5.json').write_text(json.dumps(summary, indent=2) + '\n')
print(json.dumps(summary, indent=2))

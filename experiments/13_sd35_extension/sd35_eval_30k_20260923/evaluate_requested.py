import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
from edm2 import metrics_common as mc
from sd21.evaluate import IndexedImageDataset
from sd35.common import image_path, read_jsonl

root = Path('/path/to/workspace/sd35_eval_30k_20260923/evaluate_requested.py').parent
method = sys.argv[1]
records = read_jsonl(root / '_reference/prompts/coco30k.jsonl')
assert len(records) == 30000
paths = [image_path(root / method / 'coco', r) for r in records]
assert all(p.is_file() for p in paths)
device = torch.device('cuda')
torch.set_num_threads(8)
start = time.time()
reference_path = root / '_reference/coco2017_val_inception_1024.pt'
reference = torch.load(reference_path, map_location='cpu', weights_only=False)
detector = mc.InceptionV3Detector()
acc = mc.FeatureAccumulator(detector.feature_dim, device)
fake = torch.empty((len(paths), detector.feature_dim), device=device)
sat = np.empty(len(paths), dtype=np.float64)
loader = torch.utils.data.DataLoader(IndexedImageDataset(paths), batch_size=32, num_workers=8, shuffle=False)
written = 0
with torch.inference_mode():
    for images, indices in loader:
        assert indices.tolist() == list(range(written, written + len(images)))
        images = images.to(device)
        saturation, _ = mc.saturation_contrast(images)
        features = detector(images.permute(0, 3, 1, 2).contiguous()).float()
        acc.add(features)
        fake[written:written + len(images)] = features
        sat[written:written + len(images)] = saturation.cpu().numpy()
        written += len(images)
        if written % 640 == 0 or written == len(paths):
            print(f'{method}: Inception/saturation {written}/{len(paths)}', flush=True)
assert written == 30000
mu, covariance = acc.finalize()
fid = mc.frechet_distance(mu, covariance, np.asarray(reference['mu']), np.asarray(reference['covariance']))
precision, recall = mc.precision_recall(reference['features'].to(device).float(), fake, 3, 512)
result = dict(method=method, n=written, fid=float(fid), precision=float(precision), recall=float(recall),
              saturation=float(sat.mean()), reference=str(reference_path.resolve()),
              reference_n=len(reference['features']), reference_preprocessing=reference.get('preprocessing'),
              detector='StyleGAN3 InceptionV3', pr_k=3, seconds=time.time()-start,
              gpu=torch.cuda.get_device_name(), job_id=os.environ.get('SLURM_JOB_ID'))
np.savez(root / method / 'saturation_n30000.npz', saturation=sat)
(root / method / 'requested_n30000.json').write_text(json.dumps(result, indent=2)+'\n')
print(json.dumps(result), flush=True)

"""Numerical and provenance checks; no pretrained model inference."""
import json
import tempfile
from pathlib import Path
import unittest
import torch
from diffusers import DDIMScheduler
from common import subset, indices, image_rel, valid_record, atomic_json, sha
from generate import noise_cpu, edm_update, ddim_update, edm

class Contracts(unittest.TestCase):
    def test_fid_analytic_gaussians(self):
        import numpy as np
        from metric_ops import frechet_distance
        # Diagonal Gaussians: mean squared difference plus squared std difference.
        ma=np.array([0.,1.]); mb=np.array([2.,3.])
        sa=np.diag([1.,4.]); sb=np.diag([9.,16.])
        self.assertAlmostEqual(frechet_distance(ma,sa,mb,sb),16.)
        self.assertAlmostEqual(frechet_distance(ma,sa,ma,sa),0.)

    def test_balanced_nested_shards(self):
        sub=subset()
        self.assertEqual(len(set(sub)),8000)
        for c in range(1000): self.assertEqual(sum(i//50==c for i in sub),8)
        shards=[set(sub[s::3]) for s in range(3)]
        self.assertEqual(set.union(*shards),set(sub))
        self.assertFalse(shards[0]&shards[1] or shards[0]&shards[2] or shards[1]&shards[2])
        self.assertEqual(len(set(indices("50k"))-set(sub)),42000)

    def test_original_noise_and_batch_independence(self):
        ids=[0,49,50,12345,49999]
        original=edm.make_initial_noise(ids,(4,64,64),torch.device("cpu"))
        self.assertTrue(torch.equal(noise_cpu(ids).double(),original))
        self.assertTrue(torch.equal(noise_cpu(ids),torch.cat([noise_cpu([i]) for i in ids])))

    def test_ve_ddim_unconditional_limit_and_renoising(self):
        x=torch.tensor([2.,-3.],dtype=torch.float64); dc=torch.tensor([.8,-.2]); du=torch.tensor([.1,.3])
        result=edm_update(x,dc,du,2.,.5)
        expected=du.double()+.6*(dc.double()-du.double())+.25*(x-du.double())
        torch.testing.assert_close(result,expected)
        torch.testing.assert_close(edm_update(x,dc,du,2.,.5,0),x+(.5-2)*(x-du.double())/2)
        torch.testing.assert_close(edm_update(x,dc,du,2.,0),du.double()+.6*(dc.double()-du.double()))

    def test_vp_ddim_against_paper_equation(self):
        s=DDIMScheduler(clip_sample=False); s.set_timesteps(250)
        x=torch.tensor([[[[.5,-.25]]]]); ec=x*.4; eu=x*.1
        for t in [s.timesteps[0],s.timesteps[20],s.timesteps[-1]]:
            at=s.alphas_cumprod[int(t)]; prev=int(t)-4
            ap=s.alphas_cumprod[prev] if prev>=0 else s.final_alpha_cumprod
            x0=(x-(1-at).sqrt()*(eu+.6*(ec-eu)))/at.sqrt()
            expected=ap.sqrt()*x0+(1-ap).sqrt()*eu
            torch.testing.assert_close(ddim_update(s,x,ec,eu,t),expected)
            torch.testing.assert_close(ddim_update(s,x,ec,eu,t,0),s.step(eu,t,x,eta=0).prev_sample)

    def test_corrupt_or_uncommitted_output_is_not_complete(self):
        with tempfile.TemporaryDirectory() as tmp:
            run=Path(tmp); p=run/image_rel(0); p.parent.mkdir(parents=True); p.write_bytes(b"png")
            self.assertFalse(valid_record(run,0,"cfg"))
            record={"index":0,"class_idx":0,"noise_seed":0,"config_hash":"cfg","image_sha256":sha(p)}
            atomic_json(run/"records/00000000.json",record)
            self.assertTrue(valid_record(run,0,"cfg"))
            self.assertFalse(valid_record(run,0,"other-config"))
            p.write_bytes(b"corruption")
            self.assertFalse(valid_record(run,0,"cfg"))

if __name__=="__main__": unittest.main()

import unittest
import numpy as np
import experiment as e
from convergence import compare,passes

class AdaptiveTests(unittest.TestCase):
    def test_nested_coverage_and_halves(self):
        for n in e.STAGES:
            blocks=list(e.blocks(n));flat=np.concatenate([np.arange(a,b) for a,b in blocks])
            np.testing.assert_array_equal(flat,np.arange(n))
            self.assertEqual(sum(len(flat[flat%2==p]) for p in [0,1]),n)
            shards=[set(i for j,(a,b) in enumerate(blocks) if j%3==s for i in range(a,b)) for s in range(3)]
            self.assertEqual(len(set.union(*shards)),n)
            self.assertFalse(shards[0]&shards[1] or shards[0]&shards[2] or shards[1]&shards[2])

    def test_one_unstable_direction_rejects_high_average(self):
        u=np.eye(6);v=u.copy();angle=np.arccos(.98)
        v[:,4]=[0,0,0,0,np.cos(angle),np.sin(angle)]
        a=dict(vectors=u,mean=np.ones(6),eigenvalues=np.arange(6,0,-1))
        b=dict(a,vectors=v)
        m=compare(a,b)
        self.assertGreater(np.mean(m['same_rank_abs_cosines']),.99)
        self.assertFalse(passes(m,dict(metric='individual_cosine',threshold=.99)))
        self.assertTrue(passes(compare(a,dict(a,vectors=-u)),dict(metric='individual_cosine',threshold=.99)))

    def test_integrated_posterior_includes_noise(self):
        means=np.array([[-2.,0.],[2.,0.]])
        variances=np.array([[.25,1.],[.25,1.]])
        mu=means.mean(0)
        cov=means.T@means/2-np.outer(mu,mu)+np.diag(variances.mean(0))
        np.testing.assert_allclose(cov,[[4.25,0],[0,1.]])
        rng=np.random.default_rng(0);idx=rng.integers(0,2,200000)
        z=means[idx]+rng.normal(size=(len(idx),2))*np.sqrt(variances[idx])
        np.testing.assert_allclose(np.cov(z,rowvar=False,bias=True),cov,atol=.025)

if __name__=='__main__':unittest.main()

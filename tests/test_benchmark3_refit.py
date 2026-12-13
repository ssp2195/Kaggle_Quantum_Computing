import unittest
import numpy as np
from src.benchmark3_refit import encode,decode,rotate_l1,features,fit_block,rank_certificate
class Refit(unittest.TestCase):
    def test_tree_roundtrip(self):
        rng=np.random.default_rng(6)
        edges=np.array([[0,1],[0,2],[1,3],[1,4],[2,5]])
        w=rng.integers(0,4096,(32,len(edges)))
        u=decode(w,edges,12)
        np.testing.assert_allclose(decode(encode(u,edges,12),edges,12),u,atol=1e-12)
    def test_rotation(self):
        a=np.random.default_rng(2).normal(size=(9,7))
        z=rotate_l1(a,3)
        np.testing.assert_allclose(a@a.T,z@z.T,atol=1e-12)
        self.assertLessEqual(np.sum(np.sum(abs(z),axis=0)**2),np.sum(np.sum(abs(a),axis=0)**2))
    def test_psd_fit(self):
        rng=np.random.default_rng(3)
        F=rng.normal(size=(15,6));w=rng.normal(size=(6,3))
        X=F@w;M=X@X.T
        z=fit_block(F,M,3)
        np.testing.assert_allclose((F@z)@(F@z).T,M,atol=1e-10)
    def test_pair_norm(self):
        u=np.random.default_rng(1).normal(size=(5,4))
        f=features(u)
        np.testing.assert_allclose(f.T@f,(u@u.T)**2,atol=1e-12)
    def test_rank(self):
        self.assertEqual(rank_certificate(np.diag([1.,.1,.01]),.02)["minimum_psd_rank"],2)
if __name__=="__main__": unittest.main()

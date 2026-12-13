import unittest
import numpy as np
from src.benchmark3_homotopy import exact_gain,discrete_coordinates,remove_rows
from src.benchmark3_refit import features,decode
class Homotopy(unittest.TestCase):
    def test_exact_gain(self):
        rng=np.random.default_rng(12);P,C=9,4
        X=rng.normal(size=(P,C));E=rng.normal(size=(P,P));E=(E+E.T)/2
        D=rng.normal(size=(P,7));W=rng.normal(size=(7,C));V=X@W.T;K=np.sum(W*W,axis=1)
        g=exact_gain(D,V,K,E@D,E@V)
        for j in range(7):
            Y=X+np.outer(D[:,j],W[j])
            actual=np.linalg.norm(E)**2-np.linalg.norm(E+X@X.T-Y@Y.T)**2
            self.assertAlmostEqual(float(g[j]),actual,places=8)
    def test_discrete(self):
        rng=np.random.default_rng(1);ed=np.array([[0,1],[0,2],[1,3]])
        q=rng.integers(0,1024,(6,3));w=rng.normal(size=(6,3))
        X=features(decode(q,ed,10))@w;H=X@X.T
        z=(q+rng.integers(-2,3,q.shape))%1024
        Y=features(decode(z,ed,10))@w
        _,u,v=discrete_coordinates(H,z,w,ed,10,4,20)
        Z=features(u)@v
        self.assertLessEqual(np.linalg.norm(H-Z@Z.T),np.linalg.norm(H-Y@Y.T)+1e-10)
    def test_remove_exact_duplicate(self):
        u=np.array([[1.,0.],[0.,1.],[1.,0.]])
        w=np.array([[2.,1.],[1.,2.],[3.,4.]])
        v,z=remove_rows(u,w,2)
        np.testing.assert_allclose(features(v)@z,features(u)@w,atol=1e-10)
if __name__=="__main__":unittest.main()

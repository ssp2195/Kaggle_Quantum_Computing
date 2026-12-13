import unittest
import numpy as np
from src.benchmark3_spectral import cp_objective,groups,fit_cp
from src.benchmark3_refit import features
from src.benchmark3_joint_opt import unit
class Spectral(unittest.TestCase):
    def test_gradient(self):
        rng=np.random.default_rng(4)
        b,n,c=3,4,2;p=n*(n+1)//2
        z=rng.normal(size=b*n+b*c);Y=rng.normal(size=(p,c))
        _,g=cp_objective(z,Y,b,n,c)
        d=rng.normal(size=len(z));d/=np.linalg.norm(d)
        h=1e-6
        num=(cp_objective(z+h*d,Y,b,n,c)[0]-cp_objective(z-h*d,Y,b,n,c)[0])/(2*h)
        self.assertAlmostEqual(float(g@d),num,places=5)
    def test_mode_group_gram(self):
        Y=np.random.default_rng(1).normal(size=(10,6))
        for mode in ("cluster","ordered"):
            g=groups(Y,4,3,2,mode)
            np.testing.assert_allclose(sum(x@x.T for x in g),Y@Y.T,atol=1e-12)
    def test_rank_one(self):
        u=unit(np.array([[1.,2.,3.]]))
        Y=features(u)@np.array([[2.,-1.]])
        a,b,e=fit_cp(Y,3,1,12,15)
        np.testing.assert_allclose(features(a)@b,Y,atol=1e-10)
if __name__=="__main__": unittest.main()

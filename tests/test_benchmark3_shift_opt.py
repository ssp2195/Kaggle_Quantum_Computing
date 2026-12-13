import unittest
import numpy as np
from src.benchmark3_shift_opt import gap_objective
class Shift(unittest.TestCase):
    def test_gradient(self):
        rng=np.random.default_rng(6)
        n=5;k=7
        h=rng.normal(size=(n,n));h=(h+h.T)*.5
        X=rng.normal(size=(k,n,n));X=(X+X.transpose(0,2,1))*.5;X=X.reshape(k,-1)
        s=rng.normal(size=k);sw=rng.normal(size=k);l1=abs(rng.normal(size=k))
        d=rng.normal(size=k);d/=np.linalg.norm(d)
        for alpha in (0.,.01):
            f,g=gap_objective(s,h,X,sw,l1,alpha)
            e=1e-6
            fd=(gap_objective(s+e*d,h,X,sw,l1,alpha)[0]-gap_objective(s-e*d,h,X,sw,l1,alpha)[0])/(2*e)
            self.assertAlmostEqual(float(g@d),fd,places=5)
if __name__=="__main__": unittest.main()

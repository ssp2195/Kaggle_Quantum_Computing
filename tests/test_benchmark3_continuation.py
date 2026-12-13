import unittest
import numpy as np
from src.benchmark3_continuation import remove_one
from src.benchmark3_joint_opt import unit
from src.benchmark3_refit import features
class Continuation(unittest.TestCase):
    def test_best_single_deletion(self):
        rng=np.random.default_rng(5)
        u=unit(rng.normal(size=(8,5)));w=rng.normal(size=(8,3));s=rng.normal(size=3)
        F=features(u);Y=F@w
        errors=[]
        for j in range(len(u)):
            f=np.delete(F,j,axis=1)
            errors.append(np.linalg.norm(Y-f@np.linalg.lstsq(f,Y,rcond=None)[0]))
        v,x,y,err=remove_one(u,w,s)
        self.assertAlmostEqual(err,min(errors),places=10)
if __name__=="__main__": unittest.main()

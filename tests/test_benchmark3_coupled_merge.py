import unittest
import numpy as np
from src.benchmark3_coupled_merge import coupled_objective,coupled_refit,merge_pair
from src.benchmark3_refit import features
from src.benchmark3_joint_opt import unit
class Coupled(unittest.TestCase):
    def test_gradient(self):
        rng=np.random.default_rng(11);R,B,N,C=2,3,4,2
        P=N*(N+1)//2;M=rng.normal(size=(P,P));M=(M+M.T)/2
        z=rng.normal(size=R*B*(N+C));d=rng.normal(size=z.shape);d/=np.linalg.norm(d)
        f,g=coupled_objective(z,M,R,B,N,C)
        h=1e-6
        fd=(coupled_objective(z+h*d,M,R,B,N,C)[0]-coupled_objective(z-h*d,M,R,B,N,C)[0])/(2*h)
        self.assertAlmostEqual(float(g@d),float(fd),places=5)
    def test_exact_compatible_merge(self):
        rng=np.random.default_rng(7);B,N,C=3,5,3
        a=unit(rng.normal(size=(B,N)));u=np.stack((a,a))
        w=rng.normal(size=(2,B,C))
        x=[features(v)@z for v,z in zip(u,w)]
        E=np.zeros((len(x[0]),len(x[0])))
        v,z,err=merge_pair(u,w,E,0,1,20)
        self.assertLess(err,1e-8)
if __name__=="__main__":unittest.main()

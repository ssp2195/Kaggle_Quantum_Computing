import unittest
import numpy as np
from src.benchmark3_joint_opt import objective,tree_cluster,unit
from src.benchmark3_refit import encode,decode,features
class Joint(unittest.TestCase):
    def test_gradient(self):
        rng=np.random.default_rng(3)
        b,n,c=3,4,2;p=n*(n+1)//2
        z=rng.normal(size=b*n+b*c);M=rng.normal(size=(p,p));M=(M+M.T)*.5
        _,g=objective(z,M,b,n,c)
        d=rng.normal(size=len(z));d/=np.linalg.norm(d)
        e=1e-6
        finite=(objective(z+e*d,M,b,n,c)[0]-objective(z-e*d,M,b,n,c)[0])/(2*e)
        self.assertAlmostEqual(float(g@d),finite,places=5)
    def test_tree(self):
        rng=np.random.default_rng(1)
        u=unit(rng.normal(size=(60,12)))
        e=tree_cluster(u)
        seen={0}
        for p,c in e:
            self.assertIn(p,seen);self.assertNotIn(c,seen);seen.add(c)
        self.assertEqual(len(seen),12)
        v=decode(encode(u,e,20),e,20)
        self.assertLess(np.linalg.norm(v-u),.0001)
if __name__=="__main__": unittest.main()

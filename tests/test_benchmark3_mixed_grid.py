import unittest
import numpy as np
from src.benchmark3_mixed_grid import forward,reverse,grid_masks,batch_plan,make_part
from src.benchmark3_joint_opt import tree_star
class Mixed(unittest.TestCase):
    def test_gradient(self):
        rng=np.random.default_rng(4);ed=np.array([[0,1],[1,2],[0,3],[3,4]])
        t=rng.normal(size=(3,4));g=rng.normal(size=(3,5));d=rng.normal(size=t.shape)
        u,h=forward(t,ed);grad=reverse(g,h,ed)
        e=1e-6
        fd=np.sum(g*(forward(t+e*d,ed)[0]-forward(t-e*d,ed)[0]))/(2*e)
        self.assertAlmostEqual(float(np.sum(grad*d)),float(fd),places=7)
    def test_grid(self):
        rng=np.random.default_rng(5);w=rng.integers(0,2048,(2,4,7))
        m,z=grid_masks(w,tree_star(8),rng.normal(size=(2,4,5)),11,3,.5,3)
        self.assertGreaterEqual(m.sum(),w.size//2)
        self.assertTrue(np.all(z%256==0))
    def test_capacity(self):
        rows=list(range(200))
        ps=batch_plan(rows,8,8,4,3)
        for _,low,pos,_ in ps:
            if low:self.assertLessEqual((1<<low)*len(pos),128-15-32)
if __name__=="__main__":unittest.main()

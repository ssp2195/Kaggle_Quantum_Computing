import unittest
import numpy as np
from src.benchmark3_rank_rom import factor_block,eval_block,block_plans,plan_cost,workspace,deltas,gauge,compress_c
class RankROM(unittest.TestCase):
    def test_exact(self):
        rng=np.random.default_rng(130)
        for n in range(7):
            for width in (1,5,32,96):
                rows=[int.from_bytes(rng.bytes((width+7)//8),"little")&((1<<width)-1) for _ in range(1<<n)]
                p=factor_block(rows)
                self.assertEqual(rows,[eval_block(p,x) for x in range(len(rows))])
    def test_low_rank(self):
        rows=[7 ^ (51 if x&1 else 0) ^ (51 if x&2 else 0) for x in range(16)]
        c,t=factor_block(rows)
        self.assertEqual(len(t),1)
        self.assertEqual(rows,[eval_block((c,t),x) for x in range(16)])
    def test_deltas(self):
        w=np.arange(35).reshape(5,7)
        d=deltas(w,3)
        self.assertTrue(np.array_equal(np.bitwise_xor.accumulate(d,axis=0).transpose(1,0,2).reshape(5,9)[:,:7],w))
    def test_gauge(self):
        w=np.array([[7,1],[3,2]])
        np.testing.assert_array_equal(gauge(w,3),[[3,1],[3,2]])
    def test_c_gram(self):
        rng=np.random.default_rng(1)
        a=rng.normal(size=(3,5,7))
        z={"W":a[:,:4],"H2_I":a[:,4],"U":np.zeros((3,4,8))}
        out=compress_c(z,5)
        for i in range(3):
            b=np.vstack((out["W"][i],out["H2_I"][i]))
            np.testing.assert_allclose(a[i]@a[i].T,b@b.T,atol=1e-12)
if __name__=="__main__": unittest.main()

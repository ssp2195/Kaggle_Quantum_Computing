import unittest
import numpy as np
from src.benchmark3_shared_codebook import select_template,align_groups,choose_ties
from src.benchmark3_sparse_pairs import eval_trie
from src.benchmark3_joint_opt import unit
from src.benchmark3_refit import features
class Codebook(unittest.TestCase):
    def test_exact_residual(self):
        rng=np.random.default_rng(2)
        n=9;off=76
        vals=list(map(int,rng.integers(0,256,460)))
        for g in (1,2,3):
            for mode in ("mode","majority"):
                keep,p,r=select_template(vals,n,off,6,g,8,mode)
                for a,v in enumerate(vals):
                    q=(a-off)%(1<<n)
                    k=sum(((q>>i)&1)<<j for j,i in enumerate(keep))
                    self.assertEqual(eval_trie(p,k,len(keep))^eval_trie(r,q,n),v)
    def test_alignment_invariance(self):
        rng=np.random.default_rng(8)
        u=unit(rng.normal(size=(5,8,6)));w=rng.normal(size=(5,8,3));s=rng.normal(size=(5,3))
        a,b,c,p,ix=align_groups(u,w,s,3)
        for k,j in enumerate(ix):
            np.testing.assert_allclose(features(a[k])@b[k],features(u[j])@w[j],atol=1e-10)
            np.testing.assert_array_equal(c[k],s[j])
        self.assertEqual(choose_ties(a,b,p,.5).sum(),20)
if __name__=="__main__":unittest.main()

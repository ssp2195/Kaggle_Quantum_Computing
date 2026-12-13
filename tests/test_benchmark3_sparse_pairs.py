import unittest
import numpy as np
from src.benchmark3_sparse_pairs import (
    cover,rank_rectangles,eval_rect,trie_plan,eval_trie,plan_batch,canonical_dictionary,support
)
from src.benchmark3_refit import features,encode,decode
from src.benchmark3_joint_opt import tree_star
class Sparse(unittest.TestCase):
    def test_cover(self):
        rng=np.random.default_rng(1)
        for n in range(1,8):
            for _ in range(15):
                mask=int.from_bytes(rng.bytes(max(1,(1<<n)//8)),"little")&((1<<(1<<n))-1)
                c=cover(mask,n)
                for x in range(1<<n):
                    self.assertEqual(sum((x&a)==b for a,b in c)%2,(mask>>x)&1)
    def test_rectangles(self):
        rng=np.random.default_rng(2)
        for n in range(2,8):
            rows=list(map(int,rng.integers(0,256,(1<<n)-3)))
            for s in range(1,n):
                rect=rank_rectangles(rows,n,s)
                self.assertEqual([eval_rect(rect,a,n,s) for a in range(len(rows))],rows)
            node=trie_plan(rows,n)
            self.assertEqual([eval_trie(node,a,n) for a in range(len(rows))],rows)
    def test_pair_dictionary(self):
        rng=np.random.default_rng(3)
        n=7;Y=rng.normal(size=(n*(n+1)//2,5));ids=support(n,Y,17)
        u,w=canonical_dictionary(Y[ids],ids,n)
        expected=np.zeros_like(Y);expected[ids]=Y[ids]
        np.testing.assert_allclose(features(u)@w,expected,atol=1e-12)
        e=tree_star(n)
        np.testing.assert_allclose(decode(encode(u,e,3),e,3),u,atol=1e-12)
if __name__=="__main__":unittest.main()

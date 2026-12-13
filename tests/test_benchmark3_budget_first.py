import unittest
import numpy as np
from src.benchmark3_budget_first import align_square_root,discrete_block,word_loss_grad,budget
from src.benchmark3_refit import features,decode
class BudgetFirst(unittest.TestCase):
    def test_global_rotation(self):
        rng=np.random.default_rng(2)
        Y=rng.normal(size=(20,6));Q,_=np.linalg.qr(rng.normal(size=(6,6)))
        Z=align_square_root(Y,Y@Q)
        np.testing.assert_allclose(Z,Y@Q,atol=1e-11)
        np.testing.assert_allclose(Z@Z.T,Y@Y.T,atol=1e-10)
    def test_discrete_improves(self):
        rng=np.random.default_rng(3);ed=np.array([[0,1],[0,2],[1,3]])
        p=8;w=rng.normal(size=(5,3));q=rng.integers(0,256,(5,3))
        X=features(decode(q,ed,p))@w;M=X@X.T
        a=(q+rng.integers(-3,4,q.shape))%256
        old=np.linalg.norm(M-(features(decode(a,ed,p))@w)@(features(decode(a,ed,p))@w).T)
        b,v,z=discrete_block(M,a,w,ed,p,4)
        Y=features(v)@z
        self.assertLessEqual(np.linalg.norm(M-Y@Y.T),old+1e-10)
        np.testing.assert_array_equal(b,b.astype(np.int64))
    def test_budget(self):
        rows=budget(24,15,16,9,lambda *args:{"persistent_qubits":80,"temporary_qubits":240,"toffoli":4048})
        self.assertTrue(rows)
        for x in rows:
            self.assertAlmostEqual((x["lookup_budget"]+4048)*x["total_qubits"]*x["lambda_design"],3355599588.3155365/20)
if __name__=="__main__":unittest.main()

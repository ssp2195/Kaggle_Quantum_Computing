import unittest
import numpy as np
from src.benchmark3_joint_diag import pivoted_cholesky,joint_diag,group_dictionary
from src.benchmark3_refit import features
class JointDiag(unittest.TestCase):
    def test_cholesky(self):
        rng=np.random.default_rng(7)
        X=rng.normal(size=(20,5));H=X@X.T
        L,p=pivoted_cholesky(H,8)
        np.testing.assert_allclose(L@L.T,H,atol=1e-10)
    def test_simultaneously_diagonalizable(self):
        rng=np.random.default_rng(12)
        Q,_=np.linalg.qr(rng.normal(size=(7,7)))
        d=rng.normal(size=(5,7));A=np.einsum("pi,ci,qi->cpq",Q,d,Q)
        V,B=joint_diag(A)
        np.testing.assert_allclose(V.T@V,np.eye(7),atol=1e-12)
        np.testing.assert_allclose(B,np.einsum("pi,cpq,qj->cij",V,A,V),atol=1e-12)
        self.assertLess(np.linalg.norm(B[:,~np.eye(7,dtype=bool)]),1e-9)
    def test_general_objective(self):
        rng=np.random.default_rng(9)
        A=rng.normal(size=(4,8,8));A=(A+A.transpose(0,2,1))*.5
        _,V=np.linalg.eigh(A[np.argmax(np.sum(A*A,axis=(1,2)))])
        B0=np.einsum("pi,cpq,qj->cij",V,A,V)
        V,B=joint_diag(A)
        mask=~np.eye(8,dtype=bool)
        self.assertLessEqual(np.linalg.norm(B[:,mask]),np.linalg.norm(B0[:,mask])+1e-9)
    def test_full_pair_span(self):
        rng=np.random.default_rng(17);n=5
        Y=rng.normal(size=(n*(n+1)//2,4))
        u,w,_,err=group_dictionary(Y,n,len(Y),4)
        np.testing.assert_allclose(features(u)@w,Y,atol=1e-10)
if __name__=="__main__":unittest.main()

import unittest
import numpy as np
from src.benchmark3_rank_sectors import sectors,rank_error,spectrum
class Sectors(unittest.TestCase):
    def test_rank_bound_and_isometry(self):
        rng=np.random.default_rng(4);N=6;B=2;R=2;C=3
        U=rng.normal(size=(R,B,N));w=rng.normal(size=(R,B,C))
        X=np.einsum("rbp,rbq,rbc->rcpq",U,U,w)
        H=np.einsum("rcpq,rcst->pqst",X,X)
        P,M=sectors(H)
        self.assertLessEqual(np.linalg.matrix_rank(P,tol=1e-9),R*B*(B+1)//2)
        self.assertLessEqual(np.linalg.matrix_rank(M,tol=1e-9),R*B*(B-1)//2)
        self.assertAlmostEqual(np.linalg.norm(H)**2,np.linalg.norm(P)**2+np.linalg.norm(M)**2,places=6)
        _,tp=spectrum(P);_,tm=spectrum(M)
        self.assertLess(rank_error(R,B,tp,tm),1e-9)
    def test_sector_eigenvalues(self):
        rng=np.random.default_rng(12);X=rng.normal(size=(5,5));X=(X+X.T)/2
        H=np.einsum("pq,rs->pqrs",X,X)
        P,M=sectors(H)
        e=np.linalg.eigvalsh(X)
        np.testing.assert_allclose(np.linalg.eigvalsh(P),np.sort([a*b for i,a in enumerate(e) for b in e[i:]]),atol=1e-11)
        np.testing.assert_allclose(np.linalg.eigvalsh(M),np.sort([a*b for i,a in enumerate(e) for b in e[i+1:]]),atol=1e-11)
if __name__=="__main__":unittest.main()

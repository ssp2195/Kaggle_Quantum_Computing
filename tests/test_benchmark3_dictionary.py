import unittest
import numpy as np
from src.benchmark3_dictionary import omp
class Dictionary(unittest.TestCase):
    def test_exact_span(self):
        rng=np.random.default_rng(12)
        D=rng.normal(size=(30,12))
        Y=D[:,[2,5,10]]@rng.normal(size=(3,5))
        idx=omp(D.T@D,D.T@Y,12)
        self.assertEqual(len(set(idx)),len(idx))
        F=D[:,idx]
        np.testing.assert_allclose(F@np.linalg.lstsq(F,Y,rcond=None)[0],Y,atol=1e-10)
    def test_orthonormal(self):
        D=np.eye(6);Y=np.zeros((6,3));Y[4,0]=3;Y[2,1]=1
        self.assertEqual(list(omp(D.T@D,D.T@Y,2)),[4,2])
if __name__=="__main__": unittest.main()

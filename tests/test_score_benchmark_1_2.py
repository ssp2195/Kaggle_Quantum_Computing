import copy
import math
import unittest
from src.score_benchmark_1_2 import ROOT, load, evaluate

class PortfolioScoreTests(unittest.TestCase):
    def setUp(self):
        self.b1=load(ROOT/"results/benchmark1_best_verified_v11.json")
        self.b2=load(ROOT/"results/benchmark2_verified_tower.json")

    def test_full_receipts(self):
        a=evaluate(self.b1, self.b2)
        self.assertAlmostEqual(a["benchmark1"]["improvement"],9.186863374915045)
        self.assertAlmostEqual(a["benchmark2"]["improvement"],1.295924708624166)
        self.assertAlmostEqual(a["estimated_combined_score"],2.2834018190155305)
        self.assertFalse(a["benchmark2"]["achieves_30x"])
        self.assertIsNone(a["official_kaggle_score"])

    def test_rank45(self):
        a=evaluate(self.b1,load(ROOT/"results/benchmark2_verified_rank45.json"))
        self.assertAlmostEqual(a["benchmark2"]["improvement"],1.1134518689172546)
        self.assertAlmostEqual(a["estimated_combined_score"],2.170765456863353)

    def test_bad_receipts_rejected(self):
        for key,value in [("verified_shots",4096),("status","FAIL"),("score",1),
                          ("m",63),("repetition_factor",1),("effective_error_rate",0.1)]:
            bad=copy.deepcopy(self.b2)
            bad["verifier"][key]=value
            with self.subTest(key=key),self.assertRaises(ValueError):
                evaluate(self.b1,bad)

if __name__=="__main__":
    unittest.main()

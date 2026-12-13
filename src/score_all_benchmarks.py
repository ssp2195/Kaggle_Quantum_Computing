"""Select the lowest valid native receipt for all three benchmarks.

This checks receipt consistency, not the original circuit itself. Native
verification must have been performed separately. B1/B2 scorer unchanged.
"""
import argparse
import math
import json
from pathlib import Path
from src.score_benchmark_1_2 import ROOT,load,select_best
REF3=3355599588.3155365
def validate(rec):
    v=rec["verifier"];r,b,c=rec["shape"]
    assert all(isinstance(k,int) and k>0 for k in (r,b,c))
    assert v["status"]=="PASS" and v["verified_shots"]==64*(76+r*b)
    assert len(v["submission_sha256"])==64 and all(x in "0123456789abcdef" for x in v["submission_sha256"])
    m=v["metrics"];res=v["resources"]
    assert 0<=m["error_1"]<=.02 and 0<=m["error_2"]<=.02
    assert m["Lambda"]>49 and m["E_gap"]>3.914898 and m["E_gap"]<2*m["Lambda"]
    assert res["angles_within_cap"] and res["angles_qubits"]<=128
    assert math.isclose(v["lambda_eff"],math.sqrt(m["E_gap"]*(2*m["Lambda"]-m["E_gap"])),rel_tol=1e-8)
    assert math.isclose(v["score"],v["lambda_eff"]*v["toffoli_count"]*v["num_qubits"],rel_tol=1e-10)
    assert math.isclose(v["improvement"],REF3/v["score"],rel_tol=1e-10)
    assert v["toffoli_count"]>0 and v["num_qubits"]>0
    return {"score":v["score"],"reference_score":REF3,"improvement":REF3/v["score"],
            "candidate":rec["candidate"],"submission_sha256":v["submission_sha256"],
            "verified_shots":v["verified_shots"],"target_20x_score":REF3/20,
            "achieves_20x":v["score"]<=REF3/20,"verification_url":rec["verification_url"]}
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--output",type=Path)
    a=p.parse_args()
    out=select_best(load(ROOT/"results/benchmark1_best_verified_v11.json"))
    candidates=[]
    for f in (ROOT/"results").glob("benchmark3_verified_*.json"):
        try: candidates.append(validate(load(f)))
        except (AssertionError,KeyError,TypeError,ValueError,OverflowError):continue
    if not candidates:raise RuntimeError("No valid Benchmark 3 receipt")
    out["benchmark3"]=min(candidates,key=lambda x:x["score"])
    out["estimated_combined_score"]=math.cbrt(math.prod(out[f"benchmark{k}"]["improvement"] for k in (1,2,3)))
    s=json.dumps(out,indent=2)+"\n";print(s,end="")
    if a.output:a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(s)
if __name__=="__main__":main()

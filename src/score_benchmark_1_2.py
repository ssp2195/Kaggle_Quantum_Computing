"""Compute portfolio scores from full native verifier receipts, never static counts."""
import argparse
import hashlib
import json
import math
from pathlib import Path

REF1 = 2076880.0
REF2 = 24439463583672.93
B1_HASH = "0678ed778b0b84fa8a4201b47500608bbe4f41d077307a35ffca887bc61ddae8"
ROOT = Path(__file__).resolve().parents[1]

def load(path):
    return json.loads(Path(path).read_text())

def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def require(condition, message):
    if not condition:
        raise ValueError(message)

def evaluate(b1, b2, *, b1_binary=None, b2_binary=None):
    v1, v2 = b1.get("verifier", b1), b2.get("verifier", b2)
    require(v1.get("status") == "PASS" and v1.get("verified_shots") == 200540928
            and v1.get("circuit_sha256") == B1_HASH, "Not the full verified B1 v11 receipt")
    require(v2.get("status") == "PASS" and v2.get("verified_shots") == 102400
            and tuple(v2.get(k) for k in ("m","n","degree","r")) == (4095,70,12,2016)
            and v2.get("log2_delta") == -128, "Not a full benchmark II receipt")
    for v, binary in ((v1,b1_binary),(v2,b2_binary)):
        h = v.get("circuit_sha256","")
        require(len(h)==64 and all(c in "0123456789abcdef" for c in h), "Invalid circuit hash")
        if binary is not None:
            require(digest(binary)==h, "Binary/receipt hash mismatch")
    s1, s2 = float(v1["score"]), float(v2["score"])
    require(all(math.isfinite(s) and s>0 for s in (s1,s2)), "Invalid score")
    q, t, e, rep = (v2[k] for k in ("num_qubits","toffoli_count","effective_error_rate","repetition_factor"))
    require(q>=840 and t>0 and 0<=e<1/16, "Invalid DQI resources/error bound")
    require(math.isclose(rep, math.log(2)/-math.log(0.5+2*math.sqrt(e)), rel_tol=1e-10),
            "DQI repetition factor mismatch")
    require(math.isclose(s1, v1["num_qubits"]*v1["toffoli_equivalent"], rel_tol=1e-10),
            "Benchmark I score mismatch")
    require(math.isclose(s2, rep*q*q*t, rel_tol=1e-10), "Benchmark II score mismatch")
    i1, i2 = REF1/s1, REF2/s2
    return {"benchmark1":{"score":s1,"reference_score":REF1,"improvement":i1,
                         "verified_shots":v1["verified_shots"],"circuit_sha256":v1["circuit_sha256"]},
            "benchmark2":{"score":s2,"reference_score":REF2,"improvement":i2,
                          "qubits":q,"mean_toffoli_count":t,"repetition_factor":rep,
                          "effective_error_rate":e,"value_errors":v2["value_errors"],
                          "phase_errors":v2["phase_errors"],"verified_shots":v2["verified_shots"],
                          "circuit_sha256":v2["circuit_sha256"],
                          "target_10x_score":REF2/10,"achieves_10x":i2>=10,"remaining_to_10x_factor":10/i2,"target_score":REF2/30,"achieves_30x":i2>=30,
                          "remaining_cost_reduction_factor":30/i2},
            "benchmark3":{"improvement":1.0,"assumption":"unchanged reference"},
            "estimated_combined_score":math.cbrt(i1*i2),"official_kaggle_score":None}

def select_best(b1, directory=ROOT/"results", *, b1_binary=None, b2_binary=None):
    """Choose the lowest verified full-domain score; reject incomplete receipts."""
    candidates = []
    for path in sorted(Path(directory).glob("benchmark2_verified_*.json")):
        try:
            receipt = load(path)
            score = evaluate(b1, receipt, b1_binary=b1_binary, b2_binary=b2_binary)
        except (ValueError, KeyError, TypeError, OSError, AssertionError):
            continue
        score["benchmark2"]["receipt"] = str(path)
        score["benchmark2"]["candidate"] = receipt.get("candidate", path.stem)
        candidates.append(score)
    require(bool(candidates), "No eligible full-domain Benchmark 2 receipt")
    return min(candidates, key=lambda item: item["benchmark2"]["score"])

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--b1-receipt",type=Path,default=ROOT/"results/benchmark1_best_verified_v11.json")
    p.add_argument("--b2-receipt",type=Path,default=None)
    p.add_argument("--b1-binary",type=Path)
    p.add_argument("--b2-binary",type=Path)
    p.add_argument("--output",type=Path)
    a=p.parse_args()
    r = (evaluate(load(a.b1_receipt), load(a.b2_receipt), b1_binary=a.b1_binary, b2_binary=a.b2_binary) if a.b2_receipt else select_best(load(a.b1_receipt), b1_binary=a.b1_binary, b2_binary=a.b2_binary))
    out=json.dumps(r,indent=2)+"\n"
    print(out,end="")
    if a.output:
        a.output.parent.mkdir(parents=True,exist_ok=True)
        a.output.write_text(out)

if __name__=="__main__":
    main()

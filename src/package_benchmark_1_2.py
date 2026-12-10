"""Create a Kaggle portfolio without changing the supplied Benchmark III baseline.

The baseline argument must be the extracted sample_submission directory.
The DQI receipt must come from the full native verification (not a toy run).
No official data or binaries are checked into git.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import zipfile

B1_SHA = "0678ed778b0b84fa8a4201b47500608bbe4f41d077307a35ffca887bc61ddae8"
B2_REF = 24439463583672.93

def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def pack(baseline, b1, b2, receipt, output, allow_below_target=False):
    if sha(b1) != B1_SHA:
        raise ValueError("Benchmark I is not the verified v11 binary")
    r = json.loads(receipt.read_text())
    r = r.get("verifier", r)
    if (r.get("status") != "PASS" or r.get("verified_shots") != 102400
        or (r.get("m"), r.get("n"), r.get("degree"), r.get("r")) != (4095,70,12,2016)
        or r.get("log2_delta") != -128 or r.get("circuit_sha256") != sha(b2)
        or not 0 <= r.get("effective_error_rate", 1) < 1/16):
        raise ValueError("DQI needs matching full native verification receipt")
    cost = float(r["score"])
    if not math.isfinite(cost) or cost <= 0:
        raise ValueError("Invalid verified cost")
    improvement = B2_REF / cost
    if improvement < 30 and not allow_below_target:
        raise ValueError(f"Benchmark II below requested 30x milestone: {improvement:.6f}x")
    chem = baseline / "dfthcsos"
    if not chem.is_dir() or not (chem / "submission.npz").is_file():
        raise ValueError("Missing reference dfthcsos/submission.npz in sample_submission")
    files = sorted(p for p in chem.rglob("*") if p.is_file())
    if not any(p.suffix in (".kmb", ".kmx") for p in files):
        raise ValueError("Missing reference chemistry circuit files")
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=4, allowZip64=True) as z:
        z.write(b1, "invsqrt.kmb")
        z.write(b2, "dqi.kmb")
        for p in files:
            z.write(p, p.relative_to(baseline).as_posix())
    print(json.dumps({"zip": str(output), "benchmark1_improvement": 9.186863374915045,
                      "benchmark2_improvement": improvement,
                      "benchmark3": "unchanged supplied reference",
                      "estimated_combined_score": (9.186863374915045*improvement)**(1/3),
                      "official_kaggle_score": None}, indent=2))

def main():
    p = argparse.ArgumentParser()
    for name in ("baseline", "b1", "b2", "receipt", "output"):
        p.add_argument("--"+name, required=True, type=Path)
    p.add_argument("--allow-below-target", action="store_true",
                   help="Explicitly package a verified experimental candidate below 30x")
    a = p.parse_args()
    pack(a.baseline, a.b1, a.b2, a.receipt, a.output, a.allow_below_target)

if __name__ == "__main__":
    main()

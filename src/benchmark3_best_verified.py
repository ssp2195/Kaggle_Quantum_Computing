"""Rebuild the best independently native-verified B3 incumbent.
Original competition sample submission required; pinned dependencies as in CI.
Fails closed on any byte-level change. Never modifies B1/B2.
"""
import argparse
from pathlib import Path
import sys
import numpy as np
from src.benchmark3_rank_rom import compress_c
from src.benchmark3_refit import KEYS,rotate_params
HASH="62e93f1c2227908c4e4e5c9749a820cc9a53252735dcaa8283c216725a06a76d"
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--verifiers",type=Path,required=True)
    p.add_argument("--input",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    sys.path.insert(0,str(a.verifiers))
    from dfthcsos.example_submission.angle_k_reference_circuit import build_angle_k_family
    from dfthcsos.scoreinfra.circuits import submission_sha256
    with np.load(a.input,allow_pickle=False) as z:
        params={k:np.array(z[k],dtype=np.float64) for k in KEYS}
        edges=np.array(z["tree_edges"])
        words=np.array(z["angle_words"],dtype=np.int64)
    pp=rotate_params(compress_c(params,40),2)
    cs=build_angle_k_family(words,12,8)
    a.output.mkdir(parents=True,exist_ok=False)
    f=a.output/"submission.npz"
    np.savez(f,**pp,tree_edges=edges)
    actual=submission_sha256(cs,f,edges)
    if actual!=HASH:
        raise RuntimeError(f"Rebuild hash differs from verified incumbent: {actual}")
    for k,cc in enumerate(cs):
        cc.to_file(a.output/f"angle_k_{k}.kmb",format="kmb")
    print("Verified incumbent hash:",actual)
if __name__=="__main__": main()

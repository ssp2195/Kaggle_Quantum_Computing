"""Reproduce native-verified B3 v2 (SVD40 + physical SOS offset optimization)."""
import argparse
from pathlib import Path
import sys
import numpy as np
from src.benchmark3_rank_rom import compress_c
from src.benchmark3_refit import KEYS,rotate_params,encode,decode
from src.benchmark3_shift_opt import optimize_offsets
HASH="ba9180c1744b1a4bc584b0b4915ac70a80dd4cf7310088ec3bdc1e8d632cee4d"
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--verifiers",type=Path,required=True)
    p.add_argument("--input",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    sys.path.insert(0,str(a.verifiers))
    from dfthcsos.verify import load_inputs,native_inputs
    from dfthcsos.example_submission.angle_k_reference_circuit import build_angle_k_family
    from dfthcsos.scoreinfra.circuits import submission_sha256
    with np.load(a.input,allow_pickle=False) as z:
        params={k:np.array(z[k],dtype=np.float64) for k in KEYS}
        edges=np.array(z["tree_edges"])
        words=np.array(z["angle_words"],dtype=np.int64)
    inp=load_inputs(params);n=inp.num_orbitals;r,b,c=inp.w.shape
    u=decode(words[n:],edges,12).reshape(r,b,n)
    pp=rotate_params(compress_c(params,40),2)
    w,s,_,_=native_inputs(pp)
    tw=encode(u.reshape(-1,n),edges,12)
    u=decode(tw,edges,12).reshape(r,b,n)
    q,V,diag=optimize_offsets(inp,u,w,s,0.)
    pp=rotate_params({**pp,"U":u,"W":w,"H2_I":q+w.sum(axis=1)},2)
    table=np.vstack((encode(V,edges,12),tw))
    cs=build_angle_k_family(table,12,8)
    a.output.mkdir(parents=True,exist_ok=False)
    f=a.output/"submission.npz"
    np.savez(f,**pp,tree_edges=edges)
    actual=submission_sha256(cs,f,edges)
    if actual!=HASH: raise RuntimeError(f"Hash mismatch: {actual}")
    for k,cc in enumerate(cs): cc.to_file(a.output/f"angle_k_{k}.kmb",format="kmb")
    print("Verified B3 v2 hash:",actual)
if __name__=="__main__": main()

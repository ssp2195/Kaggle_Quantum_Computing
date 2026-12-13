"""Necessary rank tests in the symmetric and antisymmetric realignment sectors.

Each group has common orbital span of dimension <= B. Realigning its ERI
contribution produces sum_c X_c tensor X_c, supported on the symmetric and
exterior squares of that span. The full residual norm is invariant under
realignment and orthogonal decomposition into those sectors.
"""
import argparse
from pathlib import Path
import sys
import numpy as np
from scipy.linalg import eigh
from src.benchmark3_refit import emit,KEYS,REF3
from src.benchmark3_budget_first import budget

def sectors(H):
    n=H.shape[0]
    i,j=np.tril_indices(n)
    I=i[:,None];J=j[:,None];K=i[None,:];L=j[None,:]
    scale=np.where(i==j,1.,np.sqrt(2.))
    plus=(H[I,K,J,L]+H[I,L,J,K])*(scale[:,None]*scale[None,:]/2)
    a,b=np.tril_indices(n,k=-1)
    I=a[:,None];J=b[:,None];K=a[None,:];L=b[None,:]
    minus=H[I,K,J,L]-H[I,L,J,K]
    return (plus+plus.T)*.5,(minus+minus.T)*.5

def spectrum(A):
    ev=eigh(A,eigvals_only=True,check_finite=False,overwrite_a=True)
    sv=np.sort(np.abs(ev))[::-1]
    return sv,np.r_[np.cumsum(sv[::-1]**2)[::-1],0.]

def rank_error(R,B,plus,minus):
    p=min(R*B*(B+1)//2,len(plus)-1)
    m=min(R*B*(B-1)//2,len(minus)-1)
    return float(np.sqrt(plus[p]+minus[m]))

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--verifiers",type=Path,required=True)
    p.add_argument("--input",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args();sys.path.insert(0,str(a.verifiers))
    from dfthcsos.verify import load_inputs,heuristic_costs
    with np.load(a.input,allow_pickle=False) as z:params={k:np.array(z[k]) for k in KEYS}
    inp=load_inputs(params);n=inp.num_orbitals
    H=np.asarray(inp.ref["tei"],dtype=np.float64).copy()
    I=np.eye(n)
    H+=.5*(np.einsum("pq,rs->pqrs",inp.S,I)+np.einsum("pq,rs->pqrs",I,inp.S))
    P,M=sectors(H);del H
    sp,tp=spectrum(P);sm,tm=spectrum(M);del P,M
    tol=.02
    pmin=int(np.flatnonzero(tp<=tol**2)[0])
    mmin=int(np.flatnonzero(tm<=tol**2)[0])
    nuc=float(sp.sum()+sm.sum())
    raw=max(49.,(nuc-n*tol)/4)
    cond_lambda=float(np.sqrt(3.914898*(2*raw-3.914898)))
    rows=[]
    for R,B,C in [(65,60,32),(24,15,16),(32,15,12),(48,15,8),(32,16,12),
                  (37,8,8),(42,7,7),(24,24,16),(8,76,64),(32,24,12)]:
        error=rank_error(R,B,tp,tm)
        rows.append({"shape":[R,B,C],"pair_rank_cap":min(R*B,R*C),
                     "symmetric_rank_cap":R*B*(B+1)//2,"antisymmetric_rank_cap":R*B*(B-1)//2,
                     "realignment_error_lower_bound":error,"passes_necessary_rank_tests":bool(min(R*B,R*C)>=290 and error<=tol)})
    designs=[]
    # Restrict the sweep to practical ranges; this is not an exhaustive
    # impossibility certificate over every allowed submission.
    for R in range(8,97):
        for B in (4,5,6,7,8,9,11,12,15,16,23,24,31,32,47,48,59,60):
            if R*B<290:continue
            err=rank_error(R,B,tp,tm)
            if err>tol:continue
            for C in range(max(1,(290+R-1)//R),min(64,512//R)+1):
                for p in (8,9,10,11):
                    opts=budget(R,B,C,p,heuristic_costs)
                    if not opts:continue
                    best=min(opts,key=lambda x:x["dense_score"])
                    if best["lookup_budget"]<=0:continue
                    designs.append({**best,"realignment_error_lower_bound":err})
    designs.sort(key=lambda x:x["dense_score"])
    emit(a.output/"rank-sectors.json",{
        "tolerance":tol,"symmetric_rank_needed_alone":pmin,"antisymmetric_rank_needed_alone":mmin,
        "realignment_nuclear_norm":nuc,"raw_lambda_lower_bound":raw,
        "conditional_lambda_eff_lower_bound_if_gap_le_lambda":cond_lambda,
        "shapes":rows,"best_designs":designs[:30],
        "scope":"Numerical necessary tests; joint sector tail bound, not sufficient or a global infeasibility theorem. Cost grid assumes lambda_eff 49.7."})
if __name__=="__main__":main()

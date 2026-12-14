"""Budget-driven orbital-subspace refactorization of the official B3 tensor.

One design only: R=65, B=16, C=6. Initialize the global spectral square
root by alignment to the official incumbent-group factors. Reassign modes
by full orbital covariance rather than diagonal magnitudes, and fit
rank-one projectors inside each group's common orbital support.
All acceptance and final resources use the unchanged official verifier.
"""
import argparse
from pathlib import Path
import sys
import numpy as np
from scipy.linalg import eigh
from scipy.optimize import linear_sum_assignment, minimize
from src.benchmark3_refit import KEYS, REF3, features, pack_pairs, pair_target, encode, decode, fit_block, emit
from src.benchmark3_joint_opt import unit, tree_cluster, fit_joint
from src.benchmark3_spectral import unpack, fit_cp, cp_objective, physical_shifts
from src.benchmark3_budget_first import align_square_root
from src.benchmark3_homotopy import continuous_sweeps, lattice_sweep
from src.benchmark3_dictionary import physical_candidates
from src.benchmark3_rank_rom import sweep, family

R,B,C=65,16,6
INCUMBENT=2653209223.166651

def support(A,b):
    # Minimize the one-sided squared projection error across all symmetric
    # matrices in the group. It is a lower bound on two-sided support loss.
    cov=np.einsum("cij,cjk->ik",A,A,optimize=True)
    _,v=eigh(cov,subset_by_index=(len(cov)-b,len(cov)-1),check_finite=False)
    return v

def projected(A,V):
    return np.einsum("ia,cij,jb->cab",V,A,V,optimize=True)

def projection_error(A,V):
    return max(0.,float(np.sum(A*A)-np.sum(projected(A,V)**2)))

def assignment(Z,n,rounds=3):
    """Balanced support-aware grouping, retaining only true-loss improvements."""
    A=unpack(Z,n)
    idx=np.arange(R*C).reshape(R,C)
    error=lambda ids:sum(projection_error(A[x],support(A[x],B)) for x in ids)
    old=error(idx);history=[float(old)]
    cov=np.matmul(A,A)
    cv=cov.reshape(R*C,-1)
    for _ in range(rounds):
        V=[support(A[x],B) for x in idx]
        projectors=np.asarray([v@v.T for v in V]).reshape(R,-1)
        cost=-(cv@projectors.T)
        # Each group receives exactly C modes.
        ri,ci=linear_sum_assignment(np.repeat(cost,C,axis=1))
        trial=np.empty(R*C,dtype=int);trial[ci]=ri;trial=trial.reshape(R,C)
        new=error(trial)
        if new>=old-1e-12:break
        idx,old=trial,new;history.append(float(new))
    return Z[:,idx.ravel()],history

def initial_alignment(Y,orig,w):
    # The source has exactly R groups; truncate each source square-root block
    # to C singular modes and use it to orient the target spectral root.
    blocks=[]
    for u,z in zip(orig,w):
        a,s,_=np.linalg.svd(features(u)@z,full_matrices=False)
        blocks.append(a[:,:C]*s[:C])
    X=np.concatenate(blocks,axis=1)
    assert X.shape==Y.shape
    return align_square_root(Y,X)

def fit_mode_group(Z,n,seed,prev=None):
    A=unpack(Z,n)
    V=support(A,B)
    small=pack_pairs(projected(A,V)).T
    a,w,_=fit_cp(small,B,B,seed=seed,iters=50)
    a=a@V.T
    if prev is not None:
        wp=np.linalg.lstsq(features(prev),Z,rcond=1e-9)[0]
        if np.linalg.norm(features(prev)@wp-Z)<np.linalg.norm(features(a)@w-Z):
            a,w=prev.copy(),wp
    z=np.r_[a.ravel(),w.ravel()]
    sol=minimize(cp_objective,z,args=(Z,B,n,C),jac=True,method="L-BFGS-B",
                 options={"maxiter":40,"maxls":20,"ftol":1e-12,"gtol":1e-9,"maxcor":10})
    a=unit(sol.x[:B*n].reshape(B,n))
    w=np.linalg.lstsq(features(a),Z,rcond=1e-9)[0]
    return a,w

def factorize(H,Y,orig,w,out):
    n=orig.shape[-1];Z=initial_alignment(Y,orig,w)
    best=None;hist=[];u=None
    for k in range(3):
        Z,losses=assignment(Z,n)
        prev=u
        result=[fit_mode_group(Z[:,i*C:(i+1)*C],n,431+100*k+i,
                              None if prev is None else prev[i]) for i in range(R)]
        u=np.array([x[0] for x in result]);w=np.array([x[1] for x in result])
        X=np.concatenate([features(a)@q for a,q in zip(u,w)],axis=1)
        residual=float(np.linalg.norm(H-X@X.T))
        row=dict(stage="support_aware_global_rotation",sweep=k+1,
                 projection_loss_squared=losses,mode_error=float(np.linalg.norm(Z-X)),
                 gram_residual=residual)
        hist.append(row);emit(out/"factorization.json",hist);print(row,flush=True)
        if best is None or residual<best[0]:best=residual,u.copy(),w.copy()
        if residual<.019:break
        Z=align_square_root(Y,X)
    return best

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--verifiers",type=Path,required=True)
    p.add_argument("--input",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args();sys.path.insert(0,str(a.verifiers))
    from dfthcsos.verify import load_inputs,heuristic_costs,verify
    from dfthcsos.example_submission.angle_k_reference_circuit import build_angle_k_family
    a.output.mkdir(parents=True,exist_ok=True)
    with np.load(a.input,allow_pickle=False) as f:
        params={k:np.array(f[k],dtype=np.float64) for k in KEYS}
        ed=np.array(f["tree_edges"]);words=np.array(f["angle_words"],dtype=np.int64)
    inp=load_inputs(params);n=inp.num_orbitals
    assert inp.w.shape[0]==R and n==76
    orig=decode(words[n:],ed,12).reshape(*inp.w.shape[:2],n)
    H=pair_target(inp)
    e,v=eigh(H,subset_by_index=(len(H)-R*C,len(H)-1),check_finite=False)
    Y=v[:,::-1]*np.sqrt(np.maximum(e[::-1],0))
    spectral_residual=float(np.linalg.norm(H-Y@Y.T))
    emit(a.output/"spectral.json",dict(shape=[R,B,C],spectral_rank=R*C,
         realignment_rank_cap=R*B*B,spectral_residual=spectral_residual))
    if spectral_residual>.02:
        print("PSD rank cap excludes this design under the official tolerance",flush=True);return
    err,u,w=factorize(H,Y,orig,inp.w,a.output)
    rows=[dict(stage="continuous_initializer",residual=err)]
    emit(a.output/"screen.json",rows)
    # Fixed budget, not a mathematical infeasibility claim. Give all
    # initializations one true-Gram refinement before deciding whether to
    # spend more time on expensive lower-precision fits.
    u,w,err=continuous_sweeps(H,u,w,2,40)
    rows.append(dict(stage="continuous_refinement",residual=err));emit(a.output/"screen.json",rows)
    if err>.06:
        print("Bounded screen: continuous error remains above 60 mHa; no discrete sweep",flush=True);return
    u,w,err=continuous_sweeps(H,u,w,3,64)
    rows.append(dict(stage="extended_continuous_refinement",residual=err));emit(a.output/"screen.json",rows)
    if err>.025:
        print("Bounded screen: continuous error remains above 25 mHa; no lower-bit sweep",flush=True);return
    ed=tree_cluster(u,np.linalg.norm(w,axis=2))
    X=[features(v)@z for v,z in zip(u,w)]
    s=physical_shifts(X,inp,orig)
    candidates=[]
    for precision in (12,10,9,8,7):
        uu=decode(encode(u.reshape(-1,n),ed,precision),ed,precision).reshape(R,B,n)
        # Refit weights and offsets before joint discrete optimization.
        ww,ss=w.copy(),s.copy()
        uu,ww,ss,err=fit_joint(H,uu,ww,ss,ed,precision,4,32)
        uu,ww,ss,err=lattice_sweep(H,uu,ww,ss,ed,precision,6)
        rows.append(dict(stage="quantized_refinement",brot=precision,residual=err))
        emit(a.output/"screen.json",rows)
        if err>.02:
            # Lower precision grids are nested. A local failure is not an
            # impossibility proof, but stop this bounded continuation.
            if precision<=10 or err>.025:break
            continue
        for row,cand in physical_candidates(inp,params,uu,ww,ss,ed,precision,[0.,.001,.01]):
            rows.append(row);emit(a.output/"screen.json",rows)
            if cand is not None:candidates.append(cand)
        u,w,s=uu,ww,ss
    if not candidates:return
    finalists=[]
    for pp,table,ed,p,h,row in sorted(candidates,key=lambda x:x[-1]["estimated_score"])[:3]:
        row=dict(row);plan=sweep(table,p,h)[0]
        if plan["tq"]<row["tq"]:
            row.update(plan);row["kind"]="rank"
            row["estimated_score"]=float(row["metrics"]["lambda_eff"])*plan["tq"]
        finalists.append((row["estimated_score"],pp,table,ed,p,row))
    score,pp,table,ed,p,row=min(finalists,key=lambda x:x[0])
    emit(a.output/"selected.json",row)
    if score>=INCUMBENT:return
    dest=a.output/"candidate";dest.mkdir(exist_ok=False)
    np.savez(dest/"submission.npz",**pp,tree_edges=ed)
    cs=family(table,p,row["j"],row["split"]) if row["kind"]=="rank" else build_angle_k_family(table,p,row["j"])
    for k,c in enumerate(cs):c.to_file(dest/f"angle_k_{k}.kmb",format="kmb")
    receipt=verify(dest,salt="quantum-circuit-local-v1",shots_per_address=64)
    receipt["improvement"]=REF3/float(receipt["score"])
    receipt["profile"]="support65x16x6"
    emit(a.output/"native.json",receipt)
    assert receipt["status"]=="PASS"
    print("Native receipt",receipt,flush=True)

if __name__=="__main__":main()

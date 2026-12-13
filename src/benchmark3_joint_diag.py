"""Pivoted-Cholesky / joint-diagonalization DFTHC restart.

Instead of compressing the dense reference angles or fitting arbitrary spectral
eigenmodes, find localized square-root columns using a greedy PSD pivot, then
construct each group from an approximately common eigenbasis and sparse
rotated two-orbital projectors. Final optimization targets the true Gram
residual, and the unmodified verifier decides accuracy and score.
"""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
from scipy.linalg import eigh
from src.benchmark3_refit import KEYS,REF3,pair_target,features,encode,decode,emit,unary_plan
from src.benchmark3_joint_opt import tree_cluster,fit_joint
from src.benchmark3_spectral import groups,unpack,refine_gram,physical_shifts
from src.benchmark3_sparse_pairs import support,canonical_dictionary,packed_rows,plan_batch,compile_batch,sparse_sweep
from src.benchmark3_shift_opt import optimize_offsets
from src.benchmark3_dictionary import physical_candidates
from src.benchmark3_rank_rom import sweep,family,deltas

INCUMBENT=2948182296.7436476

def pivoted_cholesky(H,rank,tol=1e-12):
    """Diagonal-pivoted Cholesky with exact residual update on a near-PSD H."""
    n=len(H);L=np.zeros((n,rank));diag=np.diag(H).copy();pivots=[]
    for k in range(rank):
        p=int(np.argmax(diag))
        if diag[p]<=tol:break
        v=(H[:,p]-L[:,:k]@L[p,:k])/np.sqrt(diag[p])
        L[:,k]=v
        diag-=v*v;diag[p]=-np.inf
        pivots.append(p)
    return L[:,:len(pivots)],np.array(pivots,dtype=int)

def joint_diag(A,sweeps=12):
    """Orthogonal Jacobi sweeps reduce total off-diagonal squared norm.

    A has shape (C,N,N); the common orthogonal matrix V has columns
    representing the rotated orbitals. The objective is exactly minimized
    on each two-coordinate plane, for fixed other coordinates.
    """
    A=A.copy()
    c,n,_=A.shape
    # Leading-matrix eigensystem is a physically natural starting basis.
    _,V=np.linalg.eigh(A[np.argmax(np.sum(A*A,axis=(1,2)))])
    A=np.einsum("pi,cpq,qj->cij",V,A,V,optimize=True)
    for k in range(sweeps):
        maxangle=0.
        for i in range(n):
            for j in range(i+1,n):
                x=A[:,i,j];y=.5*(A[:,j,j]-A[:,i,i])
                # A' = G^T A G, G=[[cos,-sin],[sin,cos]].
                # A'ij=x*cos(2t)+y*sin(2t).
                aa=float(x@x);bb=float(y@y);ab=float(x@y)
                if aa+bb<1e-24:continue
                # Minimizing aa cos^2 + 2ab cos sin + bb sin^2.
                # atan2 argument chooses the minimum (not maximum).
                phi=.5*np.arctan2(-2*ab,bb-aa)
                t=.5*phi
                if abs(t)<1e-8:continue
                co,si=np.cos(t),np.sin(t)
                u=A[:,i,:].copy();v=A[:,j,:].copy()
                A[:,i,:]=co*u+si*v;A[:,j,:]=-si*u+co*v
                u=A[:,:,i].copy();v=A[:,:,j].copy()
                A[:,:,i]=co*u+si*v;A[:,:,j]=-si*u+co*v
                u=V[:,i].copy();v=V[:,j].copy()
                V[:,i]=co*u+si*v;V[:,j]=-si*u+co*v
                maxangle=max(maxangle,abs(t))
        if maxangle<1e-6:break
    return V,A

def group_dictionary(Y,n,B,sweeps):
    mats=unpack(Y,n)
    V,A=joint_diag(mats,sweeps)
    i,j=np.tril_indices(n)
    X=A[:,i,j].T*np.where(i==j,1.,np.sqrt(2.))[:,None]
    ids=support(n,X,B)
    u,w=canonical_dictionary(X[ids],ids,n)
    return u@V.T,w,float(np.linalg.norm(X)-0),float(np.linalg.norm(X[np.setdiff1d(np.arange(len(X)),ids)]))

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--verifiers",type=Path,required=True)
    p.add_argument("--input",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--profile",choices=["low","medium","wide"],required=True)
    a=p.parse_args()
    sys.path.insert(0,str(a.verifiers))
    from dfthcsos.verify import load_inputs,evaluate_words,passes_accuracy,heuristic_costs,verify
    from dfthcsos.example_submission.angle_k_reference_circuit import build_angle_k_family
    with np.load(a.input,allow_pickle=False) as f:
        params={k:np.array(f[k],dtype=np.float64) for k in KEYS}
        edges=np.array(f["tree_edges"]);words=np.array(f["angle_words"],dtype=np.int64)
    inp=load_inputs(params);n=inp.num_orbitals
    H=pair_target(inp)
    orig=decode(words[n:],edges,12).reshape(*inp.w.shape[:2],n)
    if a.profile=="low":cfg=[(8,76,64),(8,128,64),(8,192,64)]
    elif a.profile=="medium":cfg=[(16,76,32),(16,128,32),(16,192,32)]
    else:cfg=[(24,76,24),(24,128,24)]
    a.output.mkdir(parents=True,exist_ok=True)
    rank=max(R*C for R,B,C in cfg)
    Y,piv=pivoted_cholesky(H,rank)
    if Y.shape[1]<rank: Y=np.pad(Y,((0,0),(0,rank-Y.shape[1])))
    emit(a.output/"cholesky.json",{"rank":rank,"residual":float(np.linalg.norm(H-Y@Y.T)),"pivots":piv.tolist()})
    results=[];candidates=[]
    for R,B,C in cfg:
        # Use localized modes rather than delocalized eigenmodes.
        g=groups(Y[:,:R*C],n,R,C,"cluster")
        U=[];W=[];errs=[]
        for k,Z in enumerate(g):
            u,w,_,err=group_dictionary(Z,n,B,12)
            U.append(u);W.append(w);errs.append(err)
            print(json.dumps({"shape":[R,B,C],"group":k,"discarded_factor_norm":err}),flush=True)
        u=np.array(U);w=np.array(W)
        X=[features(v)@z for v,z in zip(u,w)]
        E=H.copy()
        for x in X:E-=x@x.T
        initial=float(np.linalg.norm(E))
        row={"shape":[R,B,C],"phase":"joint_diagonalization","residual":initial}
        results.append(row);emit(a.output/"screen.json",results)
        # Refine fixed dictionaries even if the initialization is inaccurate.
        for precision in (12,11):
            ed=tree_cluster(u,np.linalg.norm(w,axis=2))
            uu=decode(encode(u.reshape(-1,n),ed,precision),ed,precision).reshape(R,B,n)
            ww,X,residual=refine_gram(H,uu,w.copy(),4)
            s=physical_shifts(X,inp,orig)
            row={"shape":[R,B,C],"phase":"fixed_dictionary","brot":precision,"residual":residual}
            results.append(row);emit(a.output/"screen.json",results)
            if residual>.02:
                uu,ww,s,residual=fit_joint(H,uu,ww,s,ed,precision,3,16)
                row={"shape":[R,B,C],"phase":"joint_refit","brot":precision,"residual":residual}
                results.append(row);emit(a.output/"screen.json",results)
            if residual>.02:continue
            for row,cand in physical_candidates(inp,params,uu,ww,s,ed,precision,[0.,.001]):
                results.append(row);emit(a.output/"screen.json",results)
                if cand is not None:candidates.append(cand)
    if not candidates:
        print("No accuracy-eligible jointly diagonalized candidate",flush=True);return
    pp,table,ed,precision,h,row=min(candidates,key=lambda x:x[-1]["estimated_score"])
    rankplan=sweep(table,precision,h)[0]
    if rankplan["tq"]<row["tq"]:
        row.update(rankplan);row["kind"]="rank";row["estimated_score"]=float(row["metrics"]["lambda_eff"])*row["tq"]
    emit(a.output/"selected.json",row)
    dest=a.output/"candidate";dest.mkdir(exist_ok=False)
    np.savez(dest/"submission.npz",**pp,tree_edges=ed)
    cs=(family(table,precision,row["j"],row["split"]) if row["kind"]=="rank"
        else build_angle_k_family(table,precision,row["j"]))
    for k,cc in enumerate(cs):cc.to_file(dest/f"angle_k_{k}.kmb",format="kmb")
    receipt=verify(dest,salt="quantum-circuit-local-v1",shots_per_address=64)
    receipt["improvement"]=REF3/float(receipt["score"]);receipt["profile"]=a.profile
    emit(a.output/"native.json",receipt)
    assert receipt["status"]=="PASS"
if __name__=="__main__":main()

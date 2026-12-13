"""Continuation-based orbital compression and invariant normalization bound."""
import argparse
from pathlib import Path
import sys
import numpy as np
from scipy.linalg import eigh
from src.benchmark3_refit import KEYS,REF3,features,pair_target,encode,decode,refit,emit
from src.benchmark3_joint_opt import unit,tree_cluster,fit_joint
from src.benchmark3_dictionary import physical_candidates,INCUMBENT
from src.benchmark3_rank_rom import family,sweep

def remove_one(u,w,s):
    """Least-squares deletion cost: ||w_j||^2/(F^T F)^-1_jj."""
    F=features(u);Y=F@w
    gram=(u@u.T)**2
    inv=np.linalg.pinv(gram,rcond=1e-10)
    cost=np.sum(w*w,axis=1)/np.maximum(np.diag(inv),1e-15)
    i=int(np.argmin(cost))
    ids=np.delete(np.arange(len(u)),i)
    f=F[:,ids]
    ww=np.linalg.lstsq(f,Y,rcond=1e-9)[0]
    X=f@ww
    ss=np.linalg.lstsq(X,Y@s,rcond=1e-8)[0]
    norm=np.linalg.norm(ss)
    if norm>1.02*np.linalg.norm(s) and norm>0: ss*=1.02*np.linalg.norm(s)/norm
    return u[ids],ww,ss,float(np.linalg.norm(X-Y))

def realignment_bound(inp,tol=.02):
    # R(H)_{pr,qs} = H_{pq,rs}; each factor contributes X tensor X.
    # Nuclear norm is bounded by sum ||X||_*^2 <= 4 Lambda_H2.
    # Frobenius error tol gives nuclear-norm error <= N*tol.
    n=inp.num_orbitals
    H=np.asarray(inp.ref["tei"],dtype=np.float64).copy()
    I=np.eye(n)
    H+=.5*(np.einsum("pq,rs->pqrs",inp.S,I)+np.einsum("pq,rs->pqrs",I,inp.S))
    R=H.transpose(0,2,1,3).reshape(n*n,n*n).copy()
    del H
    R=(R+R.T)*.5
    ev=eigh(R,eigvals_only=True,check_finite=False,overwrite_a=True)
    nuc=float(np.sum(abs(ev)))
    raw=max(49.,(nuc-n*tol)/4)
    floor=3.914898
    return {"realignment_nuclear_norm":nuc,"raw_lambda_lower_bound":raw,
            "conditional_lambda_eff_lower_bound_gap_le_lambda":float(np.sqrt(floor*(2*raw-floor))),
            "condition":"E_gap <= Lambda; not imposed by verifier; no global score claim"}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--verifiers",type=Path,required=True)
    p.add_argument("--input",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--profile",choices=["c24","c32","b59","bound"],required=True)
    a=p.parse_args()
    sys.path.insert(0,str(a.verifiers))
    from dfthcsos.verify import load_inputs,verify
    from dfthcsos.example_submission.angle_k_reference_circuit import build_angle_k_family
    with np.load(a.input,allow_pickle=False) as z:
        params={k:np.array(z[k],dtype=np.float64) for k in KEYS}
        edges=np.array(z["tree_edges"]);words=np.array(z["angle_words"],dtype=np.int64)
    inp=load_inputs(params);n=inp.num_orbitals
    r,b,c=inp.w.shape
    a.output.mkdir(parents=True,exist_ok=True)
    if a.profile=="bound":
        emit(a.output/"bound.json",realignment_bound(inp));return
    H=pair_target(inp)
    C=24 if a.profile=="c24" else 32
    orig=decode(words[n:],edges,12).reshape(r,b,n)
    u,w,s,residual=refit(H,orig,inp.w,inp.W,r,b,C,10)
    u,w,s,residual=fit_joint(H,u,w,s,edges,12,3,16)
    results=[];candidates=[]
    def report(row,candidate=None):
        results.append(row)
        if candidate is not None: candidates.append(candidate)
        emit(a.output/"screen.json",results)
    report({"shape":list(w.shape),"phase":"initial","residual":residual})
    for k in range(9 if a.profile=="b59" else 1):
        if residual<=.02:
            for row,cand in physical_candidates(inp,params,u,w,s,edges,12,[0.,.001,.01]):
                report(row,cand)
        else:
            break
        if a.profile!="b59": break
        U=[];W=[];S=[];loss=[]
        for x,y,z in zip(u,w,s):
            xx,yy,zz,e=remove_one(x,y,z)
            U.append(xx);W.append(yy);S.append(zz);loss.append(e)
        u,w,s=np.array(U),np.array(W),np.array(S)
        report({"shape":list(w.shape),"phase":"deletion","projection_loss":float(np.linalg.norm(loss))})
        u,w,s,residual=fit_joint(H,u,w,s,edges,12,4,20)
        if residual>.02:
            u,w,s,residual=fit_joint(H,u,w,s,edges,12,4,30)
        report({"shape":list(w.shape),"phase":"continuation","residual":residual})
    if not candidates: return
    pp,table,ed,precision,h,row=min(candidates,key=lambda x:x[-1]["estimated_score"])
    plan=sweep(table,precision,h)[0]
    if plan["tq"]<row["tq"]:
        row.update(plan);row["kind"]="rank";row["estimated_score"]=float(row["metrics"]["lambda_eff"])*plan["tq"]
    emit(a.output/"selected.json",row)
    if row["estimated_score"]>=INCUMBENT: return
    dest=a.output/"candidate";dest.mkdir(exist_ok=False)
    np.savez(dest/"submission.npz",**pp,tree_edges=ed)
    cs=(family(table,precision,row["j"],row["split"]) if row["kind"]=="rank"
        else build_angle_k_family(table,precision,row["j"]))
    for k,cc in enumerate(cs): cc.to_file(dest/f"angle_k_{k}.kmb",format="kmb")
    receipt=verify(dest,salt="quantum-circuit-local-v1",shots_per_address=64)
    receipt["improvement"]=REF3/float(receipt["score"]);receipt["profile"]=a.profile
    emit(a.output/"native.json",receipt)
    assert receipt["status"]=="PASS"
if __name__=="__main__": main()

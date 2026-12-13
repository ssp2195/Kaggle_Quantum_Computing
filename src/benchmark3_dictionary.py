"""Global/grouped orbital dictionary compression and low-precision joint refit.

The dictionary is constructed from the original official sample's orbital
vectors. Pivoted orthogonal matching pursuit selects rank-one features by
their contribution to the leading shifted-ERI spectral square root.
"""
import argparse
from pathlib import Path
import sys
import numpy as np
from scipy.linalg import eigh
from src.benchmark3_refit import (
    KEYS,REF3,features,pair_target,encode,decode,fit_block,refit,rotate_params,
    unary_plan,emit,
)
from src.benchmark3_joint_opt import unit,tree_cluster,fit_joint
from src.benchmark3_spectral import groups,refine_gram,physical_shifts
from src.benchmark3_shift_opt import optimize_offsets
from src.benchmark3_rank_rom import family,sweep

INCUMBENT=3234810642.2697353

def omp(G,C,k,cut=1e-10):
    """Select dictionary columns for a multi-output least-squares target.
    G=D^T D; C=D^T Y. Cholesky updates track orthogonal residual correlations.
    """
    m=len(G)
    k=min(k,m)
    diag=np.diag(G).copy()
    residual=C.copy()
    L=np.empty((m,k))
    selected=[]
    for t in range(k):
        score=np.sum(residual*residual,axis=1)/np.maximum(diag,cut)
        score[diag<cut]=-np.inf
        if selected: score[selected]=-np.inf
        i=int(np.argmax(score))
        if not np.isfinite(score[i]): break
        s=np.sqrt(diag[i])
        col=(G[:,i]-L[:,:t]@L[i,:t])/s
        q=residual[i]/s
        L[:,t]=col
        residual-=col[:,None]*q[None,:]
        diag=np.maximum(diag-col*col,0)
        selected.append(i)
    return np.array(selected,dtype=np.int64)

def physical_candidates(inp,pp,u,w,s,edges,brot,alpha_values):
    from dfthcsos.verify import evaluate_words,load_inputs,passes_accuracy,heuristic_costs
    r,b,c=w.shape;n=inp.num_orbitals
    tw=encode(u.reshape(-1,n),edges,brot)
    u=decode(tw,edges,brot).reshape(r,b,n)
    for alpha in alpha_values:
        ss,V,diag=optimize_offsets(inp,u,w,s,alpha)
        p2=rotate_params({**pp,"U":u,"W":w,"H2_I":ss+w.sum(axis=1)},2 if c<80 else 0)
        table=np.vstack((encode(V,edges,brot),tw))
        met=evaluate_words(load_inputs(p2),table,edges,brot)
        row={"shape":[r,b,c],"brot":brot,**diag,"metrics":met,"accuracy_pass":bool(passes_accuracy(met))}
        if row["accuracy_pass"]:
            h=heuristic_costs(n,r,b,c,brot)
            plan=unary_plan(table,brot,h);row.update(plan)
            row["estimated_score"]=float(met["lambda_eff"])*plan["tq"]
            yield row,(p2,table,edges,brot,h,row)
        else: yield row,None

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--verifiers",type=Path,required=True)
    p.add_argument("--input",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--profile",choices=["global","grouped","joint11shift","joint10shift"],required=True)
    a=p.parse_args()
    sys.path.insert(0,str(a.verifiers))
    from dfthcsos.verify import load_inputs,verify
    from dfthcsos.example_submission.angle_k_reference_circuit import build_angle_k_family
    with np.load(a.input,allow_pickle=False) as z:
        params={k:np.array(z[k],dtype=np.float64) for k in KEYS}
        edges=np.array(z["tree_edges"]);words=np.array(z["angle_words"],dtype=np.int64)
    inp=load_inputs(params);n=inp.num_orbitals
    r,b,c=inp.w.shape
    orig=decode(words[n:],edges,12).reshape(r,b,n)
    raw=unit(params["U"])
    H=pair_target(inp)
    results=[];candidates=[]
    a.output.mkdir(parents=True,exist_ok=True)
    def report(row,candidate=None):
        results.append(row)
        if candidate is not None: candidates.append(candidate)
        emit(a.output/"screen.json",results)
    if a.profile.startswith("joint"):
        precision=11 if a.profile=="joint11shift" else 10
        ed=tree_cluster(raw,np.linalg.norm(inp.w,axis=2))
        for C in (48,40,32):
            tw=encode(raw.reshape(-1,n),ed,precision)
            u=decode(tw,ed,precision).reshape(r,b,n)
            u,w,s,residual=refit(H,u,inp.w,inp.W,r,b,C,2)
            u,w,s,residual=fit_joint(H,u,w,s,ed,precision,3,10)
            report({"phase":"joint_refit","shape":[r,b,C],"brot":precision,"residual":residual})
            if residual>.02: continue
            for row,cand in physical_candidates(inp,params,u,w,s,ed,precision,[0.,.001,.01]):
                report(row,cand)
    else:
        # Use 384 modes: the official spectral tail is below 5 mHa.
        ev,V=eigh(H,subset_by_index=(len(H)-384,len(H)-1),check_finite=False)
        Y=V[:,::-1]*np.sqrt(np.maximum(ev[::-1],0))
        D=orig.reshape(-1,n)
        F=features(D)
        G=(D@D.T)**2
        CY=F.T@Y
        if a.profile=="global":
            ids=omp(G,CY,1200)
            for B in (384,512,768,1024,1200):
                if len(ids)<B: continue
                u=D[ids[:B]].reshape(1,B,n)
                ff=F[:,ids[:B]]
                for C in (320,384):
                    w=fit_block(ff,H,C).reshape(1,B,C)
                    X=ff@w[0]
                    residual=float(np.linalg.norm(H-X@X.T))
                    report({"phase":"global_projection","shape":[1,B,C],"residual":residual})
                    if residual>.02: continue
                    s=physical_shifts([X],inp,orig)
                    for row,cand in physical_candidates(inp,params,u,w,s,edges,12,[0.,.001]):
                        report(row,cand)
        else:
            for R,B,C in [(24,24,16),(32,40,12),(48,48,8)]:
                U=[];W=[]
                for Z in groups(Y,n,R,C,"cluster"):
                    idx=omp(G,F.T@Z,B)
                    if len(idx)!=B: raise RuntimeError("insufficient dictionary rank")
                    U.append(D[idx]);W.append(np.linalg.lstsq(F[:,idx],Z,rcond=1e-9)[0])
                u=np.array(U);w=np.array(W)
                for precision in (12,11):
                    ed=edges if precision==12 else tree_cluster(u)
                    table=encode(u.reshape(-1,n),ed,precision)
                    uu=decode(table,ed,precision).reshape(R,B,n)
                    ww,X,residual=refine_gram(H,uu,w.copy(),3)
                    s=physical_shifts(X,inp,orig)
                    report({"phase":"grouped_projection","shape":[R,B,C],"brot":precision,"residual":residual})
                    if residual>.02:
                        uu,ww,s,residual=fit_joint(H,uu,ww,s,ed,precision,2,8)
                        report({"phase":"grouped_joint","shape":[R,B,C],"brot":precision,"residual":residual})
                    if residual>.02: continue
                    for row,cand in physical_candidates(inp,params,uu,ww,s,ed,precision,[0.,.001]):
                        report(row,cand)
    if not candidates:
        print("No accuracy-eligible dictionary/quantized candidate",flush=True);return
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

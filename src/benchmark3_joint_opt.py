"""Joint orbital-vector/weight optimization for compact DFTHC factors.

This is an independent continuous block-coordinate optimizer followed by
quantization and exact PSD weight refitting. All reported winners must pass
the unmodified official-style native verifier.
"""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
from scipy.optimize import minimize
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import pdist
from src.benchmark3_refit import (
    KEYS, REF3, features, pair_target, encode, decode, rotate_params,
    fit_block, refit, one_body, unary_plan, emit,
)
from src.benchmark3_rank_rom import family, sweep

def unit(u):
    norms=np.linalg.norm(u,axis=-1,keepdims=True)
    if np.any(norms<1e-12): raise ValueError("zero vector")
    return u/norms

def tree_cluster(u,weight=None):
    """Merge orbitals by correlation of weighted magnitudes, preserving root 0.
    Reverse merge order gives a parent-before-child spanning tree.
    """
    x=np.abs(u.reshape(-1,u.shape[-1]))
    if weight is not None: x=x*np.sqrt(weight.reshape(-1,1))
    n=x.shape[1]
    mass=(x*x).sum(axis=0)
    d=pdist(x.T,metric="cosine")
    d=np.nan_to_num(d,nan=1.,posinf=1.,neginf=1.)
    Z=linkage(d,method="average")
    rep={i:i for i in range(n)}
    edges=[]
    for k,(a,b,_,_) in enumerate(Z):
        p,q=rep[int(a)],rep[int(b)]
        if q==0 or (p!=0 and mass[q]>mass[p]): p,q=q,p
        rep[n+k]=p
        edges.append((p,q))
    return np.array(edges[::-1],dtype=np.int64)

def tree_star(n):
    return np.array([(0,j) for j in range(1,n)],dtype=np.int64)

def objective(z,M,b,n,c):
    """Loss minus constant ||M||^2, and analytic gradient through normalization."""
    raw=z[:b*n].reshape(b,n)
    w=z[b*n:].reshape(b,c)
    norm=np.linalg.norm(raw,axis=1,keepdims=True)
    norm=np.maximum(norm,1e-12)
    u=raw/norm
    F=features(u)
    X=F@w
    G0=M@X
    gram=X.T@X
    value=float(np.sum(gram*gram)-2*np.sum(X*G0))
    G=4*(X@gram-G0)
    gw=F.T@G
    gf=(G@w.T).T
    i,j=np.tril_indices(n)
    A=np.zeros((b,n,n))
    vals=gf/np.where(i==j,1.,np.sqrt(2.))
    A[:,i,j]=vals
    A[:,j,i]=vals
    gu=2*np.einsum("bij,bj->bi",A,u)
    gu=(gu-u*np.sum(gu*u,axis=1,keepdims=True))/norm
    return value,np.r_[gu.ravel(),gw.ravel()]

def continuous_block(M,u,w,iters):
    b,n=u.shape;c=w.shape[1]
    z=np.r_[u.ravel(),w.ravel()]
    res=minimize(objective,z,args=(M,b,n,c),jac=True,method="L-BFGS-B",
                 options={"maxiter":iters,"maxls":12,"ftol":1e-10,"gtol":1e-8,"maxcor":8})
    v=unit(res.x[:b*n].reshape(b,n))
    return v,res.x[b*n:].reshape(b,c)

def fit_joint(H,u,w,s,edges,brot,sweeps,iters):
    r,b,n=u.shape;c=w.shape[-1]
    X=[features(a)@v for a,v in zip(u,w)]
    cross=[x@q for x,q in zip(X,s)]
    oldnorm=np.linalg.norm(s,axis=1)
    E=H.copy()
    for x in X: E-=x@x.T
    for k in range(sweeps):
        accepted=0
        for i in range(r):
            E+=X[i]@X[i].T
            oldx=X[i]; oldres=float(np.linalg.norm(E-oldx@oldx.T))
            v,ww=continuous_block(E,u[i],w[i],iters)
            v=decode(encode(v,edges,brot),edges,brot)
            f=features(v);ww=fit_block(f,E,c);x=f@ww
            newres=float(np.linalg.norm(E-x@x.T))
            if newres<oldres-1e-12:
                u[i],w[i],X[i]=v,ww,x
                accepted+=1
            E-=X[i]@X[i].T
        print(json.dumps({"joint_sweep":k+1,"accepted_blocks":accepted,"residual":float(np.linalg.norm(E))}),flush=True)
    for i,x in enumerate(X):
        q=np.linalg.lstsq(x,cross[i],rcond=1e-8)[0]
        if np.linalg.norm(q)>max(1.02*oldnorm[i],1e-12):
            q*=1.02*oldnorm[i]/np.linalg.norm(q)
        s[i]=q
    return u,w,s,float(np.linalg.norm(E))

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--verifiers",type=Path,required=True)
    p.add_argument("--input",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--profile",choices=["tree","joint12","joint11"],required=True)
    a=p.parse_args()
    sys.path.insert(0,str(a.verifiers))
    from dfthcsos.verify import load_inputs,evaluate_words,heuristic_costs,passes_accuracy,verify
    from dfthcsos.example_submission.angle_k_reference_circuit import build_angle_k_family
    with np.load(a.input,allow_pickle=False) as z:
        params={k:np.array(z[k],dtype=np.float64) for k in KEYS}
        edges=np.array(z["tree_edges"]); words=np.array(z["angle_words"],dtype=np.int64)
    inp=load_inputs(params);n=inp.num_orbitals
    r,b,c=inp.w.shape
    original=decode(words[n:],edges,12).reshape(r,b,n)
    raw=unit(params["U"])
    cluster=tree_cluster(raw,np.linalg.norm(inp.w,axis=2))
    H=pair_target(inp)
    a.output.mkdir(parents=True,exist_ok=True)
    if a.profile=="tree":
        cfg=[("official",edges,12,raw,r,b,c,0,0),
             ("cluster",cluster,12,raw,r,b,c,0,0),
             ("cluster",cluster,11,raw,r,b,c,2,0),
             ("official",edges,11,raw,r,b,c,2,0),
             ("star",tree_star(n),12,raw,r,b,c,2,0)]
    elif a.profile=="joint12":
        cfg=[("official",edges,12,raw,r,52,40,2,2),
             ("cluster",cluster,12,raw,60,48,40,2,2)]
    else:
        cfg=[("official",edges,11,raw,r,b,48,2,2),
             ("cluster",cluster,11,raw,r,b,48,2,2)]
    results=[];candidates=[]
    for name,ed,precision,source,R,B,C,refits,joints in cfg:
        table=encode(source.reshape(-1,n),ed,precision)
        u=decode(table,ed,precision).reshape(r,b,n)
        w=inp.w.copy();s=inp.W.copy()
        residual=None
        if refits:
            u,w,s,residual=refit(H,u,w,s,R,B,C,refits)
        if joints:
            u,w,s,residual=fit_joint(H,u,w,s,ed,precision,joints,8)
        tw=encode(u.reshape(-1,n),ed,precision)
        u=decode(tw,ed,precision).reshape(R,B,n)
        pp={**params,"U":u,"W":w,"H2_I":s+w.sum(axis=1)}
        ow,gap,scale=one_body(pp,inp,u,ed,precision,3.965477244291833)
        words2=np.vstack((ow,tw))
        pp=rotate_params(pp,2)
        ii=load_inputs(pp);metrics=evaluate_words(ii,words2,ed,precision)
        row={"tree":name,"shape":[R,B,C],"brot":precision,"refits":refits,"joint_sweeps":joints,
             "residual":residual,"shift_scale":scale,"metrics":metrics,"accuracy_pass":bool(passes_accuracy(metrics))}
        if row["accuracy_pass"]:
            h=heuristic_costs(n,R,B,C,precision)
            plan=unary_plan(words2,precision,h);row.update(plan)
            row["estimated_score"]=float(metrics["lambda_eff"])*plan["tq"]
            candidates.append((row["estimated_score"],pp,words2,ed,precision,h,row))
        results.append(row);emit(a.output/"screen.json",results)
    if not candidates:
        print("No accuracy-eligible candidate",flush=True);return
    _,pp,table,ed,precision,h,row=min(candidates,key=lambda x:x[0])
    plan=sweep(table,precision,h)[0]
    if plan["tq"]<row["tq"]:
        row.update(plan);row["kind"]="rank"
        row["estimated_score"]=float(row["metrics"]["lambda_eff"])*row["tq"]
    emit(a.output/"selected.json",row)
    if row["estimated_score"]>=REF3: return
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

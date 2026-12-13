"""Spectral restart for compact double-factorized THC.

Approximate the official shifted ERI by its leading PSD square root,
cluster its modes, fit each mode group by shared rank-one orbital
vectors, then refine the actual Gram residual and verify the circuits.
No competing submission or alternate integrals are used.
"""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
from scipy.linalg import eigh
from scipy.optimize import minimize
from src.benchmark3_refit import (
    KEYS, REF3, features, pair_target, encode, decode, rotate_params,
    fit_block, one_body, unary_plan, emit,
)
from src.benchmark3_joint_opt import unit, tree_cluster, fit_joint
from src.benchmark3_rank_rom import family,sweep

def unpack(y,n):
    # y: packed orthonormal symmetric coordinates, one column per mode
    i,j=np.tril_indices(n)
    a=np.zeros((y.shape[1],n,n))
    v=y.T/np.where(i==j,1.,np.sqrt(2.))
    a[:,i,j]=v
    a[:,j,i]=v
    return a

def groups(Y,n,r,c,mode):
    if Y.shape[1]!=r*c: raise ValueError("group shape")
    if mode=="ordered": return [Y[:,i*c:(i+1)*c] for i in range(r)]
    mass=np.sum(unpack(Y,n)**2,axis=2)
    mass=mass/np.maximum(np.linalg.norm(mass,axis=1,keepdims=True),1e-30)
    rem=list(range(Y.shape[1]))
    out=[]
    for i in range(r):
        seed=rem[0]
        rest=sorted(rem[1:],key=lambda j:float(mass[seed]@mass[j]),reverse=True)
        ix=[seed]+rest[:c-1]
        taken=set(ix);rem=[j for j in rem if j not in taken]
        out.append(Y[:,ix])
    return out

def cp_objective(z,Y,b,n,c):
    v=z[:b*n].reshape(b,n)
    norms=np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1e-12)
    u=v/norms
    w=z[b*n:].reshape(b,c)
    F=features(u);E=F@w-Y
    G=2*E
    gw=F.T@G
    gf=G@w.T
    A=unpack(gf,n)
    gu=2*np.einsum("bij,bj->bi",A,u)
    gu=(gu-u*np.sum(gu*u,axis=1,keepdims=True))/norms
    return float(np.sum(E*E)),np.r_[gu.ravel(),gw.ravel()]

def power_start(A,v):
    # Seek a large sum_c (v^T A_c v)^2, retaining the best iterate.
    best=v.copy();bestval=-1.
    for _ in range(14):
        Av=np.einsum("cij,j->ci",A,v,optimize=True)
        z=Av@v;val=float(z@z)
        if val>bestval: best,bestval=v.copy(),val
        q=z@Av
        norm=np.linalg.norm(q)
        if norm<1e-18: break
        v=q/norm
    return best,bestval

def pursuit(Y,n,b,seed):
    rng=np.random.default_rng(seed)
    E=Y.copy();us=[]
    for k in range(b):
        A=unpack(E,n)
        ix=int(np.argmax(np.sum(E*E,axis=0)))
        v0,V0=np.linalg.eigh(A[ix]);start=V0[:,np.argmax(abs(v0))]
        z=rng.normal(size=Y.shape[1])
        v1,V1=np.linalg.eigh(np.einsum("c,cij->ij",z,A))
        starts=[start,V1[:,np.argmax(abs(v1))]]
        v=max((power_start(A,v) for v in starts),key=lambda x:x[1])[0]
        us.append(v)
        F=features(np.asarray(us))
        w=np.linalg.lstsq(F,Y,rcond=1e-9)[0]
        E=Y-F@w
    return np.asarray(us),w

def fit_cp(Y,n,b,seed,iters):
    u,w=pursuit(Y,n,b,seed)
    c=Y.shape[1]
    z=np.r_[u.ravel(),w.ravel()]
    res=minimize(cp_objective,z,args=(Y,b,n,c),jac=True,method="L-BFGS-B",
                 options={"maxiter":iters,"maxls":15,"ftol":1e-11,"gtol":1e-9,"maxcor":10})
    uu=unit(res.x[:b*n].reshape(b,n))
    ww=np.linalg.lstsq(features(uu),Y,rcond=1e-9)[0]
    return uu,ww,float(np.linalg.norm(features(uu)@ww-Y))

def refine_gram(H,u,w,rounds):
    F=[features(v) for v in u]; X=[f@z for f,z in zip(F,w)]
    E=H.copy()
    for x in X: E-=x@x.T
    print(json.dumps({"spectral_initial_gram_residual":float(np.linalg.norm(E))}),flush=True)
    for k in range(rounds):
        for i in range(len(X)):
            E+=X[i]@X[i].T
            w[i]=fit_block(F[i],E,w.shape[-1])
            X[i]=F[i]@w[i]
            E-=X[i]@X[i].T
        print(json.dumps({"gram_sweep":k+1,"residual":float(np.linalg.norm(E))}),flush=True)
    return w,X,float(np.linalg.norm(E))

def physical_shifts(X,inp,orig):
    # Least-squares reconstruction of the baseline one-body shift vector.
    cross=sum(features(v)@w@s for v,w,s in zip(orig,inp.w,inp.W))
    A=np.concatenate(X,axis=1)
    s=np.linalg.lstsq(A,cross,rcond=1e-8)[0]
    norm=np.linalg.norm(s);reference=np.linalg.norm(inp.W)
    if norm>1e-12 and reference>0:
        s*=reference/norm
    return s.reshape(len(X),X[0].shape[1])

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--verifiers",type=Path,required=True)
    p.add_argument("--input",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--profile",choices=["compact","moderate","wide"],required=True)
    a=p.parse_args()
    sys.path.insert(0,str(a.verifiers))
    from dfthcsos.verify import load_inputs,evaluate_words,heuristic_costs,passes_accuracy,verify
    from dfthcsos.example_submission.angle_k_reference_circuit import build_angle_k_family
    with np.load(a.input,allow_pickle=False) as z:
        params={k:np.array(z[k],dtype=np.float64) for k in KEYS}
        edges=np.array(z["tree_edges"]);words=np.array(z["angle_words"],dtype=np.int64)
    inp=load_inputs(params);n=inp.num_orbitals
    H=pair_target(inp)
    oldr,oldb,_=inp.w.shape
    orig=decode(words[n:],edges,12).reshape(oldr,oldb,n)
    if a.profile=="compact": R,B,C=24,24,16
    elif a.profile=="moderate": R,B,C=32,48,12
    else: R,B,C=48,60,8
    rank=R*C
    e,v=eigh(H,subset_by_index=(len(H)-rank,len(H)-1),check_finite=False)
    Y=v[:,::-1]*np.sqrt(np.maximum(e[::-1],0))
    a.output.mkdir(parents=True,exist_ok=True)
    emit(a.output/"spectral.json",{"shape":[R,B,C],"spectral_rank":rank,
        "spectral_gram_residual":float(np.linalg.norm(H-Y@Y.T))})
    results=[];candidates=[]
    for mode in ("cluster","ordered"):
        U=[];W=[];errs=[]
        for k,Z in enumerate(groups(Y,n,R,C,mode)):
            u,w,err=fit_cp(Z,n,B,seed=812+k,iters=80)
            U.append(u);W.append(w);errs.append(err)
            print(json.dumps({"grouping":mode,"group":k,"cp_residual":err}),flush=True)
        U=np.asarray(U);W=np.asarray(W)
        for precision,ed in [(12,edges),(11,tree_cluster(U,np.linalg.norm(W,axis=2)))]:
            table=encode(U.reshape(-1,n),ed,precision)
            u=decode(table,ed,precision).reshape(R,B,n)
            w,X,residual=refine_gram(H,u,W.copy(),3)
            s=physical_shifts(X,inp,orig)
            # Improve the vectors themselves if the initial rank-one fit is inadequate.
            if residual>.02:
                u,w,s,residual=fit_joint(H,u,w,s,ed,precision,2,8)
            tw=encode(u.reshape(-1,n),ed,precision)
            u=decode(tw,ed,precision).reshape(R,B,n)
            pp={**params,"U":u,"W":w,"H2_I":s+w.sum(axis=1)}
            ow,gap,scale=one_body(pp,inp,u,ed,precision,3.965477244291833)
            table=np.vstack((ow,tw))
            pp=rotate_params(pp,2)
            met=evaluate_words(load_inputs(pp),table,ed,precision)
            row={"shape":[R,B,C],"grouping":mode,"brot":precision,
                "residual":residual,"cp_residual_norm":float(np.linalg.norm(errs)),
                "shift_scale":scale,"metrics":met,"accuracy_pass":bool(passes_accuracy(met))}
            if row["accuracy_pass"]:
                h=heuristic_costs(n,R,B,C,precision)
                plan=unary_plan(table,precision,h)
                row.update(plan);row["estimated_score"]=float(met["lambda_eff"])*plan["tq"]
                candidates.append((row["estimated_score"],pp,table,ed,precision,h,row))
            results.append(row);emit(a.output/"screen.json",results)
    if not candidates:
        print("No accuracy-eligible compact spectral factorization",flush=True);return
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

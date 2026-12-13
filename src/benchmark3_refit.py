"""Quantization-aware DFTHC refitting and exact ensemble gauge optimization.

All numerical candidates are screened by the unchanged competition verifier.
The symmetric pair representation preserves the full N^4 Frobenius norm.
"""
import argparse
import json
import math
from pathlib import Path
import sys
import numpy as np
from scipy.linalg import eigh
from src.benchmark3_rank_rom import REF3, deltas, sweep, family

KEYS=("U","W","H2_I","H1_I","Hsym_lower")

def pack_pairs(a):
    n=a.shape[-1]
    i,j=np.tril_indices(n)
    return a[...,i,j]*np.where(i==j,1.,np.sqrt(2.))

def features(u):
    return pack_pairs(u[:,:,None]*u[:,None,:]).T

def pair_target(inp):
    n=inp.num_orbitals
    i,j=np.tril_indices(n)
    s=np.where(i==j,1.,np.sqrt(2.))
    H=np.asarray(inp.ref["tei"][i[:,None],j[:,None],i[None,:],j[None,:]],dtype=np.float64)
    v=inp.S[i,j]
    d=(i==j).astype(float)
    H+=.5*(v[:,None]*d[None,:]+d[:,None]*v[None,:])
    H*=s[:,None]*s[None,:]
    return (H+H.T)*.5

def rank_certificate(H, tol=.02):
    ev=eigh(H,eigvals_only=True,check_finite=False)[::-1]
    neg=float(np.linalg.norm(np.minimum(ev,0)))
    tail=np.r_[np.cumsum(np.maximum(ev,0)[::-1]**2)[::-1],0.]
    good=np.flatnonzero(tail+neg**2<=tol**2)
    return {"negative_residual":neg,"minimum_psd_rank":int(good[0]) if len(good) else None,
            "tolerance":tol,"tail_at_ranks":{str(k):float(np.sqrt(tail[min(k,len(ev))]+neg**2)) for k in (128,256,384,576,768,1024,1536,2048)}}

def encode(vectors,edges,brot):
    # Invert the parent-before-child tree exactly in continuous arithmetic.
    v=np.asarray(vectors,dtype=float).copy()
    a=np.empty((len(v),len(edges)))
    for t in reversed(range(len(edges))):
        p,c=edges[t]
        a[:,t]=np.arctan2(v[:,c],v[:,p])
        v[:,p]=np.hypot(v[:,p],v[:,c])
        v[:,c]=0
    return np.rint(a*(1<<(brot-1))/np.pi).astype(np.int64)%(1<<brot)

def decode(words,edges,brot):
    v=np.zeros((len(words),len(edges)+1));v[:,0]=1
    for t,(p,c) in enumerate(edges):
        a=words[:,t]*np.pi/(1<<(brot-1))
        u,z=v[:,p].copy(),v[:,c].copy()
        v[:,p]=np.cos(a)*u-np.sin(a)*z
        v[:,c]=np.sin(a)*u+np.cos(a)*z
    return v

def rotate_l1(a,rounds=2,seed=91):
    """Orthogonal Jacobi rotations minimize sum of squared column L1 norms.
    The joint Gram of [w; w_B] is invariant, including the physical shifts.
    """
    a=a.copy()
    rng=np.random.default_rng(seed)
    pairs=[(i,j) for i in range(a.shape[1]) for j in range(i)]
    theta=np.arange(16)*np.pi/32
    co,si=np.cos(theta),np.sin(theta)
    for _ in range(rounds):
        rng.shuffle(pairs)
        for i,j in pairs:
            x,y=a[:,i].copy(),a[:,j].copy()
            X=x[:,None]*co+y[:,None]*si
            Y=-x[:,None]*si+y[:,None]*co
            cost=np.abs(X).sum(axis=0)**2+np.abs(Y).sum(axis=0)**2
            k=int(np.argmin(cost))
            if cost[k]<cost[0]-1e-14:
                a[:,i],a[:,j]=X[:,k],Y[:,k]
    return a

def rotate_params(p,rounds):
    q={k:v.copy() for k,v in p.items()}
    for i in range(len(q["W"])):
        a=rotate_l1(np.vstack((q["W"][i],q["H2_I"][i])),rounds,91+i)
        q["W"][i],q["H2_I"][i]=a[:-1],a[-1]
    return q

def fit_block(F,M,c):
    """Best PSD rank-c approximation within span(F), in Frobenius norm."""
    u,s,vh=np.linalg.svd(F,full_matrices=False)
    keep=s>max(s[0]*1e-10,1e-13)
    u,s,vh=u[:,keep],s[keep],vh[keep]
    T=u.T@M@u
    e,v=eigh((T+T.T)*.5,check_finite=False)
    k=min(c,len(e))
    z=(vh.T/s[None,:])@ (v[:,-k:]*np.sqrt(np.maximum(e[-k:],0)))
    out=np.zeros((F.shape[1],c))
    out[:,:k]=z
    return out

def refit(H, u, w, shifts, r,b,c,sweeps):
    """Prune low-contribution rows/groups then optimize each PSD block.
    Original group one-body contributions are retained as least-squares targets.
    """
    fs=[features(x) for x in u]
    xs=[f@x for f,x in zip(fs,w)]
    strengths=np.array([np.linalg.norm(x.T@x) for x in xs])
    groups=np.sort(np.argsort(strengths)[-r:])
    selected=[]
    F=[]
    W=[]
    targets=[]
    old_norm=[]
    for g in groups:
        idx=np.sort(np.argsort(np.linalg.norm(w[g],axis=1))[-b:])
        selected.append(u[g,idx])
        F.append(fs[g][:,idx])
        targets.append(xs[g]@shifts[g])
        old_norm.append(np.linalg.norm(shifts[g]))
        a=w[g,idx]
        U,S,_=np.linalg.svd(a,full_matrices=False)
        k=min(c,len(S)); z=np.zeros((b,c));z[:,:k]=U[:,:k]*S[:k]
        W.append(z)
    X=[f@w for f,w in zip(F,W)]
    residual=H.copy()
    for x in X: residual-=x@x.T
    print(json.dumps({"refit_initial_residual":float(np.linalg.norm(residual))}),flush=True)
    for sweep_id in range(sweeps):
        for g in range(r):
            # Add back old block then solve its rank-constrained PSD projection.
            residual+=X[g]@X[g].T
            W[g]=fit_block(F[g],residual,c)
            X[g]=F[g]@W[g]
            residual-=X[g]@X[g].T
        print(json.dumps({"sweep":sweep_id+1,"residual":float(np.linalg.norm(residual))}),flush=True)
    out_shifts=[]
    for x,t,norm in zip(X,targets,old_norm):
        z=np.linalg.lstsq(x,t,rcond=1e-8)[0]
        # Keep a reasonable physical shift norm; further global scaling is screened.
        if np.linalg.norm(z)>max(1.02*norm,1e-12):
            z*=1.02*norm/np.linalg.norm(z)
        out_shifts.append(z)
    return np.array(selected),np.array(W),np.array(out_shifts),float(np.linalg.norm(residual))

def one_body(p,inp,u,edges,brot,target_gap):
    from dfthcsos.verify import native_inputs
    from dfthcsos.scoreinfra.dfthc_math import reconstruct_x,build_h1_prime
    w,_,_,_=native_inputs(p)
    s=p["H2_I"]-w.sum(axis=1)
    X=reconstruct_x(u,w)
    tei=np.asarray(inp.ref["tei"])
    h1=np.asarray(inp.ref["oei"],dtype=float)-.5*np.einsum("prrq->pq",tei,dtype=np.float64)
    base=build_h1_prime(h1,inp.S,inp.beta_1,inp.ref["electrons"],np.zeros_like(s),X)
    d=np.einsum("rc,rcpq->pq",s,X,optimize=True)
    def at(t):
        h=base-t*d
        e,v=np.linalg.eigh(h)
        gap=inp.energy_upper-(inp.ref["ecore"]-inp.ref["electrons"]*inp.beta_1-(np.abs(e).sum()-e.sum())-.5*t*t*np.sum(s*s))
        return float(gap),v
    from scipy.optimize import brentq
    scales=np.r_[np.linspace(.5,1.5,41),1.]
    vals=[(float(t),at(t)[0]-target_gap) for t in np.unique(scales)]
    roots=[t for t,f in vals if abs(f)<1e-10]
    for (a,f),(b,g) in zip(vals,vals[1:]):
        if f*g<0: roots.append(brentq(lambda t:at(t)[0]-target_gap,a,b,xtol=1e-12))
    # Use closest scale to original if multiple roots; no score loopholes.
    t=min(roots,key=lambda x:abs(x-1)) if roots else 1.
    gap,v=at(t)
    p["H2_I"]=t*s+w.sum(axis=1)
    return encode(v.T,edges,brot),gap,t

def unary_t(delta):
    """Exact reference unary segment-tree count on valid addresses."""
    a=len(delta); n=(a-1).bit_length()
    def rec(lo,hi):
        if lo>=a or hi-lo==1 or (hi<=a and np.all(delta[lo:hi]==delta[lo])): return 0
        mid=(lo+hi)//2
        if a<=mid: return rec(lo,mid)
        return 1+rec(lo,mid)+rec(mid,hi)
    half=1<<(n-1)
    return rec(0,half)+rec(half,2*half)

def unary_plan(words,brot,h):
    n=(len(words)-1).bit_length()
    best=None
    for j in range(1,min(75,(128-2*n+1)//brot)+1):
        t=2*sum(unary_t(d) for d in deltas(words,j))
        q=h["persistent_qubits"]+j*brot+max(h["temporary_qubits"],n-1)
        plan={"j":j,"angles_toffoli":t,"total_qubits":q,"total_toffoli":t+h["toffoli"],"tq":q*(t+h["toffoli"]),"kind":"unary"}
        if best is None or plan["tq"]<best["tq"]: best=plan
    return best

def emit(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,indent=2,default=float))
    print(json.dumps(obj,default=float),flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--verifiers",type=Path,required=True)
    p.add_argument("--input",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--profile",choices=["rotate","refit12","refit11","prune","rank"],required=True)
    a=p.parse_args()
    sys.path.insert(0,str(a.verifiers))
    from dfthcsos.verify import load_inputs,evaluate_words,heuristic_costs,passes_accuracy,verify
    from dfthcsos.example_submission.angle_k_reference_circuit import build_angle_k_family
    with np.load(a.input,allow_pickle=False) as z:
        params={k:np.array(z[k],dtype=np.float64) for k in KEYS}
        edges=np.array(z["tree_edges"]); words=np.array(z["angle_words"],dtype=np.int64)
    inp=load_inputs(params); n=inp.num_orbitals
    r,b,c=inp.w.shape
    a.output.mkdir(parents=True,exist_ok=True)
    if a.profile=="rank":
        emit(a.output/"rank.json",rank_certificate(pair_target(inp)))
        return
    if a.profile=="rotate":
        configs=[(r,b,c,12,0),(r,b,48,12,0),(r,b,40,12,0)]
    elif a.profile=="refit12":
        configs=[(r,b,48,12,2),(r,b,40,12,3),(r,b,32,12,4)]
    elif a.profile=="refit11":
        configs=[(r,b,60,11,3),(r,b,48,11,3),(r,b,40,11,4),(r,b,60,10,4)]
    else:
        configs=[(r,56,48,12,3),(r,52,40,12,3),(60,48,40,12,4),(48,40,32,12,4)]
    H=pair_target(inp) if any(x[-1] for x in configs) else None
    source=decode(words[n:],edges,12).reshape(r,b,n)
    results=[]; candidates=[]
    for R,B,C,precision,rounds in configs:
        if rounds:
            # Round two-body vectors first, then optimize weights against official integrals.
            raw=encode(source.reshape(-1,n),edges,precision)
            uu=decode(raw,edges,precision).reshape(r,b,n)
            u,w,s,residual=refit(H,uu,inp.w,inp.W,R,B,C,rounds)
            # Re-encode quantized vectors and fit one-body eigensystem to decoded X.
            tw=encode(u.reshape(-1,n),edges,precision)
            u=decode(tw,edges,precision).reshape(R,B,n)
            pp={**params,"U":u,"W":w,"H2_I":s+w.sum(axis=1)}
            ow,gap,scale=one_body(pp,inp,u,edges,precision,3.965477244291833)
            table=np.vstack((ow,tw))
        else:
            from src.benchmark3_rank_rom import compress_c
            pp=params if C==c else compress_c(params,C)
            table=words.copy()
            residual=None
        pp=rotate_params(pp,2)
        ii=load_inputs(pp)
        met=evaluate_words(ii,table,edges,precision)
        row={"shape":[R,B,C],"brot":precision,"sweeps":rounds,"fit_residual":residual,"metrics":met,"accuracy_pass":bool(passes_accuracy(met))}
        if row["accuracy_pass"]:
            h=heuristic_costs(n,R,B,C,precision)
            plan=unary_plan(table,precision,h)
            row.update(plan)
            row["estimated_score"]=float(met["lambda_eff"])*plan["tq"]
            candidates.append((row["estimated_score"],pp,table,precision,row,h))
        results.append(row)
        emit(a.output/"screen.json",results)
    if not candidates:
        print("No accuracy-eligible candidate in profile",flush=True); return
    _,pp,table,precision,row,h=min(candidates,key=lambda x:x[0])
    rank=sweep(table,precision,h)[0]
    if rank["tq"]<row["tq"]:
        row.update(rank);row["kind"]="rank"
        row["estimated_score"]=float(row["metrics"]["lambda_eff"])*row["tq"]
    emit(a.output/"selected.json",row)
    if row["estimated_score"]>=REF3:
        print("No improvement over reference; not promoting",flush=True);return
    dest=a.output/"candidate";dest.mkdir(exist_ok=False)
    np.savez(dest/"submission.npz",**pp,tree_edges=edges)
    cs=(family(table,precision,row["j"],row["split"]) if row["kind"]=="rank"
        else build_angle_k_family(table,precision,row["j"]))
    for k,cc in enumerate(cs): cc.to_file(dest/f"angle_k_{k}.kmb",format="kmb")
    receipt=verify(dest,salt="quantum-circuit-local-v1",shots_per_address=64)
    receipt["improvement"]=REF3/float(receipt["score"])
    receipt["profile"]=a.profile
    emit(a.output/"native.json",receipt)
    assert receipt["status"]=="PASS"
if __name__=="__main__": main()

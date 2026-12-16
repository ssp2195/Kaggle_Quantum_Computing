"""Independent wide DFTHC restart from official integrals and official sample.

Public motivation (not code/data inputs):
https://qarena.ai/b/dfthcsos/leaderboard
https://github.com/nasir26/vqcc-kaggle (reported wide 8 x 143 x 44 shape)
https://github.com/MaricelPS/verifiable-quantum-compilation/blob/main/chemistry/README.md
No contestant weights, angle words, code or circuits are imported.

Use a global PSD square root, source-subspace alignment, pooled projector
pursuit and simultaneous Gram optimization; then reduce copy rank and
continue quantization. Every final score uses the unchanged official verifier.
"""
import argparse
from pathlib import Path
import sys
import numpy as np
from scipy.linalg import eigh
from scipy.cluster.hierarchy import linkage, cut_tree
from scipy.optimize import minimize
from src.benchmark3_refit import KEYS, REF3, features, pair_target, encode, decode, fit_block, emit
from src.benchmark3_joint_opt import unit, tree_cluster, fit_joint
from src.benchmark3_spectral import unpack, groups, cp_objective, physical_shifts
from src.benchmark3_budget_first import align_square_root
from src.benchmark3_dictionary import omp, physical_candidates
from src.benchmark3_homotopy import lattice_sweep
from src.benchmark3_rank_rom import sweep, family

R,B,C0=8,143,60
INCUMBENT=1543332617.4226842
TARGET=REF3/10

def source_orientation(Y,source,w):
    """Cluster *source group subspaces* before global spectral alignment."""
    X=[features(a)@z for a,z in zip(source,w)]
    # Diagonal of each block's feature-space covariance, not only the
    # original orbital populations; weight-independent normalized descriptor.
    D=np.array([np.sqrt(np.sum(x*x,axis=1)) for x in X])
    D=D/np.maximum(np.linalg.norm(D,axis=1,keepdims=True),1e-14)
    labels=cut_tree(linkage(D,method="ward"),n_clusters=R).ravel()
    aligned=[]
    for i in range(R):
        ix=np.flatnonzero(labels==i)
        z=np.concatenate([X[k] for k in ix],axis=1)
        a,s,_=np.linalg.svd(z,full_matrices=False)
        k=min(C0,len(s));out=np.zeros((len(Y),C0))
        out[:,:k]=a[:,:k]*s[:k]
        aligned.append(out)
    return align_square_root(Y,np.concatenate(aligned,axis=1))

def init_blocks(Z,D,F,G):
    out=[]
    for i in range(R):
        y=Z[:,i*C0:(i+1)*C0]
        ix=omp(G,F.T@y,B)
        if len(ix)<B:ix=np.r_[ix,np.setdiff1d(np.arange(len(D)),ix)[:B-len(ix)]]
        a=D[ix].copy()
        w=np.linalg.lstsq(F[:,ix],y,rcond=1e-10)[0]
        out.append((a,w))
    return np.array([x[0] for x in out]),np.array([x[1] for x in out])

def concatenate(u,w):
    return np.concatenate([features(a)@z for a,z in zip(u,w)],axis=1)

def gram_error(H,u,w):
    X=concatenate(u,w)
    return float(np.linalg.norm(H-X@X.T))

def mode_polish(Z,u,w,iters):
    C=w.shape[-1];n=u.shape[-1]
    U=[];W=[]
    for i in range(R):
        y=Z[:,i*C:(i+1)*C]
        z=np.r_[u[i].ravel(),w[i].ravel()]
        sol=minimize(cp_objective,z,args=(y,B,n,C),jac=True,method="L-BFGS-B",
            options={"maxiter":iters,"maxls":25,"ftol":1e-13,"gtol":1e-9,"maxcor":15})
        a=unit(sol.x[:B*n].reshape(B,n))
        v=np.linalg.lstsq(features(a),y,rcond=1e-10)[0]
        U.append(a);W.append(v)
    return np.array(U),np.array(W)

def gram_polish(H,Y,u,w,iters):
    """All groups move together; compute the gradient in square-root space.

    The truncated PSD target is used for efficient gradients. The full
    Hamiltonian residual (including omitted spectral modes) is checked
    independently after every optimization stage.
    """
    C=w.shape[-1];n=u.shape[-1];P=R*B*n
    const=float(np.sum((Y.T@Y)**2))
    def objective(z):
        raw=z[:P].reshape(R,B,n)
        norm=np.maximum(np.linalg.norm(raw,axis=2,keepdims=True),1e-14)
        a=raw/norm
        W=z[P:].reshape(R,B,C)
        F=[features(v) for v in a]
        X=np.concatenate([f@q for f,q in zip(F,W)],axis=1)
        K=X.T@X;cross=Y.T@X
        val=float(np.sum(K*K)-2*np.sum(cross*cross)+const)
        dX=4*(X@K-Y@cross)
        gu=[];gw=[]
        for i,f in enumerate(F):
            g=dX[:,i*C:(i+1)*C]
            gw.append(f.T@g)
            A=unpack(g@W[i].T,n)
            q=2*np.einsum("bij,bj->bi",A,a[i])
            q=(q-a[i]*np.sum(q*a[i],axis=1,keepdims=True))/norm[i]
            gu.append(q)
        return val,np.r_[np.array(gu).ravel(),np.array(gw).ravel()]
    z=np.r_[u.ravel(),w.ravel()]
    sol=minimize(objective,z,jac=True,method="L-BFGS-B",
        options={"maxiter":iters,"maxls":25,"ftol":1e-14,"gtol":1e-9,"maxcor":20})
    a=unit(sol.x[:P].reshape(R,B,n));v=sol.x[P:].reshape(R,B,C)
    old=gram_error(H,u,w);new=gram_error(H,a,v)
    if new>old:return u,w,old,int(sol.nit)
    return a,v,new,int(sol.nit)

def shrink(w,C):
    out=[]
    for z in w:
        a,s,_=np.linalg.svd(z,full_matrices=False)
        out.append(a[:,:C]*s[:C])
    return np.array(out)

def train(H,source,w0,out,resume=None):
    n=source.shape[-1]
    e,v=eigh(H,subset_by_index=(len(H)-R*C0,len(H)-1),check_finite=False)
    Y=v[:,::-1]*np.sqrt(np.maximum(e[::-1],0))
    tail=float(np.linalg.norm(H-Y@Y.T))
    print("Spectral tail",tail,flush=True)
    if tail>.02:raise ValueError("spectral rank excludes design")
    if resume is not None:
        with np.load(resume,allow_pickle=False) as z:
            u,w=z['U'],z['W']
        err=gram_error(H,u,w)
        hist=[dict(stage='resume',C=w.shape[-1],residual=err)]
        results=[]
        for steps in (2000,4000,4000,4000):
            old=err
            u,w,err,nit=gram_polish(H,Y,u,w,steps)
            hist.append(dict(stage='resume_gram',C=w.shape[-1],residual=err,iterations=nit))
            emit(out/'training.json',hist)
            np.savez_compressed(out/'checkpoint.npz',U=u,W=w)
            print(hist[-1],flush=True)
            if err<.012 or old-err<.0001:break
        results.append((err,u.copy(),w.copy()))
        if err<.012:
            for C in (48,44):
                if C>=w.shape[-1]:continue
                a,ww,ee,nit=gram_polish(H,Y,u,shrink(w,C),3000)
                hist.append(dict(stage='resume_rank',C=C,residual=ee,iterations=nit))
                emit(out/'training.json',hist)
                np.savez_compressed(out/f'checkpoint_C{C}.npz',U=a,W=ww)
                print(hist[-1],flush=True)
                results.append((ee,a.copy(),ww.copy()))
                if ee>.016:break
                u,w,err=a,ww,ee
        return results
    D=source.reshape(-1,n).copy()
    F=features(D);G=(D@D.T)**2
    init=[]
    for name,Z in [("source_subspace",source_orientation(Y,source,w0)),
                   ("orbital_cluster",np.concatenate(groups(Y,n,R,C0,"cluster"),axis=1))]:
        u,w=init_blocks(Z,D,F,G)
        err=gram_error(H,u,w)
        init.append((err,u,w,name));print("initializer",name,err,flush=True)
    del D,F,G
    err,u,w,name=min(init,key=lambda x:x[0])
    hist=[dict(stage="initializer",mode=name,residual=err,spectral_tail=tail)]
    def checkpoint(stage,err,u,w,**diag):
        hist.append(dict(stage=stage,C=w.shape[-1],residual=err,**diag))
        emit(out/"training.json",hist)
        np.savez_compressed(out/"checkpoint.npz",U=u,W=w)
        print(hist[-1],flush=True)
    for k in range(4):
        Z=align_square_root(Y,concatenate(u,w))
        a,z=mode_polish(Z,u,w,70)
        val=gram_error(H,a,z)
        if val<err:u,w,err=a,z,val
        u,w,err,nit=gram_polish(H,Y,u,w,120)
        checkpoint("aligned_joint",err,u,w,sweep=k+1,iterations=nit)
        if err<.016:break
    # Retain the strongest result; longer direct Gram training can be resumed
    # from the checkpoint rather than rebuilding initialization.
    for steps in (240,480):
        if err<.015:break
        old=err
        u,w,err,nit=gram_polish(H,Y,u,w,steps)
        checkpoint("direct_gram",err,u,w,iterations=nit)
        if old-err<1e-5:break
    results=[(err,u.copy(),w.copy())]
    if err>.040:return results
    for C in (52,48,44):
        ww=shrink(w,C)
        ee=gram_error(H,u,ww)
        a,ww,ee,nit=gram_polish(H,Y,u,ww,300)
        checkpoint("copy_rank_continuation",ee,a,ww,iterations=nit)
        results.append((ee,a.copy(),ww.copy()))
        if ee>.035:break
        u,w,err=a,ww,ee
    return results

def quant_global(H,u,w,s,ed,p,steps=160):
    """Global straight-through Gram descent; accept only exact rounded loss decreases."""
    shape=u.shape;n=shape[-1];C=w.shape[-1]
    def quant(v):
        return decode(encode(unit(v).reshape(-1,n),ed,p),ed,p).reshape(shape)
    u=quant(u);latent=u.copy()
    cross=[features(a)@b@c for a,b,c in zip(u,w,s)]
    best=gram_error(H,u,w);rate=2.0**(-p);stale=0
    for it in range(steps):
        F=[features(a) for a in u]
        X=np.concatenate([f@v for f,v in zip(F,w)],axis=1)
        D=4*((X@X.T-H)@X)
        gu=[];gw=[]
        for i,f in enumerate(F):
            d=D[:,i*C:(i+1)*C]
            gw.append(f.T@d)
            A=unpack(d@w[i].T,n)
            q=2*np.einsum("bij,bj->bi",A,u[i])
            gu.append(q-u[i]*np.sum(q*u[i],axis=1,keepdims=True))
        gu=np.array(gu);gw=np.array(gw)
        latent=unit(latent-rate*gu/max(np.sqrt(np.mean(gu*gu)),1e-20))
        v=quant(latent);accepted=False
        for scale in (1.,.25,.0625,0.):
            z=w-scale*rate*gw/max(np.sqrt(np.mean(gw*gw)),1e-20)
            err=gram_error(H,v,z)
            if err<best-1e-10:
                u,w,best=v,z,err;accepted=True;break
        stale=0 if accepted else stale+1
        if stale>=12:
            latent=u.copy();rate*=.5;stale=0
        if it%10==0:print("global quant",p,it,best,rate,flush=True)
        if best<.0195 or rate<2.0**(-p-5):break
    for i in range(len(u)):
        s[i]=np.linalg.lstsq(features(u[i])@w[i],cross[i],rcond=1e-8)[0]
    return u,w,s,best

def weight_polish(H,u,w,s,steps=160):
    """Optimize continuous weights independently of rounded orbital proposals."""
    F=[features(a) for a in u]
    C=w.shape[-1];shape=w.shape
    cross=[f@b@c for f,b,c in zip(F,w,s)]
    def objective(z):
        W=z.reshape(shape)
        X=np.concatenate([f@b for f,b in zip(F,W)],axis=1)
        E=X@X.T-H
        D=4*(E@X)
        return float(np.sum(E*E)),np.array([f.T@D[:,i*C:(i+1)*C] for i,f in enumerate(F)]).ravel()
    sol=minimize(objective,w.ravel(),jac=True,method="L-BFGS-B",
        options={"maxiter":steps,"ftol":1e-13,"gtol":1e-9,"maxcor":15})
    v=sol.x.reshape(shape)
    old=gram_error(H,u,w);new=gram_error(H,u,v)
    if not np.isfinite(new) or new>=old:return w,s,old
    ss=np.array([np.linalg.lstsq(f@b,c,rcond=1e-8)[0] for f,b,c in zip(F,v,cross)])
    return v,ss,new

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--verifiers",type=Path,required=True)
    p.add_argument("--input",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--resume",type=Path)
    p.add_argument("--resume-quant",type=Path)
    p.add_argument("--fixed-precision",type=int,choices=(10,11))
    a=p.parse_args();sys.path.insert(0,str(a.verifiers))
    from dfthcsos.verify import load_inputs,verify
    from dfthcsos.example_submission.angle_k_reference_circuit import build_angle_k_family
    a.output.mkdir(parents=True,exist_ok=True)
    with np.load(a.input,allow_pickle=False) as z:
        params={k:np.array(z[k],dtype=np.float64) for k in KEYS}
        ed=np.array(z["tree_edges"]);words=np.array(z["angle_words"],dtype=np.int64)
    inp=load_inputs(params);n=inp.num_orbitals
    source=decode(words[n:],ed,12).reshape(*inp.w.shape[:2],n)
    H=pair_target(inp)
    if a.resume_quant:
        with np.load(a.resume_quant,allow_pickle=False) as z:
            u,w,s,ed=(z[k] for k in ("U","W","S","tree_edges"))
        results=[(gram_error(H,u,w),u,w)]
        saved_tree,saved_shifts=ed,s
    else:
        results=train(H,source,inp.w,a.output,a.resume)
    rows=[];candidates=[]
    for err,u,w in sorted(results,key=lambda x:x[2].shape[-1]):
        if err>.025 and not a.fixed_precision:continue
        if a.resume_quant:
            ed,s=saved_tree,saved_shifts
        else:
            ed=tree_cluster(u,np.linalg.norm(w,axis=2))
            s=physical_shifts([features(v)@q for v,q in zip(u,w)],inp,source)
        for p in ((a.fixed_precision,) if a.fixed_precision else ((11,10,9,8) if a.resume_quant else (12,11,10,9,8))):
            uu=decode(encode(u.reshape(-1,n),ed,p),ed,p).reshape(u.shape)
            ww,ss=w.copy(),s.copy()
            ee=gram_error(H,uu,ww)
            for cycle in range(4 if a.fixed_precision else 1):
                old=ee
                if a.fixed_precision:
                    ww,ss,ee=weight_polish(H,uu,ww,ss)
                uu,ww,ss,ee=quant_global(H,uu,ww,ss,ed,p)
                uu,ww,ss,ee=lattice_sweep(H,uu,ww,ss,ed,p,8)
                print("fixed cycle",p,cycle,old,ee,flush=True)
                np.savez_compressed(a.output/f'checkpoint_quant_C{ww.shape[-1]}_p{p}.npz',U=uu,W=ww,S=ss,tree_edges=ed)
                if old-ee<1e-5 or ee<.0195:break
            row=dict(stage="quantized",shape=list(ww.shape),brot=p,residual=ee)
            rows.append(row);emit(a.output/"screen.json",rows)
            np.savez_compressed(a.output/f'checkpoint_quant_C{ww.shape[-1]}_p{p}.npz',U=uu,W=ww,S=ss,tree_edges=ed)
            u,w,s=uu,ww,ss
            if ee>.02:
                if ee>.05:break
                continue
            for row,cand in physical_candidates(inp,params,uu,ww,ss,ed,p,[0.,.001,.01]):
                rows.append(row);emit(a.output/"screen.json",rows)
                if cand is not None:candidates.append(cand)
            u,w,s=uu,ww,ss
    if not candidates:
        print("No accuracy-qualified wide candidate; retain checkpoint, not incumbent",flush=True);return
    finalists=[]
    for pp,table,ed,p,h,row in sorted(candidates,key=lambda x:x[-1]["estimated_score"])[:3]:
        row=dict(row)
        plan=sweep(table,p,h)[0]
        if plan["tq"]<row["tq"]:
            row.update(plan);row["kind"]="rank"
            row["estimated_score"]=float(row["metrics"]["lambda_eff"])*plan["tq"]
        # Independent exact tensor compiler, if present.
        try:
            from src.benchmark3_tensor_xor import tensor_sweep
        except ImportError:
            tensor_sweep=None
        if tensor_sweep is not None:
            q,plans=tensor_sweep(table,p,h)
            if q is not None and q["tq"]<row["tq"]:
                row.update(q);row["kind"]="tensor"
                row["estimated_score"]=float(row["metrics"]["lambda_eff"])*q["tq"]
            else:plans=None
        else:plans=None
        finalists.append((row["estimated_score"],pp,table,ed,p,row,plans))
    score,pp,table,ed,p,row,plans=min(finalists,key=lambda x:x[0])
    emit(a.output/"selected.json",row)
    if score>=INCUMBENT:return
    dest=a.output/"candidate";dest.mkdir(exist_ok=False)
    np.savez(dest/"submission.npz",**pp,tree_edges=ed)
    if row["kind"]=="tensor":
        from src.benchmark3_tensor_xor import compile_tensor_family
        cs=compile_tensor_family(table,p,row["j"],plans)
    elif row["kind"]=="rank":cs=family(table,p,row["j"],row["split"])
    else:cs=build_angle_k_family(table,p,row["j"])
    for k,c in enumerate(cs):c.to_file(dest/f"angle_k_{k}.kmb",format="kmb")
    receipt=verify(dest,salt="quantum-circuit-local-v1",shots_per_address=64)
    receipt["improvement"]=REF3/float(receipt["score"]);receipt["profile"]="wide_global_gram"
    emit(a.output/"native.json",receipt)
    assert receipt["status"]=="PASS"
    print("Native receipt",receipt,flush=True)

if __name__=="__main__":main()

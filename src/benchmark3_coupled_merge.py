"""Adaptive group merging with coupled Gram-residual optimization.

Train against the true shifted ERI, starting from the accurate continuous
reference. Merge compatible group dictionaries and jointly refine several
groups at a time, permitting correlated changes that single-group coordinate
descent cannot make. Resource-aware stopping uses the unchanged verifier.
"""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
from scipy.optimize import minimize
from scipy.linalg import eigh
from src.benchmark3_refit import KEYS,REF3,features,pair_target,encode,decode,fit_block,refit,emit
from src.benchmark3_joint_opt import unit,tree_cluster,fit_joint
from src.benchmark3_dictionary import omp,physical_candidates
from src.benchmark3_budget_first import fit_mode_group
from src.benchmark3_homotopy import continuous,lattice_sweep
from src.benchmark3_spectral import physical_shifts
from src.benchmark3_rank_rom import sweep,family

INCUMBENT=2948182296.7436476

def coupled_objective(z,M,R,B,N,C):
    raw=z[:R*B*N].reshape(R,B,N)
    w=z[R*B*N:].reshape(R,B,C)
    norm=np.maximum(np.linalg.norm(raw,axis=-1,keepdims=True),1e-12)
    u=raw/norm
    f=[features(a) for a in u]
    x=np.concatenate([a@b for a,b in zip(f,w)],axis=1)
    MX=M@x;G=x.T@x
    val=float(np.sum(G*G)-2*np.sum(x*MX))
    gx=4*(x@G-MX)
    gw=[];gu=[]
    i,j=np.tril_indices(N)
    scale=np.where(i==j,1.,np.sqrt(2.))
    for r in range(R):
        g=gx[:,r*C:(r+1)*C]
        gw.append(f[r].T@g)
        gf=(g@w[r].T).T/scale
        A=np.zeros((B,N,N));A[:,i,j]=gf;A[:,j,i]=gf
        a=2*np.einsum("bij,bj->bi",A,u[r])
        a=(a-u[r]*np.sum(a*u[r],axis=1,keepdims=True))/norm[r]
        gu.append(a)
    return val,np.r_[np.asarray(gu).ravel(),np.asarray(gw).ravel()]

def coupled_refit(M,u,w,iters):
    R,B,N=u.shape;C=w.shape[-1]
    z=np.r_[u.ravel(),w.ravel()]
    old=coupled_objective(z,M,R,B,N,C)[0]
    opt=minimize(coupled_objective,z,args=(M,R,B,N,C),jac=True,method="L-BFGS-B",
                 options={"maxiter":iters,"maxls":20,"ftol":1e-13,"gtol":1e-9,"maxcor":15})
    if opt.fun>old:return u,w
    return unit(opt.x[:R*B*N].reshape(R,B,N)),opt.x[R*B*N:].reshape(R,B,C)

def coupled_sweeps(H,u,w,rounds,iters,block=3,seed=42):
    u=u.copy();w=w.copy()
    X=[features(a)@b for a,b in zip(u,w)]
    E=H.copy()
    for x in X:E-=x@x.T
    rng=np.random.default_rng(seed)
    for k in range(rounds):
        ix=rng.permutation(len(u))
        for j in range(0,len(ix),block):
            ids=ix[j:j+block]
            old=sum(X[r]@X[r].T for r in ids)
            M=E+old
            a,b=coupled_refit(M,u[ids],w[ids],iters)
            z=[features(v)@q for v,q in zip(a,b)]
            residual=M-sum(x@x.T for x in z)
            if np.linalg.norm(residual)<np.linalg.norm(E):
                u[ids],w[ids]=a,b
                for r,x in zip(ids,z):X[r]=x
                E=residual
        print(json.dumps({"coupled_sweep":k+1,"groups":len(u),"residual":float(np.linalg.norm(E))}),flush=True)
    return u,w,float(np.linalg.norm(E))

def merge_pair(u,w,E,i,j,iters=60):
    """Replace two groups with one shared rank-one dictionary of same B,C."""
    B,N=u.shape[1:];C=w.shape[-1]
    Xi=features(u[i])@w[i];Xj=features(u[j])@w[j]
    M=E+Xi@Xi.T+Xj@Xj.T
    Y=np.concatenate((Xi,Xj),axis=1)
    _,s,vh=np.linalg.svd(Y,full_matrices=False)
    Z=Y@vh[:C].T
    D=np.concatenate((u[i],u[j]),axis=0)
    F=features(D);G=F.T@F
    ix=omp(G,F.T@Z,B)
    if len(ix)<B:
        ix=np.r_[ix,np.setdiff1d(np.arange(len(D)),ix)[:B-len(ix)]]
    a=D[ix];b=np.linalg.lstsq(F[:,ix],Z,rcond=1e-9)[0]
    a,b=fit_mode_group(Z,a,b,iters,alpha=0.)
    a,b=continuous(M,a,b,iters)
    x=features(a)@b
    err=float(np.linalg.norm(M-x@x.T))
    return a,b,err

def choose_merge(H,u,w,top=8):
    X=[features(a)@b for a,b in zip(u,w)]
    E=H.copy()
    for x in X:E-=x@x.T
    # Include rank-truncation and overlap costs; candidates are evaluated
    # against the actual full residual, not promoted from this proxy.
    norm=[float(np.linalg.norm(x.T@x)) for x in X]
    candidates=[]
    C=w.shape[-1]
    for i in range(len(u)):
        for j in range(i):
            cross=X[i].T@X[j]
            gram=np.block([[X[i].T@X[i],cross],[cross.T,X[j].T@X[j]]])
            ev=np.linalg.eigvalsh(gram)
            tail=float(np.linalg.norm(ev[:-C]))
            overlap=float(np.sum(cross*cross))/max(norm[i]*norm[j],1e-30)
            candidates.append((tail+0.01*(norm[i]+norm[j])*(1-overlap),i,j))
    best=None
    for _,i,j in sorted(candidates)[:top]:
        a,b,err=merge_pair(u,w,E,i,j)
        if best is None or err<best[0]:best=err,i,j,a,b
    err,i,j,a,b=best
    keep=[k for k in range(len(u)) if k not in (i,j)]
    return np.concatenate((u[keep],a[None])),np.concatenate((w[keep],b[None])),err,(i,j)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--verifiers",type=Path,required=True)
    p.add_argument("--input",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--profile",choices=["merge32","merge48","coupled10"],required=True)
    a=p.parse_args();sys.path.insert(0,str(a.verifiers))
    from dfthcsos.verify import load_inputs,verify
    from dfthcsos.example_submission.angle_k_reference_circuit import build_angle_k_family
    with np.load(a.input,allow_pickle=False) as f:
        params={k:np.array(f[k],dtype=np.float64) for k in KEYS}
        edges=np.array(f["tree_edges"]);words=np.array(f["angle_words"],dtype=np.int64)
    inp=load_inputs(params);n=inp.num_orbitals;R,B,C=inp.w.shape
    H=pair_target(inp);raw=unit(params["U"]);orig=decode(words[n:],edges,12).reshape(R,B,n)
    rows=[];cands=[];a.output.mkdir(parents=True,exist_ok=True)
    if a.profile=="coupled10":
        u,w,s,err=refit(H,raw,inp.w,inp.W,R,B,48,3)
        u,w,err=coupled_sweeps(H,u,w,8,48,block=3)
        stages=[(u,w)]
    else:
        C=int(a.profile[-2:])
        u,w,s,err=refit(H,raw,inp.w,inp.W,R,B,C,3)
        u,w,err=coupled_sweeps(H,u,w,4,32,block=3)
        stages=[(u.copy(),w.copy())]
        for step in range(17):
            v,z,err,pair=choose_merge(H,u,w)
            print(json.dumps({"merged_pair":pair,"groups":len(v),"pre_refit_error":err}),flush=True)
            v,z,err=coupled_sweeps(H,v,z,4,48,block=3,seed=81+step)
            row={"shape":list(z.shape),"phase":"merge","residual":err}
            rows.append(row);emit(a.output/"screen.json",rows)
            if err>.035:
                v,z,err=coupled_sweeps(H,v,z,8,64,block=4,seed=381+step)
                row={"shape":list(z.shape),"phase":"merge_recovery","residual":err}
                rows.append(row);emit(a.output/"screen.json",rows)
            if err>.035:break
            u,w=v,z
            if err<.020 and (len(u)%4==0 or step==0):
                stages.append((u.copy(),w.copy()))
    # Test all usable checkpoints, smallest first.
    for u,w in reversed(stages):
        ed=tree_cluster(u,np.linalg.norm(w,axis=2))
        for precision in (10,11) if a.profile=="coupled10" else (11,10,12):
            uu=decode(encode(u.reshape(-1,n),ed,precision),ed,precision).reshape(u.shape)
            X=[features(v)@z for v,z in zip(uu,w)]
            s=physical_shifts(X,inp,orig)
            uu,ww,ss,err=fit_joint(H,uu,w.copy(),s,ed,precision,6,24)
            uu,ww,ss,err=lattice_sweep(H,uu,ww,ss,ed,precision,8)
            row={"shape":list(ww.shape),"phase":"quantized_checkpoint","brot":precision,"residual":err}
            rows.append(row);emit(a.output/"screen.json",rows)
            if err<=.02:
                for row,cand in physical_candidates(inp,params,uu,ww,ss,ed,precision,[0.,.001]):
                    rows.append(row);emit(a.output/"screen.json",rows)
                    if cand is not None:cands.append(cand)
    if not cands:print("No accuracy-eligible coupled factorization",flush=True);return
    pp,table,ed,precision,h,row=min(cands,key=lambda x:x[-1]["estimated_score"])
    plan=sweep(table,precision,h)[0]
    if plan["tq"]<row["tq"]:
        row.update(plan);row["kind"]="rank";row["estimated_score"]=float(row["metrics"]["lambda_eff"])*row["tq"]
    emit(a.output/"selected.json",row)
    if row["estimated_score"]>=INCUMBENT:print("Not better than incumbent",flush=True);return
    dest=a.output/"candidate";dest.mkdir(exist_ok=False)
    np.savez(dest/"submission.npz",**pp,tree_edges=ed)
    cs=family(table,precision,row["j"],row["split"]) if row["kind"]=="rank" else build_angle_k_family(table,precision,row["j"])
    for k,c in enumerate(cs):c.to_file(dest/f"angle_k_{k}.kmb",format="kmb")
    receipt=verify(dest,salt="quantum-circuit-local-v1",shots_per_address=64)
    receipt["improvement"]=REF3/float(receipt["score"]);receipt["profile"]=a.profile
    emit(a.output/"native.json",receipt);assert receipt["status"]=="PASS"
if __name__=="__main__":main()

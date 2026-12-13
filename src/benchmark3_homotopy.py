"""Accuracy-first homotopy and exact integer-coordinate Givens descent.

The 20x compact24 target is excluded by a realignment rank bound. Instead
train continuously on the true packed ERI Gram before quantization, gradually
shrink dictionaries and explicitly optimize discrete Givens coordinates.
All final candidates must beat the current native incumbent and pass verifier.
"""
import argparse
from pathlib import Path
import sys
import numpy as np
from scipy.optimize import minimize
from src.benchmark3_refit import KEYS,REF3,features,pair_target,encode,decode,fit_block,refit,emit
from src.benchmark3_joint_opt import objective,unit,tree_cluster,fit_joint
from src.benchmark3_budget_first import word_loss_grad
from src.benchmark3_dictionary import physical_candidates
from src.benchmark3_rank_rom import sweep,family
from src.benchmark3_spectral import physical_shifts

INCUMBENT=2948182296.7436476

def exact_gain(D,V,K,ED,EV):
    """Squared residual decrease for X -> X+d*w^T, one candidate per column.

    V=Xw; K=||w||^2; E is the current Gram residual. ED=E D, EV=E V.
    """
    dd=np.sum(D*D,axis=0);vv=np.sum(V*V,axis=0);dv=np.sum(D*V,axis=0)
    return (4*np.sum(D*EV,axis=0)+2*K*np.sum(D*ED,axis=0)
            -2*dd*vv-2*dv*dv-4*K*dd*dv-K*K*dd*dd)

def discrete_coordinates(M,words,w,edges,brot,steps=6,shortlist=96):
    """Shortlist integer +/-1 changes by analytic angle gradient, then rank
    them by the exact rank-two Gram update, not the first-order prediction.
    Try simultaneous disjoint-row moves with exact objective acceptance.
    """
    q=words.copy();B,N1=q.shape;N=N1+1;mod=1<<brot
    for step in range(steps):
        u=decode(q,edges,brot);F=features(u);w=fit_block(F,M,w.shape[-1]);X=F@w
        E=M-X@X.T
        f,g=word_loss_grad(M,q,w,edges,brot)
        # Both directions are considered; curvature can change the best move.
        top=np.argsort(-np.abs(g).ravel(),kind="stable")[:min(shortlist,B*N1)]
        rr,cc=np.unravel_index(np.repeat(top,2),q.shape)
        move=np.tile(np.array([-1,1]),len(top))
        trial=q[rr].copy();trial[np.arange(len(rr)),cc]=(trial[np.arange(len(rr)),cc]+move)%mod
        D=features(decode(trial,edges,brot))-F[:,rr]
        V=X@w[rr].T;K=np.sum(w[rr]**2,axis=1)
        gains=exact_gain(D,V,K,E@D,E@V)
        chosen=[];used=set()
        for i in np.argsort(-gains,kind="stable"):
            if gains[i]<=1e-14:break
            if rr[i] not in used:chosen.append(i);used.add(rr[i])
        if not chosen:break
        best=f;bestq=None
        for count in sorted(set([1,min(4,len(chosen)),min(16,len(chosen)),len(chosen)])):
            a=q.copy();ix=chosen[:count]
            a[rr[ix],cc[ix]]=(a[rr[ix],cc[ix]]+move[ix])%mod
            v=decode(a,edges,brot)
            val=objective(np.r_[v.ravel(),w.ravel()],M,B,N,w.shape[-1])[0]
            if val<best-1e-13:best,bestq=val,a
        if bestq is None:break
        q=bestq
    u=decode(q,edges,brot);w=fit_block(features(u),M,w.shape[-1])
    return q,u,w

def lattice_sweep(H,u,w,s,ed,p,sweeps):
    R,B,N=u.shape;words=encode(u.reshape(-1,N),ed,p).reshape(R,B,N-1)
    u=decode(words.reshape(-1,N-1),ed,p).reshape(R,B,N)
    X=[features(a)@v for a,v in zip(u,w)]
    cross=[x@z for x,z in zip(X,s)]
    E=H.copy()
    for x in X:E-=x@x.T
    for k in range(sweeps):
        accepted=0
        for r in range(R):
            E+=X[r]@X[r].T
            q,v,z=discrete_coordinates(E,words[r],w[r],ed,p)
            x=features(v)@z
            if np.linalg.norm(E-x@x.T)<np.linalg.norm(E-X[r]@X[r].T):
                words[r],u[r],w[r],X[r]=q,v,z,x;accepted+=1
            E-=X[r]@X[r].T
        err=float(np.linalg.norm(E))
        print("lattice sweep",k+1,"residual",err,"accepted",accepted,flush=True)
        if err<.0197 or not accepted:break
    for r,x in enumerate(X):s[r]=np.linalg.lstsq(x,cross[r],rcond=1e-8)[0]
    return u,w,s,float(np.linalg.norm(E))

def continuous(M,u,w,iters,penalty=None,mu=0.):
    """Continuous true Gram optimization, with optional row-weight shrinkage."""
    B,N=u.shape;C=w.shape[-1]
    z=np.r_[u.ravel(),w.ravel()]
    def fun(z):
        f,g=objective(z,M,B,N,C)
        if mu:
            ww=z[B*N:].reshape(B,C)
            f+=mu*float(np.sum(penalty[:,None]*ww*ww))
            g[B*N:]+=(2*mu*penalty[:,None]*ww).ravel()
        return f,g
    sol=minimize(fun,z,jac=True,method="L-BFGS-B",
        options={"maxiter":iters,"maxls":25,"ftol":1e-13,"gtol":1e-9,"maxcor":15})
    a=unit(sol.x[:B*N].reshape(B,N));z=sol.x[B*N:].reshape(B,C)
    if not mu:z=fit_block(features(a),M,C)
    return a,z

def continuous_sweeps(H,U,W,sweeps,iters,prune=0,mu=0.):
    U=[a.copy() for a in U];W=[a.copy() for a in W]
    X=[features(a)@w for a,w in zip(U,W)]
    E=H.copy()
    for x in X:E-=x@x.T
    for k in range(sweeps):
        for r in range(len(U)):
            E+=X[r]@X[r].T
            penalty=np.zeros(len(U[r]))
            if prune and len(U[r])>prune:
                F=features(U[r]);G=F.T@F
                inv=np.linalg.pinv(G,rcond=1e-10)
                importance=np.sum(W[r]**2,axis=1)/np.maximum(np.diag(inv),1e-15)
                importance[np.diag(np.eye(len(G))-inv@G)>1e-8]=0.
                penalty[np.argsort(importance,kind="stable")[:len(U[r])-prune]]=1.
            a,z=continuous(E,U[r],W[r],iters,penalty,mu)
            x=features(a)@z
            if mu or np.linalg.norm(E-x@x.T)<np.linalg.norm(E-X[r]@X[r].T):
                U[r],W[r],X[r]=a,z,x
            E-=X[r]@X[r].T
        print("continuous sweep",k+1,"residual",float(np.linalg.norm(E)),"mu",mu,flush=True)
    return np.array(U),np.array(W),float(np.linalg.norm(E))

def remove_rows(u,w,B):
    """Greedy exact projection error deletion with refitting after each row."""
    u=u.copy();w=w.copy()
    Y=features(u)@w
    while len(u)>B:
        F=features(u)
        G=F.T@F;inv=np.linalg.pinv(G,rcond=1e-10)
        cost=np.sum(w*w,axis=1)/np.maximum(np.diag(inv),1e-15)
        cost[np.diag(np.eye(len(G))-inv@G)>1e-8]=0.
        i=int(np.argmin(cost))
        u=np.delete(u,i,axis=0)
        w=np.linalg.lstsq(features(u),Y,rcond=1e-9)[0]
    return u,w

def homotopy(H,u,w,target,steps):
    """Shrink a feasible continuous factorization before angle quantization."""
    for B in steps:
        if B<target:break
        # Penalize rows chosen for deletion while the other groups are still
        # free to absorb their contributions.
        for mu in (1e-4,1e-3,1e-2):
            u,w,err=continuous_sweeps(H,u,w,2,32,prune=B,mu=mu)
        uw=[remove_rows(a,z,B) for a,z in zip(u,w)]
        u,w=np.array([x[0] for x in uw]),np.array([x[1] for x in uw])
        u,w,err=continuous_sweeps(H,u,w,8,64)
        print("homotopy basis",B,"residual",err,flush=True)
        if B==target:return u,w,err
    return u,w,err

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--verifiers",type=Path,required=True)
    p.add_argument("--input",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--profile",choices=["exact10","exact10wide","homotopy59","homotopy55","homotopy47"],required=True)
    a=p.parse_args();sys.path.insert(0,str(a.verifiers))
    from dfthcsos.verify import load_inputs,verify
    from dfthcsos.example_submission.angle_k_reference_circuit import build_angle_k_family
    with np.load(a.input,allow_pickle=False) as z:
        params={k:np.array(z[k],dtype=np.float64) for k in KEYS}
        edges=np.array(z["tree_edges"]);words=np.array(z["angle_words"],dtype=np.int64)
    inp=load_inputs(params);n=inp.num_orbitals;R,B,C=inp.w.shape
    H=pair_target(inp);raw=unit(params["U"]);original=decode(words[n:],edges,12).reshape(R,B,n)
    rows=[];candidates=[];a.output.mkdir(parents=True,exist_ok=True)
    if a.profile.startswith("exact"):
        # Different tree topologies trade off quantization sensitivity.
        ed=tree_cluster(raw,np.linalg.norm(inp.w,axis=2)) if a.profile=="exact10" else edges
        p=10
        for Cnew in (48,32):
            u=decode(encode(raw.reshape(-1,n),ed,p),ed,p).reshape(R,B,n)
            u,w,s,err=refit(H,u,inp.w,inp.W,R,B,Cnew,3)
            u,w,s,err=fit_joint(H,u,w,s,ed,p,8,24)
            u,w,s,err=lattice_sweep(H,u,w,s,ed,p,10)
            row={"shape":list(w.shape),"brot":p,"phase":"exact_lattice","residual":err}
            rows.append(row);emit(a.output/"screen.json",rows)
            if err<=.02:
                for row,cand in physical_candidates(inp,params,u,w,s,ed,p,[0.,.001,.01]):
                    rows.append(row);emit(a.output/"screen.json",rows)
                    if cand is not None:candidates.append(cand)
    else:
        target=int(a.profile[-2:])
        # Original continuous orbital vectors; no repeated rounding in training.
        u=raw.copy();w=inp.w.copy()
        u,w,err=continuous_sweeps(H,u,w,4,64)
        steps=[k for k in (59,57,55,51,47) if k>=target]
        u,w,err=homotopy(H,u,w,target,steps)
        row={"shape":list(w.shape),"phase":"continuous_homotopy","residual":err}
        rows.append(row);emit(a.output/"screen.json",rows)
        if err<=.025:
            ed=tree_cluster(u,np.linalg.norm(w,axis=2))
            for p in (12,11,10):
                uu=decode(encode(u.reshape(-1,n),ed,p),ed,p).reshape(u.shape)
                X=[features(v)@z for v,z in zip(uu,w)]
                ss=physical_shifts(X,inp,original)
                uu,ww,ss,err=fit_joint(H,uu,w.copy(),ss,ed,p,6,24)
                uu,ww,ss,err=lattice_sweep(H,uu,ww,ss,ed,p,6)
                row={"shape":list(ww.shape),"brot":p,"phase":"quantized_homotopy","residual":err}
                rows.append(row);emit(a.output/"screen.json",rows)
                if err<=.02:
                    for row,cand in physical_candidates(inp,params,uu,ww,ss,ed,p,[0.,.001]):
                        rows.append(row);emit(a.output/"screen.json",rows)
                        if cand is not None:candidates.append(cand)
    if not candidates:print("No accuracy-eligible homotopy/lattice candidate",flush=True);return
    pp,table,ed,p,h,row=min(candidates,key=lambda x:x[-1]["estimated_score"])
    plan=sweep(table,p,h)[0]
    if plan["tq"]<row["tq"]:
        row.update(plan);row["kind"]="rank";row["estimated_score"]=float(row["metrics"]["lambda_eff"])*plan["tq"]
    emit(a.output/"selected.json",row)
    if row["estimated_score"]>=INCUMBENT:print("Not better than incumbent",flush=True);return
    dest=a.output/"candidate";dest.mkdir(exist_ok=False)
    np.savez(dest/"submission.npz",**pp,tree_edges=ed)
    cs=family(table,p,row["j"],row["split"]) if row["kind"]=="rank" else build_angle_k_family(table,p,row["j"])
    for k,c in enumerate(cs):c.to_file(dest/f"angle_k_{k}.kmb",format="kmb")
    receipt=verify(dest,salt="quantum-circuit-local-v1",shots_per_address=64)
    receipt["improvement"]=REF3/float(receipt["score"]);receipt["profile"]=a.profile
    emit(a.output/"native.json",receipt);assert receipt["status"]=="PASS"
if __name__=="__main__":main()

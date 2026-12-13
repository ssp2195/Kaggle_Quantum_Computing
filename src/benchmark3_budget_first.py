"""Budget-first DFTHC: adaptive global square-root rotation and lattice refit.

Train compact groups against a globally rotated spectral square root; the
rotation changes the factor basis, not the target Hamiltonian. Finish using
the actual full Gram residual and discrete Givens-word local search.
All final candidates use the unchanged native verifier.
"""
import argparse
import json
import math
from pathlib import Path
import sys
import numpy as np
from scipy.linalg import eigh
from scipy.optimize import minimize
from src.benchmark3_refit import (
    KEYS,REF3,features,pair_target,encode,decode,fit_block,refit,emit,
)
from src.benchmark3_joint_opt import objective,unit,tree_cluster,fit_joint
from src.benchmark3_spectral import groups,cp_objective,refine_gram,physical_shifts
from src.benchmark3_dictionary import omp,physical_candidates
from src.benchmark3_mixed_grid import forward,reverse,sweep_grid,compile_batch
from src.benchmark3_rank_rom import deltas,sweep,family

TARGET=REF3/20
INCUMBENT=2948182296.7436476
LAMBDA_DESIGN=49.7

def budget(R,B,C,brot,heuristic,lam=LAMBDA_DESIGN):
    """Conservative design budget for each batch size, not a global score bound."""
    n=(76+R*B-1).bit_length()
    h=heuristic(76,R,B,C,brot)
    result=[]
    for j in range(1,min(75,(128-2*n+1)//brot)+1):
        q=h["persistent_qubits"]+j*brot+max(h["temporary_qubits"],n-1)
        dense=2*(76+R*B-2)*math.ceil(75/j)
        free=TARGET/(lam*q)-h["toffoli"]
        result.append({"shape":[R,B,C],"brot":brot,"j":j,"lambda_design":lam,
                       "rank_cap":min(R*B,R*C),"heuristic_toffoli":h["toffoli"],
                       "total_qubits":q,"lookup_budget":free,"dense_lookup":dense,
                       "zero_lookup_score":lam*q*h["toffoli"],
                       "dense_score":lam*q*(h["toffoli"]+dense)})
    return result

def audit(heuristic,out):
    shapes=[(65,60,32,11),(32,32,12,11),(24,24,16,10),
            (24,15,16,9),(32,15,12,9),(32,16,12,9),
            (24,15,16,10),(48,15,8,9),(32,24,12,9)]
    rows=[]
    for R,B,C,p in shapes:
        opts=budget(R,B,C,p,heuristic)
        dense=min(opts,key=lambda x:x["dense_score"])
        zero=min(opts,key=lambda x:x["zero_lookup_score"])
        rows.append({"best_dense_batch":dense,"best_zero_lookup_batch":zero})
    feasible=[]
    for B in (7,8,11,12,15,16,23,24,31,32,47,48,59,60):
        for R in range(8,81):
            if R*B<290:continue
            for C in range(1,min(64,640//R)+1):
                if R*C<290:continue
                for p in (8,9,10,11,12):
                    opts=budget(R,B,C,p,heuristic)
                    if not opts:continue
                    best=min(opts,key=lambda x:x["dense_score"])
                    if best["lookup_budget"]>0:feasible.append(best)
    feasible.sort(key=lambda x:x["dense_score"])
    emit(out,{"target":TARGET,"assumed_lambda":LAMBDA_DESIGN,
              "necessary_rank":290,"comparisons":rows,"best_dense_designs":feasible[:40],
              "note":"Budgets assume ordinary selection workspace, not achievable chemistry. Rank is necessary only."})

def align_square_root(Y,X):
    """argmin_{Q^T Q=I} ||YQ-X||_F, including zero singular modes."""
    u,_,vh=np.linalg.svd(Y.T@X,full_matrices=False)
    return Y@(u@vh)

def fit_mode_group(Y,u,w,iters,alpha=0.):
    """Joint CP block optimization with smooth column-L1 penalty."""
    B,N=u.shape;C=w.shape[1]
    z=np.r_[u.ravel(),w.ravel()]
    def fun(z):
        f,g=cp_objective(z,Y,B,N,C)
        if alpha:
            w=z[B*N:].reshape(B,C)
            a=np.sqrt(w*w+1e-12)
            l=a.sum(axis=0)
            f+=alpha*float(l@l)
            g[B*N:]+= (2*alpha*w/a*l[None,:]).ravel()
        return f,g
    opt=minimize(fun,z,jac=True,method="L-BFGS-B",
                 options={"maxiter":iters,"maxls":20,"ftol":1e-11,"gtol":1e-8,"maxcor":10})
    return unit(opt.x[:B*N].reshape(B,N)),opt.x[B*N:].reshape(B,C)

def learn_groups(H,original,R,B,C,rounds,seed=13):
    """Rotate *all* spectral factors after each group-fit sweep.

    Unlike a fixed spectral partition, the Procrustes update allows mode
    information to move across groups and reallocate the shared dictionaries.
    """
    n=original.shape[-1]
    rank=min(R*B,R*C)
    e,v=eigh(H,subset_by_index=(len(H)-rank,len(H)-1),check_finite=False)
    Y=v[:,::-1]*np.sqrt(np.maximum(e[::-1],0))
    Y=np.pad(Y,((0,0),(0,R*C-rank)))
    D=original.reshape(-1,n)
    F=features(D)
    G=(D@D.T)**2
    u=[];w=[]
    for Z in groups(Y,n,R,C,"cluster"):
        idx=omp(G,F.T@Z,B)
        if len(idx)<B:
            extra=np.setdiff1d(np.arange(len(D)),idx)[:B-len(idx)]
            idx=np.r_[idx,extra]
        u.append(D[idx].copy())
        w.append(np.linalg.lstsq(F[:,idx],Z,rcond=1e-9)[0])
    u,w=np.array(u),np.array(w)
    del G,F
    best=(float("inf"),u.copy(),w.copy())
    for k in range(rounds):
        X=np.concatenate([features(v)@q for v,q in zip(u,w)],axis=1)
        Z=align_square_root(Y,X)
        before=float(np.linalg.norm(Z-X))
        for r in range(R):
            target=Z[:,r*C:(r+1)*C]
            u[r],w[r]=fit_mode_group(target,u[r],w[r],40 if k<3 else 70,
                                     alpha=0. if k<rounds-2 else 1e-6)
        X=np.concatenate([features(v)@q for v,q in zip(u,w)],axis=1)
        residual=float(np.linalg.norm(H-X@X.T))
        print(json.dumps({"global_rotation_sweep":k+1,"mode_error_before":before,
                          "mode_error_after":float(np.linalg.norm(Z-X)),"gram_residual":residual}),flush=True)
        if residual<best[0]:best=residual,u.copy(),w.copy()
    return best[1],best[2],best[0]

def word_loss_grad(M,words,w,edges,brot):
    B,K=words.shape;N=K+1;C=w.shape[1]
    theta=words*np.pi/(1<<(brot-1))
    u,h=forward(theta,edges)
    f,g=objective(np.r_[u.ravel(),w.ravel()],M,B,N,C)
    gt=reverse(g[:B*N].reshape(B,N),h,edges)
    return f,gt

def discrete_block(M,words,w,edges,brot,steps=3):
    """Integer-lattice trust-region steps, accepted only on true Gram loss."""
    words=words.copy();w=w.copy()
    mod=1<<brot
    for _ in range(steps):
        u=decode(words,edges,brot)
        w=fit_block(features(u),M,w.shape[-1])
        f,g=word_loss_grad(M,words,w,edges,brot)
        order=np.argsort(-np.abs(g).ravel(),kind="stable")
        best=f;best_words=None
        # Evaluate several joint step sizes and both directions for the
        # highest-gradient single coordinate (rounding curvature can dominate).
        for count in (1,4,16,64,256):
            if count>len(order):continue
            indices=order[:count]
            q=words.ravel().copy()
            q[indices]=(q[indices]-np.sign(g.ravel()[indices]).astype(np.int64))%mod
            q=q.reshape(words.shape)
            v=decode(q,edges,brot)
            value=objective(np.r_[v.ravel(),w.ravel()],M,len(v),v.shape[1],w.shape[1])[0]
            if value<best-1e-13:best,best_words=value,q.copy()
        if best_words is None:break
        words=best_words
    u=decode(words,edges,brot)
    w=fit_block(features(u),M,w.shape[-1])
    return words,u,w

def discrete_refit(H,u,w,s,edges,brot,sweeps):
    R,B,N=u.shape
    words=encode(u.reshape(-1,N),edges,brot).reshape(R,B,N-1)
    u=decode(words.reshape(-1,N-1),edges,brot).reshape(R,B,N)
    X=[features(v)@q for v,q in zip(u,w)]
    cross=[x@z for x,z in zip(X,s)]
    E=H.copy()
    for x in X:E-=x@x.T
    for k in range(sweeps):
        for r in range(R):
            E+=X[r]@X[r].T
            q,v,z=discrete_block(E,words[r],w[r],edges,brot,3)
            x=features(v)@z
            if np.linalg.norm(E-x@x.T)<np.linalg.norm(E-X[r]@X[r].T):
                words[r],u[r],w[r],X[r]=q,v,z,x
            E-=X[r]@X[r].T
        print(json.dumps({"discrete_sweep":k+1,"residual":float(np.linalg.norm(E))}),flush=True)
    for r,x in enumerate(X):
        s[r]=np.linalg.lstsq(x,cross[r],rcond=1e-8)[0]
    return u,w,s,float(np.linalg.norm(E))

def evaluate_candidates(inp,params,u,w,s,edges,p,rows,out,candidates):
    for row,candidate in physical_candidates(inp,params,u,w,s,edges,p,[0.,.001,.01]):
        rows.append(row);emit(out/"screen.json",rows)
        if candidate is not None:candidates.append(candidate)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--verifiers",type=Path,required=True)
    p.add_argument("--input",type=Path)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--profile",choices=["budget","compact24","compact32","compact48","bridge10","bridge9"],required=True)
    a=p.parse_args();sys.path.insert(0,str(a.verifiers))
    from dfthcsos.verify import load_inputs,heuristic_costs,verify
    from dfthcsos.example_submission.angle_k_reference_circuit import build_angle_k_family
    a.output.mkdir(parents=True,exist_ok=True)
    if a.profile=="budget":
        audit(heuristic_costs,a.output/"budget.json");return
    with np.load(a.input,allow_pickle=False) as z:
        params={k:np.array(z[k],dtype=np.float64) for k in KEYS}
        edges=np.array(z["tree_edges"]);words=np.array(z["angle_words"],dtype=np.int64)
    inp=load_inputs(params);n=inp.num_orbitals;r,b,c=inp.w.shape
    H=pair_target(inp);original=decode(words[n:],edges,12).reshape(r,b,n)
    rows=[];candidates=[]
    if a.profile.startswith("compact"):
        R,B,C={"compact24":(24,15,16),"compact32":(32,15,12),"compact48":(48,15,8)}[a.profile]
        u,w,res=learn_groups(H,original,R,B,C,8)
        rows.append({"shape":[R,B,C],"phase":"global_rotation","residual":res})
        emit(a.output/"screen.json",rows)
        ed=tree_cluster(u,np.linalg.norm(w,axis=2))
        # First recover the true Gram at higher precision, then descend only
        # from a usable factorization. This avoids hard low-bit constraints
        # destroying the initial optimization.
        for precision in (12,11,10,9):
            uu=decode(encode(u.reshape(-1,n),ed,precision),ed,precision).reshape(R,B,n)
            ww,X,res=refine_gram(H,uu,w.copy(),4)
            ss=physical_shifts(X,inp,original)
            uu,ww,ss,res=fit_joint(H,uu,ww,ss,ed,precision,6,24)
            uu,ww,ss,res=discrete_refit(H,uu,ww,ss,ed,precision,2)
            row={"shape":[R,B,C],"phase":"compact_refit","brot":precision,"residual":res}
            rows.append(row);emit(a.output/"screen.json",rows)
            u,w=uu,ww
            if res<=.02:
                evaluate_candidates(inp,params,uu,ww,ss,ed,precision,rows,a.output,candidates)
            elif precision==12:
                # A clearly infeasible continuous shape is not worth an
                # expensive lower-precision run; record rather than overclaim.
                break
    else:
        precision=10 if a.profile=="bridge10" else 9
        raw=unit(params["U"])
        ed=tree_cluster(raw,np.linalg.norm(inp.w,axis=2))
        for C in (48,32,24):
            uu=decode(encode(raw.reshape(-1,n),ed,precision),ed,precision).reshape(r,b,n)
            u,w,s,res=refit(H,uu,inp.w,inp.W,r,b,C,3)
            u,w,s,res=fit_joint(H,u,w,s,ed,precision,6,18)
            u,w,s,res=discrete_refit(H,u,w,s,ed,precision,4)
            row={"shape":[r,b,C],"phase":"integer_lattice_refit","brot":precision,"residual":res}
            rows.append(row);emit(a.output/"screen.json",rows)
            if res<=.02:evaluate_candidates(inp,params,u,w,s,ed,precision,rows,a.output,candidates)
    if not candidates:
        print("No accuracy-eligible budget-first candidate",flush=True);return
    # Evaluate alternative exact lookup compilers, including the reference.
    finalists=[]
    for pp,table,ed,precision,h,row in sorted(candidates,key=lambda x:x[-1]["estimated_score"])[:3]:
        row=dict(row);kind="unary";plan=None
        rank=sweep(table,precision,h)[0]
        if rank["tq"]<row["tq"]:row.update(rank);kind="rank";plan=None
        mixed,parts=sweep_grid(table,precision,h,3)
        if mixed["tq"]<row["tq"]:row.update(mixed);kind="mixed";plan=parts
        row["kind"]=kind;row["estimated_score"]=float(row["metrics"]["lambda_eff"])*row["tq"]
        finalists.append((row["estimated_score"],pp,table,ed,precision,row,plan))
    _,pp,table,ed,precision,row,plan=min(finalists,key=lambda x:x[0])
    emit(a.output/"selected.json",row)
    if row["estimated_score"]>=INCUMBENT:
        print("Not better than verified incumbent",flush=True);return
    dest=a.output/"candidate";dest.mkdir(exist_ok=False)
    np.savez(dest/"submission.npz",**pp,tree_edges=ed)
    if row["kind"]=="rank":cs=family(table,precision,row["j"],row["split"])
    elif row["kind"]=="mixed":cs=[compile_batch(d,precision,q) for d,q in zip(deltas(table,row["j"]),plan)]
    else:cs=build_angle_k_family(table,precision,row["j"])
    for k,cc in enumerate(cs):cc.to_file(dest/f"angle_k_{k}.kmb",format="kmb")
    receipt=verify(dest,salt="quantum-circuit-local-v1",shots_per_address=64)
    receipt["improvement"]=REF3/float(receipt["score"]);receipt["profile"]=a.profile
    emit(a.output/"native.json",receipt)
    assert receipt["status"]=="PASS"
if __name__=="__main__":main()

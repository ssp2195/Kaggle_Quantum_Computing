"""Optimize physical SOS offsets with a convex objective, not the verifier.
The fixed symmetry shifts remain unchanged. Reconstruct one-body eigenvectors
after optimizing the native W offsets. All results use original accuracy gates.
"""
import argparse
from pathlib import Path
import sys
import numpy as np
from scipy.optimize import minimize,brentq
from src.benchmark3_refit import (
    KEYS,REF3,pair_target,encode,decode,refit,rotate_params,unary_plan,emit,
)
from src.benchmark3_rank_rom import compress_c,family,sweep

def gap_objective(s,h0,X,sumw,l1w,alpha):
    """Gap minus constant plus alpha times LCU norm, and subgradient."""
    h=h0-(s@X).reshape(h0.shape)
    e,v=np.linalg.eigh(h)
    neg=v[:,e<0]
    P=neg@neg.T
    gap=float(-2*np.minimum(e,0).sum()+.5*(s@s))
    g=s+2*(X@P.ravel())
    if alpha:
        a=s+sumw
        lam=float(abs(e).sum()+.25*np.sum((l1w+abs(a))**2))
        sign=(v*np.sign(e))@v.T
        gl=-(X@sign.ravel())+.5*(l1w+abs(a))*np.sign(a)
        gap+=alpha*lam;g+=alpha*gl
    return gap,g

def optimize_offsets(inp,u,w,s,alpha):
    from dfthcsos.scoreinfra.dfthc_math import reconstruct_x,build_h1_prime
    x=reconstruct_x(u,w).reshape(-1,inp.num_orbitals**2)
    tei=np.asarray(inp.ref["tei"])
    h1=np.asarray(inp.ref["oei"],dtype=float)-.5*np.einsum("prrq->pq",tei,dtype=np.float64)
    h0=build_h1_prime(h1,inp.S,inp.beta_1,inp.ref["electrons"],
                      np.zeros_like(s),x.reshape(*s.shape,inp.num_orbitals,inp.num_orbitals))
    start=s.ravel().copy()
    sumw=w.sum(axis=1).ravel()
    l1w=abs(w).sum(axis=1).ravel()
    args=(h0,x,sumw,l1w,alpha)
    sol=minimize(gap_objective,start,args=args,jac=True,method="L-BFGS-B",
                 options={"maxiter":400,"maxls":30,"ftol":1e-13,"gtol":1e-8,"maxcor":20})
    constant=inp.energy_upper-inp.ref["ecore"]+inp.ref["electrons"]*inp.beta_1
    def gap(z): return gap_objective(z,h0,x,sumw,l1w,0)[0]+constant
    z=sol.x
    target=3.965477244291833
    # Stay at a physically valid gap (baseline value if attainable), not at a
    # scoring singularity. Convexity allows interpolation with the starting
    # offsets; extrapolation along a fixed unit direction is only used if both
    # endpoints are below the verifier's physical gap floor.
    if gap(z)<target:
        direction=start-z
        if np.linalg.norm(direction)<1e-12: direction=np.ones_like(z)/np.sqrt(len(z))
        t=1.
        while gap(z+t*direction)<target and t<1024: t*=2
        if gap(z+t*direction)>=target:
            t=brentq(lambda q:gap(z+q*direction)-target,0,t,xtol=1e-12)
            z=z+t*direction
    h=h0-(z@x).reshape(h0.shape)
    ev,V=np.linalg.eigh(h)
    return z.reshape(s.shape),V.T,{"gap_before":gap(start),"gap_after":gap(z),"alpha":alpha,
                               "optimizer_iterations":int(sol.nit),"optimizer_success":bool(sol.success)}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--verifiers",type=Path,required=True)
    p.add_argument("--input",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--profile",choices=["shift40","shift32","shift24"],required=True)
    a=p.parse_args()
    sys.path.insert(0,str(a.verifiers))
    from dfthcsos.verify import load_inputs,evaluate_words,heuristic_costs,passes_accuracy,verify,native_inputs
    from dfthcsos.example_submission.angle_k_reference_circuit import build_angle_k_family
    with np.load(a.input,allow_pickle=False) as z:
        params={k:np.array(z[k],dtype=np.float64) for k in KEYS}
        edges=np.array(z["tree_edges"]);words=np.array(z["angle_words"],dtype=np.int64)
    inp=load_inputs(params);n=inp.num_orbitals;r,b,c=inp.w.shape
    u=decode(words[n:],edges,12).reshape(r,b,n)
    C=int(a.profile[-2:])
    if C==40:
        pp=rotate_params(compress_c(params,C),2)
        w,s,_,_=native_inputs(pp)
    else:
        u,w,s,residual=refit(pair_target(inp),u,inp.w,inp.W,r,b,C,5)
        pp={**params,"U":u,"W":w,"H2_I":s+w.sum(axis=1)}
    tw=encode(u.reshape(-1,n),edges,12)
    u=decode(tw,edges,12).reshape(r,b,n)
    results=[];candidates=[]
    a.output.mkdir(parents=True,exist_ok=True)
    for alpha in [0.,0.001,0.01,0.05]:
        q,V,diag=optimize_offsets(inp,u,w,s,alpha)
        p2={**pp,"U":u,"W":w,"H2_I":q+w.sum(axis=1)}
        p2=rotate_params(p2,2)
        table=np.vstack((encode(V,edges,12),tw))
        metrics=evaluate_words(load_inputs(p2),table,edges,12)
        row={"shape":[r,b,C],"brot":12,**diag,"metrics":metrics,"accuracy_pass":bool(passes_accuracy(metrics))}
        if row["accuracy_pass"]:
            h=heuristic_costs(n,r,b,C,12)
            plan=unary_plan(table,12,h);row.update(plan)
            row["estimated_score"]=float(metrics["lambda_eff"])*plan["tq"]
            candidates.append((row["estimated_score"],p2,table,h,row))
        results.append(row);emit(a.output/"screen.json",results)
    if not candidates: return
    _,pp,table,h,row=min(candidates,key=lambda x:x[0])
    plan=sweep(table,12,h)[0]
    if plan["tq"]<row["tq"]:
        row.update(plan);row["kind"]="rank";row["estimated_score"]=float(row["metrics"]["lambda_eff"])*row["tq"]
    emit(a.output/"selected.json",row)
    if row["estimated_score"]>=3234810642.2697353: return
    dest=a.output/"candidate";dest.mkdir(exist_ok=False)
    np.savez(dest/"submission.npz",**pp,tree_edges=edges)
    cs=(family(table,12,row["j"],row["split"]) if row["kind"]=="rank" else build_angle_k_family(table,12,row["j"]))
    for k,cc in enumerate(cs): cc.to_file(dest/f"angle_k_{k}.kmb",format="kmb")
    receipt=verify(dest,salt="quantum-circuit-local-v1",shots_per_address=64)
    receipt["improvement"]=REF3/float(receipt["score"]);receipt["profile"]=a.profile
    emit(a.output/"native.json",receipt)
    assert receipt["status"]=="PASS"
if __name__=="__main__": main()

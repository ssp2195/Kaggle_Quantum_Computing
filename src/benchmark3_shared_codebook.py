"""Shared orbital prototypes with exact XOR residual ANGLE synthesis.

B is padded to 64, so after subtracting the one-body offset the address
splits into a group and a basis index. A prototype table ignores some group
bits. A residual table corrects it exactly; both use clean unary tries.
Shared-vector fitting freezes selected orbital rows to identical prototypes
and optimizes the remaining vectors and weights against the true ERI Gram.
"""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
from scipy.optimize import linear_sum_assignment,minimize
from src.benchmark3_refit import KEYS,REF3,pair_target,features,encode,decode,fit_block,refit,emit
from src.benchmark3_joint_opt import objective,unit,tree_cluster,fit_joint
from src.benchmark3_dictionary import physical_candidates
from src.benchmark3_rank_rom import deltas,bits
from src.benchmark3_sparse_pairs import trie_plan,trie_cost,packed_rows

INCUMBENT=2948182296.7436476

def padded_groups(u,w,s,B=64):
    r,b,n=u.shape
    if b>B:raise ValueError("basis too large")
    a=np.zeros((r,B,n));a[:,:b]=u;a[:,b:,0]=1
    z=np.zeros((r,B,w.shape[-1]));z[:,:b]=w
    return a,z,s.copy()

def align_groups(u,w,s,cluster):
    """Greedily cluster whole groups by optimal weighted orbital matching."""
    r,b,n=u.shape
    norm=np.linalg.norm(w,axis=2)
    # Cache assignment costs and permutations; order every cluster around an anchor.
    cache={}
    def matching(i,j):
        key=(i,j)
        if key not in cache:
            overlap=(u[i]@u[j].T)**2
            # Favor matching physically important rows but permit padded rows to match.
            val=(1-overlap)*(norm[i,:,None]+norm[j,None,:]+1e-9)
            ii,jj=linear_sum_assignment(val)
            p=jj[np.argsort(ii)]
            cache[key]=(float(val[ii,jj].sum()),p)
        return cache[key]
    remaining=list(range(r));U=[];W=[];S=[];P=[];ids=[]
    while remaining:
        anchor=remaining[0]
        order=[anchor]+sorted(remaining[1:],key=lambda j:matching(anchor,j)[0])[:cluster-1]
        for j in order:
            p=np.arange(b) if j==anchor else matching(anchor,j)[1]
            v=u[j,p].copy()
            signs=np.where(np.sum(v*u[anchor],axis=1)<0,-1.,1.)
            v*=signs[:,None]
            U.append(v);W.append(w[j,p]);S.append(s[j]);P.append(u[anchor].copy());ids.append(j)
        selected=set(order);remaining=[j for j in remaining if j not in selected]
    return np.array(U),np.array(W),np.array(S),np.array(P),ids

def bit_majority(values,width):
    m=len(values)
    out=0
    for b in range(width):
        if 2*sum((v>>b)&1 for v in values)>m:out|=1<<b
    return out

def select_template(rows,n,offset,bbits,gignore,width,mode):
    """Address after cyclic offset: low bbits are basis; middle gignore ignored."""
    N=1<<n;mask=N-1
    kept=list(range(bbits))+list(range(bbits+gignore,n))
    M=1<<len(kept)
    def compress(x):
        return sum(((x>>p)&1)<<k for k,p in enumerate(kept))
    groups=[[] for _ in range(M)]
    for a,v in enumerate(rows):
        if a>=offset:groups[compress((a-offset)&mask)].append(v)
    if mode=="majority":
        template=[bit_majority(x,width) if x else 0 for x in groups]
    else:
        from collections import Counter
        template=[Counter(x).most_common(1)[0][0] if x else 0 for x in groups]
    residual=[0]*N
    for a,v in enumerate(rows):
        i=(a-offset)&mask
        residual[i]=v^template[compress(i)]
    # Invalid addresses need not be loaded; make the extension identity if possible.
    return kept,trie_plan(template,len(kept)),trie_plan(residual,n)

def add_cost(n,k):
    return sum(max(0,i-j-1) for j in range(n) if (k>>j)&1 for i in range(j+1,n))

def choose_plan(rows,n,offset,width):
    node=trie_plan(rows,n)
    best=(trie_cost(node),"plain",None,node,None)
    for ignore in range(1,min(5,n-6)+1):
        for mode in ("majority","mode"):
            keep,proto,res=select_template(rows,n,offset,6,ignore,width,mode)
            t=trie_cost(proto)+trie_cost(res)+add_cost(n,offset)+add_cost(n,(-offset)%(1<<n))
            if t<best[0]:best=(t,"shared",keep,proto,res)
    return best

def compile_batch(delta,brot,plan,offset):
    import kickmix as km
    n=(len(delta)-1).bit_length();j=delta.shape[1]
    b=km.CircuitBuilder()
    addr=b.create_quantum_register(n,"selection")
    out=[q for k in range(j) for q in b.create_quantum_register(brot,f"word_{k}")]
    scratch=list(b.alloc_qubits(n-1))
    def fan(ctrl,m):
        for i in bits(m):
            if ctrl is None:b.x(out[i])
            else:b.cx(ctrl,out[i])
    def walk(node,qs,ctrl,level):
        if node is None:return
        m,l,r=node;fan(ctrl,m)
        if l is None and r is None:return
        q=qs[level]
        if ctrl is None:
            if l is not None:b.x(q);walk(l,qs,q,level-1);b.x(q)
            if r is not None:walk(r,qs,q,level-1)
            return
        t=scratch[len(qs)-2-level]
        if l is not None:
            b.x(q);b.init_and(ctrl,q,t);b.x(q)
            walk(l,qs,t,level-1)
            if r is not None:
                b.cx(ctrl,t);walk(r,qs,t,level-1);b.del_and(ctrl,q,t)
            else:b.x(q);b.del_and(ctrl,q,t);b.x(q)
        elif r is not None:
            b.init_and(ctrl,q,t);walk(r,qs,t,level-1);b.del_and(ctrl,q,t)
    def mcx(controls,target):
        if not controls:b.x(target);return
        ctrl=controls[0];history=[]
        for i,q in enumerate(controls[1:]):
            t=scratch[i];b.init_and(ctrl,q,t);history.append((ctrl,q,t));ctrl=t
        b.cx(ctrl,target)
        for x,y,t in reversed(history):b.del_and(x,y,t)
    def add_const(k):
        for j0 in bits(k):
            for i in range(n-1,j0,-1):
                mcx(addr[j0:i],addr[i])
            b.x(addr[j0])
    t,kind,keep,proto,res=plan
    if kind=="plain":walk(proto,addr,None,n-1)
    else:
        add_const((-offset)%(1<<n))
        qs=[addr[k] for k in keep]
        walk(proto,qs,None,len(qs)-1)
        walk(res,addr,None,n-1)
        add_const(offset)
    c=b.finish_circuit()
    assert c.num_qubits<=128
    assert c.operation_statistics().num_toffoli_like==t,(kind,c.operation_statistics().num_toffoli_like,t)
    return c

def lookup_plan(words,brot,h,offset):
    n=(len(words)-1).bit_length()
    cand=[]
    for j in range(1,min(75,(128-2*n+1)//brot)+1):
        ds=deltas(words,j)
        t=2*sum(trie_cost(trie_plan(packed_rows(d,brot),n)) for d in ds)
        q=h["persistent_qubits"]+j*brot+max(h["temporary_qubits"],n-1)
        cand.append((q*(t+h["toffoli"]),j,q))
    best=None
    for _,j,q in sorted(cand)[:3]:
        ps=[choose_plan(packed_rows(d,brot),n,offset,j*brot) for d in deltas(words,j)]
        t=2*sum(x[0] for x in ps)
        row={"j":j,"angles_toffoli":t,"total_toffoli":t+h["toffoli"],"total_qubits":q,
             "tq":q*(t+h["toffoli"]),"shared_batches":sum(x[1]=="shared" for x in ps)}
        if best is None or row["tq"]<best[0]["tq"]:best=row,ps
    return best

def constrained_block(M,u,w,fixed,proto,iters):
    b,n=u.shape;c=w.shape[-1]
    u=u.copy();u[fixed]=proto[fixed]
    free=np.flatnonzero(~fixed)
    z=np.r_[u[free].ravel(),w.ravel()]
    def fun(z):
        a=u.copy();a[free]=z[:len(free)*n].reshape(-1,n)
        full=np.r_[a.ravel(),z[len(free)*n:]]
        f,g=objective(full,M,b,n,c)
        return f,np.r_[g[:b*n].reshape(b,n)[free].ravel(),g[b*n:]]
    sol=minimize(fun,z,jac=True,method="L-BFGS-B",options={"maxiter":iters,"maxls":15,"ftol":1e-11,"gtol":1e-8})
    a=u.copy();a[free]=unit(sol.x[:len(free)*n].reshape(-1,n))
    return a,sol.x[len(free)*n:].reshape(b,c)

def tie_round(H,u,w,s,proto,fixed,ed,brot,rounds):
    X=[features(a)@z for a,z in zip(u,w)]
    cross=[x@q for x,q in zip(X,s)]
    E=H.copy()
    for x in X:E-=x@x.T
    for k in range(rounds):
        for i in range(len(u)):
            E+=X[i]@X[i].T
            v,ww=constrained_block(E,u[i],w[i],fixed[i],proto[i],12)
            v=decode(encode(v,ed,brot),ed,brot)
            v[fixed[i]]=proto[i,fixed[i]]
            f=features(v);ww=fit_block(f,E,w.shape[-1]);x=f@ww
            # First tie is mandatory; subsequent steps only improve true residual.
            if k==0 or np.linalg.norm(E-x@x.T)<np.linalg.norm(E-X[i]@X[i].T):
                u[i],w[i],X[i]=v,ww,x
            E-=X[i]@X[i].T
        print(json.dumps({"tied_sweep":k+1,"residual":float(np.linalg.norm(E))}),flush=True)
    for i,x in enumerate(X):
        s[i]=np.linalg.lstsq(x,cross[i],rcond=1e-8)[0]
    return u,w,s,float(np.linalg.norm(E))

def choose_ties(u,w,proto,frac):
    # Difference in rank-one projectors times the coefficient norm.
    err=np.sqrt(np.maximum(0,2-2*np.sum(u*proto,axis=2)**2))*np.linalg.norm(w,axis=2)
    count=int(round(frac*err.size))
    fixed=np.zeros(err.size,dtype=bool)
    if count:fixed[np.argsort(err.ravel(),kind="stable")[:count]]=True
    return fixed.reshape(err.shape)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--verifiers",type=Path,required=True)
    p.add_argument("--input",type=Path)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--profile",choices=["smoke","exact","tie4","tie8","tie11"],required=True)
    a=p.parse_args();sys.path.insert(0,str(a.verifiers))
    if a.profile=="smoke":
        from dfthcsos.scoreinfra.circuits import recover_words_from_circuits
        rng=np.random.default_rng(24)
        for count in (153,272,532):
            n=(count-1).bit_length();off=13
            template=rng.integers(0,64,(64,7),dtype=np.int64)
            table=template[(np.arange(count)-off)%64].copy()
            table[:off]=rng.integers(0,64,(off,7))
            table[off+3,2]^=3
            for j in (2,3):
                ds=deltas(table,j);ps=[choose_plan(packed_rows(d,6),n,off,j*6) for d in ds]
                cs=[compile_batch(d,6,q,off) for d,q in zip(ds,ps)]
                got,_,t=recover_words_from_circuits(cs,num_vectors=count,num_angles=7,shots_per_address=64,seed=8)
                np.testing.assert_array_equal(got,table)
                assert t==2*sum(q[0] for q in ps)
        print("Shared prototype native exact smoke PASS");return
    from dfthcsos.verify import load_inputs,verify,evaluate_words,passes_accuracy,heuristic_costs
    from dfthcsos.scoreinfra.dfthc_math import reconstruct_x
    from src.benchmark3_shift_opt import optimize_offsets
    from src.benchmark3_refit import rotate_params
    with np.load(a.input,allow_pickle=False) as f:
        params={k:np.array(f[k],dtype=np.float64) for k in KEYS}
        edges=np.array(f["tree_edges"]);words=np.array(f["angle_words"],dtype=np.int64)
    inp=load_inputs(params);n=inp.num_orbitals;r,b,c=inp.w.shape
    H=pair_target(inp);a.output.mkdir(parents=True,exist_ok=True)
    results=[];candidates=[]
    if a.profile=="tie11":
        ed=tree_cluster(unit(params["U"]),np.linalg.norm(inp.w,axis=2))
        precision=11
        u=decode(encode(unit(params["U"]).reshape(-1,n),ed,precision),ed,precision).reshape(r,b,n)
        u,w,s,res=refit(H,u,inp.w,inp.W,r,b,32,2)
        u,w,s,res=fit_joint(H,u,w,s,ed,precision,3,10)
    else:
        ed=edges;precision=12
        u=decode(words[n:],ed,12).reshape(r,b,n)
        if a.profile=="exact":w=inp.w.copy();s=inp.W.copy()
        else:
            u,w,s,res=refit(H,u,inp.w,inp.W,r,b,32,5)
            u,w,s,res=fit_joint(H,u,w,s,ed,precision,2,12)
    u,w,s=padded_groups(u,w,s)
    group=8 if a.profile=="tie8" else 4
    u,w,s,proto,ids=align_groups(u,w,s,group)
    # Quantize prototype once so that frozen rows have identical words.
    proto=decode(encode(proto.reshape(-1,n),ed,precision),ed,precision).reshape(u.shape)
    u=decode(encode(u.reshape(-1,n),ed,precision),ed,precision).reshape(u.shape)
    configs=[0.] if a.profile=="exact" else [0.,.10,.20,.35,.50,.70,.90]
    for frac in configs:
        fixed=choose_ties(u,w,proto,frac)
        if frac:
            uu,ww,ss,res=tie_round(H,u.copy(),w.copy(),s.copy(),proto,fixed,ed,precision,3)
        else:
            uu,ww,ss=u.copy(),w.copy(),s.copy()
            E=H.copy()
            for v,z in zip(uu,ww):
                x=features(v)@z;E-=x@x.T
            res=float(np.linalg.norm(E))
        row={"shape":list(ww.shape),"tied_fraction":float(fixed.mean()),"residual":res,"brot":precision}
        results.append(row);emit(a.output/"screen.json",results)
        if res>.02:continue
        q,V,diag=optimize_offsets(inp,uu,ww,ss,0.)
        pp=rotate_params({**params,"U":uu,"W":ww,"H2_I":q+ww.sum(axis=1)},2)
        tw=encode(uu.reshape(-1,n),ed,precision)
        table=np.vstack((encode(V,ed,precision),tw))
        met=evaluate_words(load_inputs(pp),table,ed,precision)
        rr={**row,**diag,"metrics":met,"accuracy_pass":bool(passes_accuracy(met))}
        if rr["accuracy_pass"]:
            h=heuristic_costs(n,*ww.shape,precision)
            plan,ps=lookup_plan(table,precision,h,n)
            rr.update(plan);rr["estimated_score"]=float(met["lambda_eff"])*plan["tq"]
            candidates.append((rr["estimated_score"],pp,table,rr,ps))
            # Continue from the last accuracy-passing tied solution.
            u,w,s=uu,ww,ss
        results.append(rr);emit(a.output/"screen.json",results)
    if not candidates:print("No accuracy-eligible shared orbital codebook",flush=True);return
    _,pp,table,row,ps=min(candidates,key=lambda x:x[0]);emit(a.output/"selected.json",row)
    dest=a.output/"candidate";dest.mkdir(exist_ok=False)
    np.savez(dest/"submission.npz",**pp,tree_edges=ed)
    for k,(d,plan) in enumerate(zip(deltas(table,row["j"]),ps)):
        compile_batch(d,precision,plan,n).to_file(dest/f"angle_k_{k}.kmb",format="kmb")
    receipt=verify(dest,salt="quantum-circuit-local-v1",shots_per_address=64)
    receipt["improvement"]=REF3/float(receipt["score"]);receipt["profile"]=a.profile
    emit(a.output/"native.json",receipt);assert receipt["status"]=="PASS"
if __name__=="__main__":main()

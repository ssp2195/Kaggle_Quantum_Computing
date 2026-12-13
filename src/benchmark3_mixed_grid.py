"""Mixed-grid Givens factorization with sparse fine-angle corrections.

Learn a factorization whose angles mostly lie on a two-to-four-bit grid.
Optimize the remaining continuous angles and weights analytically, quantize,
and re-fit the PSD blocks. Compile coarse and fine bitplanes separately
using exact pruned tries or clean SELECT-SWAP, with actual workspace charged.
"""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
from scipy.optimize import minimize
from src.benchmark3_refit import KEYS,REF3,pair_target,features,encode,decode,fit_block,refit,emit,rotate_params
from src.benchmark3_joint_opt import objective,unit,tree_cluster,fit_joint
from src.benchmark3_shift_opt import optimize_offsets
from src.benchmark3_rank_rom import deltas,bits
from src.benchmark3_sparse_pairs import trie_plan,trie_cost,packed_rows

def forward(theta,edges):
    u=np.zeros((len(theta),len(edges)+1));u[:,0]=1.
    hist=[]
    for k,(p,c) in enumerate(edges):
        a,b=u[:,p].copy(),u[:,c].copy()
        co,si=np.cos(theta[:,k]),np.sin(theta[:,k])
        x,y=co*a-si*b,si*a+co*b
        u[:,p],u[:,c]=x,y
        hist.append((co,si,x,y,a*a+b*b))
    return u,hist

def reverse(gu,hist,edges):
    g=gu.copy();gt=np.empty((len(g),len(edges)))
    for k in reversed(range(len(edges))):
        p,c=edges[k];co,si,x,y,_=hist[k]
        a,b=g[:,p].copy(),g[:,c].copy()
        gt[:,k]=-a*y+b*x
        g[:,p],g[:,c]=co*a+si*b,-si*a+co*b
    return gt

def grid_masks(words,edges,w,brot,coarse,frac,block=8):
    scale=1<<(brot-coarse)
    rounded=((words+scale//2)//scale*scale)%(1<<brot)
    diff=((rounded-words+(1<<(brot-1)))%(1<<brot))-(1<<(brot-1))
    weight=np.linalg.norm(w,axis=2)
    n=len(edges)+1
    score=[]
    for row in words.reshape(-1,len(edges)):
        _,h=forward(row[None,:]*np.pi/(1<<(brot-1)),edges)
        score.append(np.array([q[-1][0] for q in h]))
    score=np.array(score).reshape(words.shape)
    score=score*np.sin(diff*np.pi/(1<<brot))**2*weight[:,:,None]**2
    # Prefer whole contiguous blocks, so fine-plane lookup can skip complete rows.
    keys=[]
    for i in range(words.shape[0]):
        for j in range(words.shape[1]):
            for k in range(0,words.shape[2],block):
                z=score[i,j,k:k+block]
                keys.append((float(z.sum())/len(z),i,j,k))
    keys.sort()
    fixed=np.zeros(words.shape,dtype=bool)
    count=int(frac*words.size)
    for _,i,j,k in keys:
        if fixed.sum()>=count:break
        fixed[i,j,k:k+block]=True
    return fixed,rounded

def angular_block(M,words,w,fixed,rounded,edges,brot,iters):
    B,K=words.shape;N=K+1;C=w.shape[1]
    theta=words.astype(float)*np.pi/(1<<(brot-1))
    theta[fixed]=rounded[fixed]*np.pi/(1<<(brot-1))
    free=~fixed;k=int(free.sum())
    z=np.r_[theta[free],w.ravel()]
    def fun(z):
        a=theta.copy();a[free]=z[:k]
        u,h=forward(a,edges)
        f,g=objective(np.r_[u.ravel(),z[k:]],M,B,N,C)
        gt=reverse(g[:B*N].reshape(B,N),h,edges)
        return f,np.r_[gt[free],g[B*N:]]
    sol=minimize(fun,z,jac=True,method="L-BFGS-B",options={"maxiter":iters,"maxls":18,"ftol":1e-11,"gtol":1e-8,"maxcor":10})
    theta[free]=sol.x[:k]
    out=np.rint(theta*(1<<(brot-1))/np.pi).astype(np.int64)%(1<<brot)
    out[fixed]=rounded[fixed]
    return out

def fit_grid(H,words,w,s,edges,brot,fixed,rounded,sweeps):
    u=decode(words.reshape(-1,len(edges)),edges,brot).reshape(*words.shape[:2],len(edges)+1)
    X=[features(v)@q for v,q in zip(u,w)]
    cross=[x@z for x,z in zip(X,s)]
    E=H.copy()
    for x in X:E-=x@x.T
    for k in range(sweeps):
        for i in range(len(words)):
            E+=X[i]@X[i].T
            ww=angular_block(E,words[i],w[i],fixed[i],rounded[i],edges,brot,24)
            v=decode(ww,edges,brot)
            f=features(v);z=fit_block(f,E,w.shape[-1]);x=f@z
            if k==0 or np.linalg.norm(E-x@x.T)<np.linalg.norm(E-X[i]@X[i].T):
                words[i],u[i],w[i],X[i]=ww,v,z,x
            E-=X[i]@X[i].T
        print(json.dumps({"grid_sweep":k+1,"residual":float(np.linalg.norm(E))}),flush=True)
    for i,x in enumerate(X):s[i]=np.linalg.lstsq(x,cross[i],rcond=1e-8)[0]
    return words,u,w,s,float(np.linalg.norm(E))

def make_part(rows,n,active,available):
    """Exact select-swap plan for one set of output bitplanes."""
    if not active:return (0,0,(),None)
    compact=[sum(((v>>b)&1)<<k for k,b in enumerate(active)) for v in rows]
    width=len(active)
    best=(trie_cost(trie_plan(compact,n)),0,tuple(active),trie_plan(compact,n))
    for low in range(1,min(5,n-1)+1):
        K=1<<low
        if K*width>available:continue
        pack=[]
        for i in range(0,len(compact),K):
            pack.append(sum(v<<(width*k) for k,v in enumerate(compact[i:i+K])))
        t=trie_plan(pack,n-low)
        cost=2*trie_cost(t)+2*(K-1)*width
        if cost<best[0]:best=(cost,low,tuple(active),t)
    return best

def batch_plan(rows,n,brot,j,coarse):
    active=0
    for v in rows:active|=v
    pos=list(bits(active));space=128-(2*n-1)-brot*j
    best=[make_part(rows,n,pos,space)]
    for c in sorted(set((coarse,coarse+1,1,2,3,4))):
        if not 0<c<brot:continue
        h=[b for b in pos if b%brot>=brot-c]
        l=[b for b in pos if b%brot<brot-c]
        parts=[make_part(rows,n,h,space),make_part(rows,n,l,space)]
        if sum(x[0] for x in parts)<sum(x[0] for x in best):best=parts
    return best

def compile_batch(delta,brot,parts):
    import kickmix as km
    n=(len(delta)-1).bit_length();j=delta.shape[1]
    b=km.CircuitBuilder()
    addr=b.create_quantum_register(n,"selection")
    out=[q for k in range(j) for q in b.create_quantum_register(brot,f"word_{k}")]
    scratch=list(b.alloc_qubits(n-1))
    count=max([0]+[(1<<l)*len(p) for _,l,p,_ in parts if l])
    buf=list(b.alloc_qubits(count)) if count else []
    def walk(node,qs,ctrl,level,targets):
        if node is None:return
        m,left,right=node
        for k in bits(m):
            if ctrl is None:b.x(targets[k])
            else:b.cx(ctrl,targets[k])
        if left is None and right is None:return
        q=qs[level]
        if ctrl is None:
            if left is not None:b.x(q);walk(left,qs,q,level-1,targets);b.x(q)
            if right is not None:walk(right,qs,q,level-1,targets)
            return
        t=scratch[len(qs)-2-level]
        if left is not None:
            b.x(q);b.init_and(ctrl,q,t);b.x(q)
            walk(left,qs,t,level-1,targets)
            if right is not None:
                b.cx(ctrl,t);walk(right,qs,t,level-1,targets);b.del_and(ctrl,q,t)
            else:b.x(q);b.del_and(ctrl,q,t);b.x(q)
        elif right is not None:
            b.init_and(ctrl,q,t);walk(right,qs,t,level-1,targets);b.del_and(ctrl,q,t)
    def cswap(c,x,y):
        # Native controlled SWAP via one clean AND and Clifford fanout.
        b.cx(x,y);t=scratch[-1];b.init_and(c,y,t);b.cx(t,x);b.del_and(c,y,t);b.cx(x,y)
    for _,low,pos,node in parts:
        if not pos:continue
        w=len(pos)
        if not low:
            walk(node,addr,None,n-1,[out[p] for p in pos]);continue
        slots=buf[:(1<<low)*w]
        qs=addr[low:]
        walk(node,qs,None,len(qs)-1,slots)
        swaps=[]
        for k in range(low):
            for i in range(0,1<<low,1<<(k+1)):
                for p in range(w):
                    x,y=slots[i*w+p],slots[(i+(1<<k))*w+p]
                    cswap(addr[k],x,y);swaps.append((addr[k],x,y))
        for p,t in enumerate(pos):b.cx(slots[p],out[t])
        for c,x,y in reversed(swaps):cswap(c,x,y)
        walk(node,qs,None,len(qs)-1,slots)
    cc=b.finish_circuit()
    assert cc.num_qubits<=128
    assert cc.operation_statistics().num_toffoli_like==sum(p[0] for p in parts)
    return cc

def sweep_grid(words,brot,h,coarse):
    n=(len(words)-1).bit_length();best=None
    for j in range(1,min(75,(128-2*n+1)//brot)+1):
        ps=[batch_plan(packed_rows(d,brot),n,brot,j,coarse) for d in deltas(words,j)]
        t=2*sum(p[0] for x in ps for p in x)
        temp=max([n-1]+[n-1+(1<<p[1])*len(p[2]) for x in ps for p in x if p[1]])
        q=h["persistent_qubits"]+j*brot+max(h["temporary_qubits"],temp)
        row={"j":j,"angles_toffoli":t,"total_toffoli":t+h["toffoli"],"total_qubits":q,
             "tq":q*(t+h["toffoli"]),"select_swap_parts":sum(p[1]>0 for x in ps for p in x),"split_batches":sum(len(x)>1 for x in ps)}
        if best is None or row["tq"]<best[0]["tq"]:best=row,ps
    return best

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--verifiers",type=Path,required=True)
    p.add_argument("--input",type=Path)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--profile",choices=["smoke","grid2","grid3","grid4","grid10"],required=True)
    a=p.parse_args();sys.path.insert(0,str(a.verifiers))
    if a.profile=="smoke":
        from dfthcsos.scoreinfra.circuits import recover_words_from_circuits
        rng=np.random.default_rng(31)
        for A in (63,277,501):
            words=rng.integers(0,8,(A,7),dtype=np.int64)*16
            words[::7,::2]^=rng.integers(0,16,words[::7,::2].shape)
            for j in (2,3,4):
                ds=deltas(words,j);n=(A-1).bit_length()
                ps=[batch_plan(packed_rows(d,7),n,7,j,3) for d in ds]
                cs=[compile_batch(d,7,q) for d,q in zip(ds,ps)]
                got,_,t=recover_words_from_circuits(cs,num_vectors=A,num_angles=7,shots_per_address=64,seed=11)
                np.testing.assert_array_equal(got,words)
                assert t==2*sum(p[0] for x in ps for p in x)
        print("Mixed grid SELECT-SWAP native PASS");return
    from dfthcsos.verify import load_inputs,evaluate_words,passes_accuracy,heuristic_costs,verify
    with np.load(a.input,allow_pickle=False) as z:
        params={k:np.array(z[k],dtype=np.float64) for k in KEYS}
        edges=np.array(z["tree_edges"]);words=np.array(z["angle_words"],dtype=np.int64)
    inp=load_inputs(params);n=inp.num_orbitals;r,b,c=inp.w.shape
    H=pair_target(inp);ed=tree_cluster(unit(params["U"]),np.linalg.norm(inp.w,axis=2))
    precision=10 if a.profile=="grid10" else 11
    coarse=3 if a.profile=="grid10" else int(a.profile[-1])
    uu=decode(encode(unit(params["U"]).reshape(-1,n),ed,precision),ed,precision).reshape(r,b,n)
    u,w,s,res=refit(H,uu,inp.w,inp.W,r,b,32,2)
    u,w,s,res=fit_joint(H,u,w,s,ed,precision,3,10)
    initial=encode(u.reshape(-1,n),ed,precision).reshape(r,b,n-1)
    current=initial.copy()
    results=[];candidates=[];a.output.mkdir(parents=True,exist_ok=True)
    for frac in (0.,.10,.25,.50,.75,.90):
        fixed,rounded=grid_masks(initial,ed,w,precision,coarse,frac)
        if frac or res>.02:
            ww,u2,w2,s2,err=fit_grid(H,current.copy(),w.copy(),s.copy(),ed,precision,fixed,rounded,3)
        else:ww,u2,w2,s2,err=current.copy(),u.copy(),w.copy(),s.copy(),res
        rr={"shape":list(w2.shape),"brot":precision,"coarse":coarse,"fixed_fraction":float(fixed.mean()),"residual":err,
            "coarse_grid_fraction":float(np.mean(ww%(1<<(precision-coarse))==0))}
        results.append(rr);emit(a.output/"screen.json",results)
        if err>.02:continue
        q,V,diag=optimize_offsets(inp,u2,w2,s2,0.)
        pp=rotate_params({**params,"U":u2,"W":w2,"H2_I":q+w2.sum(axis=1)},2)
        table=np.vstack((encode(V,ed,precision),ww.reshape(-1,n-1)))
        met=evaluate_words(load_inputs(pp),table,ed,precision)
        row={**rr,**diag,"metrics":met,"accuracy_pass":bool(passes_accuracy(met))}
        if row["accuracy_pass"]:
            h=heuristic_costs(n,*w2.shape,precision);plan,ps=sweep_grid(table,precision,h,coarse)
            row.update(plan);row["estimated_score"]=float(met["lambda_eff"])*plan["tq"]
            candidates.append((row["estimated_score"],pp,table,row,ps))
            current,u,w,s,res=ww,u2,w2,s2,err
        results.append(row);emit(a.output/"screen.json",results)
    if not candidates:print("No accuracy-eligible mixed-grid candidate",flush=True);return
    _,pp,table,row,ps=min(candidates,key=lambda x:x[0]);emit(a.output/"selected.json",row)
    dest=a.output/"candidate";dest.mkdir(exist_ok=False)
    np.savez(dest/"submission.npz",**pp,tree_edges=ed)
    for k,(d,plan) in enumerate(zip(deltas(table,row["j"]),ps)):
        compile_batch(d,precision,plan).to_file(dest/f"angle_k_{k}.kmb",format="kmb")
    receipt=verify(dest,salt="quantum-circuit-local-v1",shots_per_address=64)
    receipt["improvement"]=REF3/float(receipt["score"]);receipt["profile"]=a.profile
    emit(a.output/"native.json",receipt);assert receipt["status"]=="PASS"
if __name__=="__main__":main()

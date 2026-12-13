"""Sparse canonical-pair DFTHC and exact sparse ANGLE synthesis.

A diagonal projector e_i e_i^T and a signed pair projector
(e_i+s e_j)(e_i+s e_j)^T/2 span selected symmetric pair coordinates.
Their angles are exact multiples of pi/4 on any rooted Givens tree.
No dense learned two-body angle table is needed. All metrics are independently
computed by the original competition verifier.
"""
import argparse
from functools import lru_cache
import json
from pathlib import Path
import sys
import numpy as np
from scipy.linalg import eigh
from src.benchmark3_refit import KEYS,REF3,pair_target,encode,decode,deltas,emit
from src.benchmark3_joint_opt import tree_star
from src.benchmark3_spectral import groups
from src.benchmark3_shift_opt import optimize_offsets
from src.benchmark3_rank_rom import bits

INCUMBENT=2948182296.7436476

def packed_rows(delta,brot):
    return [sum(int(v)<<(brot*k) for k,v in enumerate(row)) for row in delta]

def trie_plan(rows,n):
    """Pull common output bits up the address trie and skip zero subtrees."""
    a=list(rows)+[0]*((1<<n)-len(rows))
    def rec(lo,hi):
        if hi-lo==1: return a[lo],None,None
        mid=(lo+hi)//2
        l=rec(lo,mid);r=rec(mid,hi);common=l[0]&r[0]
        l=(l[0]^common,l[1],l[2]);r=(r[0]^common,r[1],r[2])
        if not any(l): l=None
        if not any(r): r=None
        return common,l,r
    return rec(0,1<<n)

def trie_cost(node,root=True):
    if node is None: return 0
    _,l,r=node
    if l is None and r is None:return 0
    return (0 if root else 1)+trie_cost(l,False)+trie_cost(r,False)

def rank_rectangles(rows,n,s):
    """Factor each output bitplane over GF(2) across high/low address split."""
    h=n-s;L=1<<s;H=1<<h
    data=list(rows)+[0]*((1<<n)-len(rows))
    used=0
    for x in data: used|=x
    result={}
    for bit in bits(used):
        piv={};low=[];high=[]
        for i in range(H):
            v=sum(((data[i*L+j]>>bit)&1)<<j for j in range(L))
            coord=0
            while v:
                p=v.bit_length()-1
                if p not in piv:
                    k=len(low);piv[p]=(v,k)
                    low.append(v);high.append(0);coord^=1<<k
                    break
                v0,k=piv[p];v^=v0;coord^=1<<k
            for k in bits(coord): high[k]^=1<<i
        for a,b in zip(high,low):
            if a and b:result[a,b]=result.get((a,b),0)^(1<<bit)
    return [(a,b,m) for (a,b),m in result.items() if m]

@lru_cache(maxsize=65536)
def cover(mask,n):
    """Choose exact dyadic XOR cubes, their complement, or positive ANF."""
    allmask=(1<<(1<<n))-1
    def dyadic(m):
        result=[]
        def rec(lo,k):
            length=1<<k;part=(m>>lo)&((1<<length)-1)
            if not part:return
            if part==(1<<length)-1:
                care=((1<<n)-1)^((1<<k)-1)
                result.append((care,lo&care));return
            rec(lo,k-1);rec(lo+(1<<(k-1)),k-1)
        rec(0,n)
        return tuple(result)
    direct=dyadic(mask)
    comp=((0,0),)+dyadic(mask^allmask)
    coeff=[(mask>>i)&1 for i in range(1<<n)]
    for b in range(n):
        for i in range(1<<n):
            if i&(1<<b):coeff[i]^=coeff[i^(1<<b)]
    anf=tuple((i,i) for i,x in enumerate(coeff) if x)
    def cost(c):return sum(max(0,m.bit_count()-1) for m,_ in c)
    return min((direct,comp,anf),key=lambda c:(cost(c),len(c)))

def pred_cost(m,n):
    return sum(max(0,a.bit_count()-1) for a,_ in cover(m,n))

def rect_cost(rect,n,s):
    H=(1<<(1<<(n-s)))-1;L=(1<<(1<<s))-1
    total=0
    for a,b,m in rect:
        if a==H:total+=pred_cost(b,s)
        elif b==L:total+=pred_cost(a,n-s)
        else:total+=2*(pred_cost(a,n-s)+pred_cost(b,s))+1
    return total

def plan_batch(rows,n,splits=(4,5,6,7),dense_rows=76):
    full=trie_plan(rows,n)
    best=(trie_cost(full),"trie",full,None,None)
    dense=trie_plan(list(rows[:dense_rows])+[0]*max(0,len(rows)-dense_rows),n)
    sparse=[0]*min(dense_rows,len(rows))+list(rows[dense_rows:])
    dt=trie_cost(dense)
    for s in splits:
        if not 1<=s<n:continue
        rect=rank_rectangles(sparse,n,s)
        t=dt+rect_cost(rect,n,s)
        if t<best[0]:best=(t,"rect",dense,rect,s)
    return best

def eval_trie(node,a,n):
    value=0
    while node is not None:
        m,l,r=node;value^=m
        n-=1
        if n<0:break
        node=r if (a>>n)&1 else l
    return value

def eval_rect(rect,a,n,s):
    result=0
    for hi,lo,m in rect:
        if (hi>>(a>>s))&1 and (lo>>(a&((1<<s)-1)))&1:result^=m
    return result

def compile_batch(delta,brot,plan):
    import kickmix as km
    n=(len(delta)-1).bit_length();j=delta.shape[1]
    b=km.CircuitBuilder()
    addr=b.create_quantum_register(n,"selection")
    out=[q for i in range(j) for q in b.create_quantum_register(brot,f"word_{i}")]
    scratch=list(b.alloc_qubits(n+2))
    def fan(ctrl,mask):
        for i in bits(mask):
            if ctrl is None:b.x(out[i])
            else:b.cx(ctrl,out[i])
    def walk(node,ctrl,level):
        if node is None:return
        m,l,r=node;fan(ctrl,m)
        if l is None and r is None:return
        bit=addr[level]
        if ctrl is None:
            if l is not None:b.x(bit);walk(l,bit,level-1);b.x(bit)
            if r is not None:walk(r,bit,level-1)
            return
        t=scratch[n-2-level]
        if l is not None:
            b.x(bit);b.init_and(ctrl,bit,t);b.x(bit)
            walk(l,t,level-1)
            if r is not None:
                b.cx(ctrl,t);walk(r,t,level-1);b.del_and(ctrl,bit,t)
            else:b.x(bit);b.del_and(ctrl,bit,t);b.x(bit)
        elif r is not None:
            b.init_and(ctrl,bit,t);walk(r,t,level-1);b.del_and(ctrl,bit,t)
    def cube(qs,care,value,targets):
        ix=list(bits(care))
        if not ix:
            for t in targets:b.x(t)
            return
        neg=[qs[i] for i in ix if not ((value>>i)&1)]
        for q in neg:b.x(q)
        controls=[qs[i] for i in ix]
        steps=[];ctrl=controls[0]
        for k,q in enumerate(controls[1:]):
            t=scratch[k];b.init_and(ctrl,q,t);steps.append((ctrl,q,t));ctrl=t
        for t in targets:b.cx(ctrl,t)
        for x,y,t in reversed(steps):b.del_and(x,y,t)
        for q in reversed(neg):b.x(q)
    def predicate(qs,mask,targets):
        for care,value in cover(mask,len(qs)):cube(qs,care,value,targets)
    t,kind,node,rect,s=plan
    walk(node,None,n-1)
    if kind=="rect":
        high=addr[s:];low=addr[:s]
        allh=(1<<(1<<len(high)))-1;alll=(1<<(1<<len(low)))-1
        x,y,z=scratch[-3:]
        for a,c,m in rect:
            ts=[out[i] for i in bits(m)]
            if a==allh:predicate(low,c,ts)
            elif c==alll:predicate(high,a,ts)
            else:
                predicate(high,a,[x]);predicate(low,c,[y])
                b.init_and(x,y,z)
                for q in ts:b.cx(z,q)
                b.del_and(x,y,z)
                predicate(low,c,[y]);predicate(high,a,[x])
    circuit=b.finish_circuit()
    assert circuit.num_qubits<=128
    assert circuit.operation_statistics().num_toffoli_like==t,(kind,circuit.operation_statistics().num_toffoli_like,t)
    return circuit

def sparse_sweep(words,brot,h):
    n=(len(words)-1).bit_length();best=None
    # Screen all batch widths with inexpensive sparse trie first.
    rows=[]
    for j in range(1,min(75,(128-2*n-2)//brot)+1):
        ds=deltas(words,j);packed=[packed_rows(d,brot) for d in ds]
        t=2*sum(trie_cost(trie_plan(x,n)) for x in packed)
        q=h["persistent_qubits"]+j*brot+max(h["temporary_qubits"],n+2)
        rows.append((q*(t+h["toffoli"]),j,q,packed))
    # Expensive exact rectangle plans only for promising widths.
    for _,j,q,packed in sorted(rows)[:3]:
        plans=[plan_batch(x,n) for x in packed]
        t=2*sum(p[0] for p in plans);score=q*(t+h["toffoli"])
        rec={"j":j,"angles_toffoli":t,"total_qubits":q,"total_toffoli":t+h["toffoli"],"tq":score,
             "trie_batches":sum(p[1]=="trie" for p in plans),"rectangle_batches":sum(p[1]=="rect" for p in plans)}
        if best is None or score<best[0]["tq"]:best=rec,plans
    return best

def support(n,Y,B):
    i,j=np.tril_indices(n);diag=np.flatnonzero(i==j);off=np.flatnonzero(i!=j)
    strength=np.sum(Y[off]**2,axis=1)
    ix=off[np.argsort(strength,kind="stable")[-max(0,B-n):]] if B>n else np.array([],dtype=int)
    return np.r_[diag,np.sort(ix)]

def canonical_dictionary(Y,ids,n,sign_sweeps=2):
    """Exact map from packed square-root coordinates to projector weights."""
    i,j=np.tril_indices(n)
    diag=np.flatnonzero(i==j)
    assert np.array_equal(ids[:n],diag)
    c=Y.shape[1];B=len(ids)
    u=np.zeros((B,n));w=np.zeros((B,c))
    u[:n]=np.eye(n);w[:n]=Y[:n]
    off=ids[n:]
    # Greedy global sign choice minimizes diagonal cancellation in L1.
    signs=np.ones(len(off))
    val=Y[n:]/np.sqrt(2.)
    for k,idx in enumerate(off):
        p,q=i[idx],j[idx];w[p]-=val[k];w[q]-=val[k]
    for _ in range(sign_sweeps):
        for k,idx in enumerate(off):
            p,q=i[idx],j[idx];d=2*signs[k]*val[k]
            old=np.abs(w[p]).sum()+np.abs(w[q]).sum()
            new=np.abs(w[p]+d).sum()+np.abs(w[q]+d).sum()
            if new<old-1e-14:
                w[p]+=d;w[q]+=d;signs[k]*=-1
    for k,idx in enumerate(off,n):
        p,q=i[idx],j[idx];s=signs[k-n]
        u[k,p]=1/np.sqrt(2.);u[k,q]=s/np.sqrt(2.)
        w[k]=2*s*val[k-n]
    # Sort by orbital pair; retain address/weight correspondence.
    return u,w

def projected_factor(M,ids,c):
    sub=M[np.ix_(ids,ids)]
    k=min(len(sub),c)
    e,v=eigh((sub+sub.T)*.5,subset_by_index=(len(sub)-k,len(sub)-1),check_finite=False)
    out=np.zeros((len(sub),c));out[:,:k]=v*np.sqrt(np.maximum(e,0))
    return out

def fit_groups(H,Y,n,R,B,C,rounds=3):
    modes=groups(Y,n,R,C,"cluster") if R>1 else [Y]
    ids=[support(n,z,B) for z in modes]
    z=[m[ix].copy() for m,ix in zip(modes,ids)]
    E=H.copy()
    for ix,x in zip(ids,z):E[np.ix_(ix,ix)]-=x@x.T
    for t in range(rounds):
        for k,ix in enumerate(ids):
            E[np.ix_(ix,ix)]+=z[k]@z[k].T
            z[k]=projected_factor(E,ix,C)
            E[np.ix_(ix,ix)]-=z[k]@z[k].T
        print(json.dumps({"sweep":t+1,"residual":float(np.linalg.norm(E))}),flush=True)
    u=[];w=[]
    for x,ix in zip(z,ids):
        a,b=canonical_dictionary(x,ix,n);u.append(a);w.append(b)
    return np.array(u),np.array(w),float(np.linalg.norm(E))

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--verifiers",type=Path,required=True)
    p.add_argument("--input",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--profile",choices=["global","group4","group8","group16","smoke"],required=True)
    a=p.parse_args()
    sys.path.insert(0,str(a.verifiers))
    if a.profile=="smoke":
        from dfthcsos.scoreinfra.circuits import recover_words_from_circuits
        rng=np.random.default_rng(14)
        for count in (19,83,141):
            words=rng.integers(0,8,(count,9),dtype=np.int64)
            words[count//3:][rng.random(words[count//3:].shape)<.85]=0
            for j in (2,3):
                ds=deltas(words,j)
                plans=[plan_batch(packed_rows(d,3),(count-1).bit_length(),dense_rows=10) for d in ds]
                cs=[compile_batch(d,3,q) for d,q in zip(ds,plans)]
                got,_,t=recover_words_from_circuits(cs,num_vectors=count,num_angles=9,shots_per_address=64,seed=31)
                np.testing.assert_array_equal(got,words)
                assert t==2*sum(q[0] for q in plans)
        print("Sparse exact native smoke PASS");return
    from dfthcsos.verify import load_inputs,evaluate_words,passes_accuracy,heuristic_costs,verify
    from dfthcsos.scoreinfra.dfthc_math import reconstruct_x
    with np.load(a.input,allow_pickle=False) as f:
        params={k:np.array(f[k],dtype=np.float64) for k in KEYS}
        edges=np.array(f["tree_edges"]);words=np.array(f["angle_words"],dtype=np.int64)
    inp=load_inputs(params);n=inp.num_orbitals
    H=pair_target(inp)
    if a.profile=="global":cfg=[(1,384,320),(1,768,320),(1,1280,384),(1,2048,384),(1,2926,384)]
    elif a.profile=="group4":cfg=[(4,256,96),(4,512,96),(4,768,96),(4,1024,96)]
    elif a.profile=="group8":cfg=[(8,192,48),(8,384,48),(8,512,48)]
    else:cfg=[(16,128,24),(16,256,24),(16,384,24)]
    a.output.mkdir(parents=True,exist_ok=True)
    rank=max(R*C for R,B,C in cfg)
    e,v=eigh(H,subset_by_index=(len(H)-rank,len(H)-1),check_finite=False)
    Y=v[:,::-1]*np.sqrt(np.maximum(e[::-1],0))
    from src.benchmark3_spectral import physical_shifts
    from src.benchmark3_refit import features
    orig=decode(words[n:],edges,12).reshape(*inp.w.shape[:2],n)
    results=[];candidates=[]
    for R,B,C in cfg:
        u,w,residual=fit_groups(H,Y[:,:R*C],n,R,B,C,3 if R>1 else 1)
        row={"shape":[R,B,C],"residual":residual}
        results.append(row);emit(a.output/"screen.json",results)
        if residual>.02:continue
        X=[features(v)@z for v,z in zip(u,w)]
        s=physical_shifts(X,inp,orig)
        # Offset optimization changes only the physical one-body/SOS representation.
        q,V,diag=optimize_offsets(inp,u,w,s,0.)
        pp={**params,"U":u,"W":w,"H2_I":q+w.sum(axis=1)}
        for edname,ed in [("star",tree_star(n)),("official",edges)]:
            for precision in (11,12,13,14):
                tw=encode(u.reshape(-1,n),ed,precision)
                np.testing.assert_allclose(decode(tw,ed,precision),u.reshape(-1,n),atol=1e-12)
                table=np.vstack((encode(V,ed,precision),tw))
                met=evaluate_words(load_inputs(pp),table,ed,precision)
                rr={"shape":[R,B,C],"tree":edname,"brot":precision,**diag,"metrics":met,"accuracy_pass":bool(passes_accuracy(met))}
                if rr["accuracy_pass"]:
                    h=heuristic_costs(n,R,B,C,precision)
                    plan,plans=sparse_sweep(table,precision,h)
                    rr.update(plan);rr["estimated_score"]=float(met["lambda_eff"])*plan["tq"]
                    candidates.append((rr["estimated_score"],pp,table,ed,precision,rr,plans))
                results.append(rr);emit(a.output/"screen.json",results)
    if not candidates:print("No accuracy-eligible sparse canonical-pair candidate",flush=True);return
    _,pp,table,ed,precision,row,plans=min(candidates,key=lambda x:x[0])
    emit(a.output/"selected.json",row)
    # Verify best sparse architecture even if it does not beat incumbent, for diagnostic evidence.
    dest=a.output/"candidate";dest.mkdir(exist_ok=False)
    np.savez(dest/"submission.npz",**pp,tree_edges=ed)
    for k,(d,plan) in enumerate(zip(deltas(table,row["j"]),plans)):
        compile_batch(d,precision,plan).to_file(dest/f"angle_k_{k}.kmb",format="kmb")
    receipt=verify(dest,salt="quantum-circuit-local-v1",shots_per_address=64)
    receipt["improvement"]=REF3/float(receipt["score"]);receipt["profile"]=a.profile
    emit(a.output/"native.json",receipt)
    assert receipt["status"]=="PASS"
if __name__=="__main__":main()

"""Independent exact multi-output tensor XOR compiler.

Inspired by public discussion of cached Boolean products and low-rank
angle loaders:
https://github.com/manwithacat/vqcc-tools/tree/main/tools/dfthc-refit
No participant code, words, or circuit data is used.

Unlike reachable-state loaders, no word register is used as a control or
scratch. The action is (a,z)->(a,z XOR f(a)) for every z. Clean caches and
products are uncomputed by native init_and/del_and.
"""
import sys
from pathlib import Path
import argparse
import numpy as np
from src.benchmark3_rank_rom import bits, deltas, REF3
from src.benchmark3_sparse_pairs import packed_rows
from src.benchmark3_refit import emit

def pivots(vectors):
    result={}
    for i,x in enumerate(vectors):
        x=int(x);c=1<<i
        while x:
            k=x.bit_length()-1
            if k not in result:
                result[k]=(x,c);break
            y,z=result[k];x^=y;c^=z
    return result

def coordinates(x,p):
    c=0
    while x:
        k=x.bit_length()-1
        if k not in p:return None
        v,z=p[k];x^=v;c^=z
    return c

def factors(cols):
    """Exact rank factorization, high vector and low polynomial mask."""
    p={};hi=[];lo=[]
    for i,x in enumerate(cols,1):
        x=int(x);c=0
        while x:
            k=x.bit_length()-1
            if k not in p:
                j=len(hi);hi.append(x);lo.append(0)
                p[k]=(x,1<<j);c^=1<<j;break
            y,z=p[k];x^=y;c^=z
        for j in bits(c):lo[j]^=1<<i
    return tuple(zip(hi,lo))

def rank(cols):return len(factors(cols))

def rank_mix(mats,masks):
    """Invertible output-basis transformations reduce aggregate mixed rank."""
    mats=[tuple(x) for x in mats];masks=list(masks)
    ranks=[rank(x) for x in mats]
    for _ in range(3):
        changed=False
        for i in range(len(mats)):
            if not ranks[i]:continue
            best=None
            for j in range(len(mats)):
                if i==j or not ranks[j]:continue
                q=tuple(a^b for a,b in zip(mats[i],mats[j]))
                k=rank(q)
                if k<ranks[i] and (best is None or k<best[0]):
                    best=(k,j,q)
                    if not k:break
            if best is not None:
                k,j,q=best;mats[i]=q;ranks[i]=k;masks[j]^=masks[i];changed=True
        if not changed:break
    return mats,masks

def shared_products(mats,masks,limit=24):
    """Greedy exact common rank-one removal using rank-drop certificates.

    For M=U V^T, subtracting u v^T drops rank exactly when u=U a,
    v=V b and a^T b=1. Extract only products dropping at least two ranks.
    """
    mats=[tuple(x) for x in mats]
    result={}
    for _ in range(limit):
        fs=[factors(x) for x in mats]
        hps=[pivots([a for a,b in f]) for f in fs]
        lps=[pivots([b for a,b in f]) for f in fs]
        choices=set(p for f in fs for p in f)
        best=None
        for u,v in sorted(choices):
            use=[]
            for i,(hp,lp) in enumerate(zip(hps,lps)):
                a=coordinates(u,hp)
                if a is None:continue
                b=coordinates(v,lp)
                if b is not None and (a&b).bit_count()%2:use.append(i)
            if len(use)>1 and (best is None or len(use)>len(best[2])):
                best=(u,v,use)
        if best is None:break
        u,v,use=best;mask=0
        for i in use:
            old=rank(mats[i])
            mats[i]=tuple(x^(u if (v>>j)&1 else 0) for j,x in enumerate(mats[i],1))
            assert rank(mats[i])==old-1
            mask^=masks[i]
        result[u,v]=result.get((u,v),0)^mask
    for m,mask in zip(mats,masks):
        for u,v in factors(m):result[u,v]=result.get((u,v),0)^mask
    return [(u,v,m) for (u,v),m in result.items() if m]

def plan_tensor(rows,n,width,s,search=True):
    """Möbius tensor on valid high blocks; arbitrary extension outside domain.

    The last partial low block is zero padded. For other invalid addresses
    the polynomial defines an XOR extension, independently of input words.
    """
    L=1<<s;H=(len(rows)+L-1)//L;h=n-s
    if H<2:return None
    monh=sum(i.bit_count()>=2 for i in range(1,H))
    monl=L-s-1
    q=n+width+monh+monl+3
    if q>128:return None
    data=list(rows)+[0]*(H*L-len(rows))
    a=[data[i*L:(i+1)*L] for i in range(H)]
    for x in a:
        for b in range(s):
            for l in range(L):
                if (l>>b)&1:x[l]^=x[l^(1<<b)]
    for b in range(h):
        for i in range(H):
            if (i>>b)&1:
                a[i]=[x^y for x,y in zip(a[i],a[i^(1<<b)])]
    pure_h=[a[i][0] for i in range(1,H)]
    pure_l=a[0][1:]
    used=0
    for row in a:
        for v in row:used|=v
    positions=list(bits(used))
    mats=[tuple(sum(((a[i][l]>>b)&1)<<i for i in range(1,H)) for l in range(1,L))
          for b in positions]
    masks=[1<<b for b in positions]
    simple=shared_products(mats,masks,0)
    if search:
        mm,ms=rank_mix(mats,masks)
        mixed=shared_products(mm,ms,24)
        products=min((simple,mixed),key=len)
    else:products=simple
    return dict(s=s,H=H,q=q,t=monh+monl+len(products),constant=a[0][0],
                pure_h=pure_h,pure_l=pure_l,products=products,
                raw_products=len(simple),mixed_products=len(products))

def eval_plan(plan,address):
    s=plan["s"];h=address>>s;l=address&((1<<s)-1)
    def val(mask,x):
        return sum((x&m)==m for m in bits(mask))%2
    y=plan["constant"]
    for i,m in enumerate(plan["pure_h"],1):
        if (h&i)==i:y^=m
    for i,m in enumerate(plan["pure_l"],1):
        if (l&i)==i:y^=m
    for a,b,m in plan["products"]:
        if val(a,h) and val(b,l):y^=m
    return y

def compile_plan(delta,p,plan):
    import kickmix as km
    n=(len(delta)-1).bit_length();j=delta.shape[1];s=plan["s"]
    b=km.CircuitBuilder()
    addr=b.create_quantum_register(n,"selection")
    out=[q for i in range(j) for q in b.create_quantum_register(p,f"word_{i}")]
    history=[]
    def cache(qs,size):
        mono={1<<i:q for i,q in enumerate(qs)}
        for m in range(1,size):
            if m.bit_count()<2:continue
            k=m&-m
            x,y=mono[m^k],mono[k]
            z=list(b.alloc_qubits(1))[0]
            b.init_and(x,y,z);mono[m]=z;history.append((x,y,z))
        return mono
    high=cache(addr[s:],plan["H"]);low=cache(addr[:s],1<<s)
    sh,sl,g=list(b.alloc_qubits(3))
    def fan(q,m):
        for i in bits(m):
            if q is None:b.x(out[i])
            else:b.cx(q,out[i])
    def parity(mask,cache,tmp):
        qs=[cache[i] for i in bits(mask)]
        if len(qs)==1:return qs[0],[]
        for q in qs:b.cx(q,tmp)
        return tmp,qs
    fan(None,plan["constant"])
    for i,m in enumerate(plan["pure_h"],1):fan(high[i],m)
    for i,m in enumerate(plan["pure_l"],1):fan(low[i],m)
    for a,c,m in plan["products"]:
        x,xs=parity(a,high,sh);y,ys=parity(c,low,sl)
        b.init_and(x,y,g);fan(g,m);b.del_and(x,y,g)
        for q in reversed(ys):b.cx(q,sl)
        for q in reversed(xs):b.cx(q,sh)
    for x,y,z in reversed(history):b.del_and(x,y,z)
    cc=b.finish_circuit()
    assert cc.num_qubits<=128
    assert cc.operation_statistics().num_toffoli_like==plan["t"]
    return cc

def tensor_sweep(words,p,h):
    n=(len(words)-1).bit_length();rows=[]
    # First inexpensive screen; run expensive common-rank search only on
    # the best two admissible batch sizes.
    for j in range(1,min(75,(128-n)//p)+1):
        ds=deltas(words,j);packed=[packed_rows(d,p) for d in ds]
        opts=[]
        for d in packed:
            ps=[plan_tensor(d,n,j*p,s,False) for s in range(2,min(n,7))]
            ps=[q for q in ps if q is not None]
            if not ps:break
            opts.append(min(ps,key=lambda x:x["t"]))
        if len(opts)!=len(ds):continue
        T=2*sum(q["t"] for q in opts)
        Q=h["persistent_qubits"]+j*p+max(h["temporary_qubits"],max(q["q"]-n-j*p for q in opts))
        rows.append((Q*(T+h["toffoli"]),j,packed,opts))
    if not rows:return None,None
    best=None
    for _,j,packed,opts in sorted(rows,key=lambda x:x[0])[:2]:
        final=[]
        for data,q in zip(packed,opts):
            plan=plan_tensor(data,n,j*p,q["s"],True)
            final.append(plan if plan["t"]<q["t"] else q)
        T=2*sum(q["t"] for q in final)
        Q=h["persistent_qubits"]+j*p+max(h["temporary_qubits"],max(q["q"]-n-j*p for q in final))
        row=dict(j=j,angles_toffoli=T,total_toffoli=T+h["toffoli"],total_qubits=Q,
                 tq=Q*(T+h["toffoli"]),tensor_products=sum(q["mixed_products"] for q in final))
        if best is None or row["tq"]<best[0]["tq"]:best=(row,final)
    return best

def compile_tensor_family(words,p,j,plans):
    ds=deltas(words,j)
    assert len(ds)==len(plans)
    for d,q in zip(ds,plans):
        rows=packed_rows(d,p)
        assert all(eval_plan(q,i)==x for i,x in enumerate(rows))
    return [compile_plan(d,p,q) for d,q in zip(ds,plans)]

def smoke():
    from dfthcsos.scoreinfra.circuits import recover_words_from_circuits
    rng=np.random.default_rng(104)
    for A,p,j in [(19,4,2),(79,5,3),(122,4,3)]:
        words=rng.integers(0,1<<p,(A,2*j),dtype=np.int64)
        words[:,1]=words[:,0]^words[:,2]
        n=(A-1).bit_length();ds=deltas(words,j)
        plans=[plan_tensor(packed_rows(d,p),n,j*p,2) for d in ds]
        cs=compile_tensor_family(words,p,j,plans)
        got,_,t=recover_words_from_circuits(cs,num_vectors=A,num_angles=2*j,shots_per_address=64,seed=91)
        np.testing.assert_array_equal(got,words)
        assert t==2*sum(q["t"] for q in plans)
    print("Exact arbitrary-output tensor compiler: native synthetic PASS",flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument("--verifiers",type=Path,required=True)
    p.add_argument("--incumbent",type=Path);p.add_argument("--output",type=Path,required=True)
    a=p.parse_args();sys.path.insert(0,str(a.verifiers));a.output.mkdir(parents=True,exist_ok=True)
    smoke()
    if a.incumbent is None:return
    from dfthcsos.verify import load_inputs
    from dfthcsos.scoreinfra.circuits import load_circuits,recover_words_from_circuits
    inp=load_inputs(a.incumbent/"submission.npz")
    words,layout,_=recover_words_from_circuits(load_circuits(a.incumbent),num_vectors=inp.num_vectors,
                           num_angles=inp.num_orbitals-1,shots_per_address=64,seed=91)
    # Representative *compiler-only* slice, not a chemical candidate.
    from dfthcsos.verify import heuristic_costs
    table=words[:1220];p=layout.brot
    h=heuristic_costs(76,8,143,44,p)
    row,plans=tensor_sweep(table,p,h)
    if row is not None:
        cs=compile_tensor_family(table,p,row["j"],plans)
        got,_,t=recover_words_from_circuits(cs,num_vectors=len(table),num_angles=75,shots_per_address=64,seed=92)
        np.testing.assert_array_equal(got,table)
        assert t==row["angles_toffoli"]
        emit(a.output/"compiler_slice.json",dict(**row,actual_angle_toffolis=t,
               note="Independent exact compiler test on own truncated angle table; NOT a chemistry score"))
        print("Compiler slice native lookup PASS",row,flush=True)

if __name__=="__main__":main()

"""Exact rank-block ANGLE XOR oracles; no competitor solution code.

A low-address block is a vector-valued Boolean function. Its nonconstant
ANF coefficient matrix factors over GF(2) into rank-many shared low-address
polynomials and output masks. A high-address unary selector controls each
polynomial once; output fanout is Clifford. Clean ANDs use native MBUC.
"""
import argparse
import json
from pathlib import Path
import shutil
import sys
import numpy as np

REF3 = 3355599588.3155365

def bits(x):
    while x:
        l = x & -x
        yield l.bit_length()-1
        x ^= l

def factor_block(rows):
    """Return constant and (low ANF mask, output bit mask) pairs."""
    a = list(map(int, rows))
    n = (len(a)-1).bit_length()
    assert len(a) == 1 << n
    for b in range(n):
        for m in range(1 << n):
            if m & (1 << b):
                a[m] ^= a[m ^ (1 << b)]
    basis, polys, pivots = [], [], {}
    for m, v in enumerate(a[1:], 1):
        coords = 0
        while v:
            p = v.bit_length()-1
            if p not in pivots:
                i = len(basis)
                pivots[p] = (v, i)
                basis.append(v)
                polys.append(0)
                coords ^= 1 << i
                break
            u, i = pivots[p]
            v ^= u
            coords ^= 1 << i
        for i in bits(coords):
            polys[i] ^= 1 << m
    return a[0], tuple(zip(polys, basis))

def eval_block(plan, x):
    c, terms = plan
    for p, y in terms:
        if sum((x & m) == m for m in bits(p)) % 2:
            c ^= y
    return c

def deltas(words, j):
    a, k = words.shape
    padded = np.zeros((a, ((k+j-1)//j)*j), dtype=np.int64)
    padded[:, :k] = words
    b = padded.reshape(a, -1, j).transpose(1,0,2).copy()
    d = b.copy()
    d[1:] ^= b[:-1]
    return d

def workspace(n, width, s):
    h = n-s
    return n+width+max(0,h-1)+(1<<s)-s-1+(2 if s else 0)

def block_plans(delta, brot, s):
    a,j = delta.shape
    n=(a-1).bit_length()
    if not 0 <= s < n or workspace(n,j*brot,s)>128:
        raise ValueError("Invalid split or qubit cap")
    packed = [sum(int(v) << (brot*k) for k,v in enumerate(row)) for row in delta]
    size=1<<s
    out={}
    for i in range(0,len(packed),size):
        row=packed[i:i+size]
        plan=factor_block(row+[0]*(size-len(row)))
        if plan[0] or plan[1]:
            out[i//size]=plan
    return out

def plan_cost(plans,n,s):
    h=n-s
    active=set(plans)
    prefix=sum(len({i >> k for i in active}) for k in range(1,h))
    return (1<<s)-s-1+prefix+sum(len(t) for _,t in plans.values())

def compile_circuit(delta,brot,s):
    import kickmix as km
    a,j=delta.shape
    n=(a-1).bit_length()
    h=n-s
    plans=block_plans(delta,brot,s)
    b=km.CircuitBuilder()
    addr=b.create_quantum_register(n,"selection")
    out=[q for k in range(j) for q in b.create_quantum_register(brot,f"word_{k}")]
    def alloc(count):
        return list(b.alloc_qubits(count)) if count else []
    pref=alloc(h-1)
    extra=alloc((1<<s)-s-1)
    tmp=alloc(2 if s else 0)
    mono={1<<i:addr[i] for i in range(s)}
    history=[]
    for m in range(1,1<<s):
        if m.bit_count()<2: continue
        low=m & -m
        q=extra[len(history)]
        p,r=mono[m^low],mono[low]
        b.init_and(p,r,q)
        mono[m]=q
        history.append((p,r,q))
    active=[{i>>k for i in plans} for k in range(h)]
    def fan(control,mask):
        for bit in bits(mask): b.cx(control,out[bit])
    def load(control, block):
        constant,terms=plans[block]
        fan(control,constant)
        for poly,mask in terms:
            qs=[mono[m] for m in bits(poly)]
            if len(qs)==1:
                p=qs[0]
            else:
                p=tmp[0]
                for q in qs: b.cx(q,p)
            g=tmp[1]
            b.init_and(control,p,g)
            fan(g,mask)
            b.del_and(control,p,g)
            if len(qs)>1:
                for q in reversed(qs): b.cx(q,p)
    def walk(control,depth,prefix):
        left_bits=h-depth
        if prefix not in active[left_bits]: return
        if not left_bits:
            load(control,prefix)
            return
        q=addr[s+left_bits-1]
        t=pref[depth-1]
        left=(prefix<<1) in active[left_bits-1]
        right=((prefix<<1)|1) in active[left_bits-1]
        if left:
            b.x(q)
            b.init_and(control,q,t)
            b.x(q)
            walk(t,depth+1,prefix<<1)
            if right:
                b.cx(control,t)
                walk(t,depth+1,(prefix<<1)|1)
                b.del_and(control,q,t)
            else:
                b.x(q)
                b.del_and(control,q,t)
                b.x(q)
        elif right:
            b.init_and(control,q,t)
            walk(t,depth+1,(prefix<<1)|1)
            b.del_and(control,q,t)
    top=addr[n-1]
    if 0 in active[h-1]:
        b.x(top);walk(top,1,0);b.x(top)
    if 1 in active[h-1]:
        walk(top,1,1)
    for p,r,q in reversed(history): b.del_and(p,r,q)
    circuit=b.finish_circuit()
    assert circuit.num_qubits<=128
    assert circuit.operation_statistics().num_toffoli_like==plan_cost(plans,n,s)
    return circuit

def family(words,brot,j,s):
    return [compile_circuit(d,brot,s) for d in deltas(words,j)]

def sweep(words,brot,heuristic):
    n=(len(words)-1).bit_length()
    rows=[]
    for j in range(1,min(words.shape[1],(128-n)//brot)+1):
        ds=deltas(words,j)
        for s in range(min(n,6)):
            q=workspace(n,j*brot,s)
            if q>128: continue
            t=2*sum(plan_cost(block_plans(d,brot,s),n,s) for d in ds)
            qt=heuristic["persistent_qubits"]+j*brot+max(heuristic["temporary_qubits"],q-n-j*brot)
            rows.append({"j":j,"split":s,"angles_qubits":q,"angles_toffoli":t,
                         "total_qubits":qt,"total_toffoli":t+heuristic["toffoli"],
                         "tq":qt*(t+heuristic["toffoli"])})
    return sorted(rows,key=lambda r:r["tq"])

def gauge(words,brot):
    # The first Givens rotation acts on e_0; adding pi negates the entire
    # decoded row, leaving all outer products and matching overlaps invariant.
    w=words.copy()
    w[:,0] &= (1<<(brot-1))-1
    return w

def compress_c(params, c):
    """Joint SVD of [w; W] preserves the joint Gram at full numerical rank.
    Truncated candidates are approximate and require the original verifier.
    """
    result={k:v.copy() for k,v in params.items()}
    w,shift=params["W"],params["H2_I"]
    r,b,old=w.shape
    if not 1<=c<=old: raise ValueError("invalid C")
    for k in ("W","H2_I"): result[k]=np.zeros((*params[k].shape[:-1],c),dtype=np.float64)
    for i in range(r):
        a=np.vstack((w[i],shift[i]))
        u,s,_=np.linalg.svd(a,full_matrices=False)
        z=u[:,:c]*s[:c]
        result["W"][i]=z[:-1]
        result["H2_I"][i]=z[-1]
    return result

def smoke(verifiers):
    sys.path.insert(0,str(verifiers))
    from dfthcsos.scoreinfra.circuits import recover_words_from_circuits
    rng=np.random.default_rng(304)
    for a in [13,32,53]:
        for brot,j in [(4,1),(5,3)]:
            words=rng.integers(0,1<<brot,(a,7),dtype=np.int64)
            for s in range(min(4,(a-1).bit_length())):
                cs=family(words,brot,j,s)
                got,_,count=recover_words_from_circuits(cs,num_vectors=a,num_angles=7,
                                                       shots_per_address=64,seed=82+s)
                np.testing.assert_array_equal(words,got)
                assert count==2*sum(c.operation_statistics().num_toffoli_like for c in cs)
    print("Native synthetic exact lookup regression PASS")

def experiment(args):
    sys.path.insert(0,str(args.verifiers))
    from dfthcsos.verify import load_inputs,evaluate_words,heuristic_costs,passes_accuracy,verify
    with np.load(args.input,allow_pickle=False) as z:
        params={k:np.array(z[k]) for k in ("U","W","H2_I","H1_I","Hsym_lower")}
        edges=np.array(z["tree_edges"])
        words=np.array(z["angle_words"],dtype=np.int64)
    if tuple(edges[0]) [0] != 0:
        raise ValueError("first Givens edge must start at root for sign gauge")
    args.output.mkdir(parents=True,exist_ok=True)
    variants=[]
    initial=load_inputs(params)
    for brot in args.precisions:
        if not 1<=brot<=12: raise ValueError("baseline source precision is 12")
        scale=1<<(12-brot)
        w=((words+scale//2)//scale) % (1<<brot)
        for c in args.c_values or [params["W"].shape[2]]:
            pp=params if c==params["W"].shape[2] else compress_c(params,c)
            inp=initial if pp is params else load_inputs(pp)
            metrics=evaluate_words(inp,w,edges,brot)
            print(json.dumps({"brot":brot,"C":c,"metrics":metrics},default=float),flush=True)
            if not passes_accuracy(metrics): continue
            h=heuristic_costs(76,*pp["W"].shape,brot)
            for name,table in [("original",w),("sign-gauge",gauge(w,brot))]:
                plans=sweep(table,brot,h)
                if plans:
                    best=plans[0]
                    score=float(metrics["lambda_eff"])*best["tq"]
                    variants.append((score,brot,c,name,table,pp,best,metrics))
    if not variants: raise RuntimeError("No candidate passed the numerical accuracy gates")
    variants.sort(key=lambda v:v[0])
    summary=[{"predicted_score":v[0],"brot":v[1],"C":v[2],"gauge":v[3],**v[6]} for v in variants]
    (args.output/"screen.json").write_text(json.dumps(summary,indent=2))
    score,brot,c,name,table,pp,best,metrics=variants[0]
    candidate=args.output/"candidate"
    candidate.mkdir(exist_ok=False)
    np.savez(candidate/"submission.npz",**pp,tree_edges=edges)
    for k, circuit in enumerate(family(table,brot,best["j"],best["split"])):
        circuit.to_file(candidate/f"angle_k_{k}.kmb",format="kmb")
    receipt=verify(candidate, salt="quantum-circuit-local-v1",shots_per_address=64)
    if receipt["status"]!="PASS": raise RuntimeError("native verifier rejected candidate")
    receipt["improvement"]=REF3/float(receipt["score"])
    (args.output/"native.json").write_text(json.dumps(receipt,indent=2,default=float))
    print(json.dumps(receipt,indent=2,default=float))

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--verifiers",type=Path,required=True)
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--input",type=Path)
    p.add_argument("--output",type=Path,default=Path("runs/b3"))
    p.add_argument("--precisions",type=int,nargs="+",default=[12])
    p.add_argument("--c-values",type=int,nargs="+")
    a=p.parse_args()
    if a.smoke: smoke(a.verifiers)
    else: experiment(a)
if __name__=="__main__":
    main()

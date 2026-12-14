"""B3 exact cross-address-block quotient and incumbent shape audit.

This does not change the verifier or physical Hamiltonian. Every quotient
oracle is an exact XOR for arbitrary output words. Select a new circuit
only if its measured resource cost is lower; verify the finalist natively.
"""
import argparse
import math
from pathlib import Path
import sys
import numpy as np
from src.benchmark3_rank_rom import bits, deltas, factor_block, eval_block, block_plans, plan_cost, workspace, compile_circuit, compress_c
from src.benchmark3_sparse_pairs import packed_rows, trie_plan, trie_cost, eval_trie
from src.benchmark3_refit import KEYS, REF3, emit, rotate_params

INCUMBENT = 2653209223.166651
SOURCE_HASH = "6c1d03a197e717c81752104b0c69c10d2073028b9a94e4214559a71f9414604b"
TARGET = REF3 / 10

def quotient(values, limit):
    """Exact GF(2) row-space basis and coordinates, or reject above limit."""
    pivots, basis, coords = {}, [], []
    for val in values:
        v, c = int(val), 0
        while v:
            p = v.bit_length()-1
            if p not in pivots:
                if len(basis) >= limit:
                    return None
                i = len(basis)
                pivots[p] = v, i
                basis.append(v)
                c ^= 1 << i
                break
            u, i = pivots[p]
            v ^= u
            c ^= 1 << i
        coords.append(c)
    return basis, coords

def quotient_plan(rows, n, width, s):
    """All high blocks share the same basis of complete low truth tables."""
    h = n-s
    if not 1 <= s < n:
        return None
    low = 1 << s
    mon = low-s-1
    avail = 128 - n - width - max(0,h-1) - mon - 2
    if avail < 1:
        return None
    padded = list(rows)+[0]*((1<<n)-len(rows))
    blocks = [sum(v << (width*k) for k,v in enumerate(padded[i:i+low]))
              for i in range(0,len(padded),low)]
    # One unconditional low-address table plus high-controlled XOR differences.
    best = None
    mask = (1<<width)-1
    for base in (0, blocks[0]):
        q = quotient((v^base for v in blocks), avail)
        if q is None:
            continue
        basis, coords = q
        decode = lambda v: factor_block([(v>>(width*k))&mask for k in range(low)])
        unconditional = decode(base)
        plans = [decode(v) for v in basis]
        node = trie_plan(coords,h)
        t = mon + 2*trie_cost(node) + sum(len(p[1]) for p in plans)
        qubits = n+width+max(0,h-1)+len(basis)+mon+2
        plan = dict(kind="quotient",s=s,t=t,q=qubits,node=node,plans=plans,base=unconditional)
        if best is None or (t,qubits)<(best["t"],best["q"]):
            best = plan
    return best

def eval_quotient(plan, a, n):
    s=plan["s"]
    lo=a&((1<<s)-1)
    coeff=eval_trie(plan["node"],a>>s,n-s)
    value=eval_block(plan["base"],lo)
    for i in bits(coeff):
        value ^= eval_block(plan["plans"][i],lo)
    return value

def compile_quotient(delta, brot, plan):
    import kickmix as km
    n=(len(delta)-1).bit_length();j=delta.shape[1]
    s=plan["s"];h=n-s
    b=km.CircuitBuilder()
    addr=b.create_quantum_register(n,"selection")
    out=[q for i in range(j) for q in b.create_quantum_register(brot,f"word_{i}")]
    alloc=lambda k:list(b.alloc_qubits(k)) if k else []
    scratch=alloc(h-1)
    coeff=alloc(len(plan["plans"]))
    extra=alloc((1<<s)-s-1)
    p,g=alloc(2)
    mono={1<<i:addr[i] for i in range(s)}
    hist=[]
    for m in range(1,1<<s):
        if m.bit_count()<2:continue
        l=m&-m
        x,y,z=mono[m^l],mono[l],extra[len(hist)]
        b.init_and(x,y,z);mono[m]=z;hist.append((x,y,z))
    def fan(ctrl,mask,targets):
        for i in bits(mask):
            if ctrl is None:b.x(targets[i])
            else:b.cx(ctrl,targets[i])
    def walk(node,ctrl,level):
        if node is None:return
        m,l,r=node
        fan(ctrl,m,coeff)
        if l is None and r is None:return
        q=addr[s+level]
        if ctrl is None:
            if l is not None:b.x(q);walk(l,q,level-1);b.x(q)
            if r is not None:walk(r,q,level-1)
            return
        t=scratch[h-2-level]
        if l is not None:
            b.x(q);b.init_and(ctrl,q,t);b.x(q)
            walk(l,t,level-1)
            if r is not None:
                b.cx(ctrl,t);walk(r,t,level-1);b.del_and(ctrl,q,t)
            else:b.x(q);b.del_and(ctrl,q,t);b.x(q)
        elif r is not None:
            b.init_and(ctrl,q,t);walk(r,t,level-1);b.del_and(ctrl,q,t)
    def apply(ctrl,lowplan):
        c,terms=lowplan
        fan(ctrl,c,out)
        for poly,mask in terms:
            qs=[mono[m] for m in bits(poly)]
            if ctrl is None:
                for q in qs:fan(q,mask,out)
                continue
            a=qs[0] if len(qs)==1 else p
            if len(qs)>1:
                for q in qs:b.cx(q,p)
            b.init_and(ctrl,a,g);fan(g,mask,out);b.del_and(ctrl,a,g)
            if len(qs)>1:
                for q in reversed(qs):b.cx(q,p)
    walk(plan["node"],None,h-1)
    apply(None,plan["base"])
    for c,lowplan in zip(coeff,plan["plans"]):apply(c,lowplan)
    walk(plan["node"],None,h-1)
    for x,y,z in reversed(hist):b.del_and(x,y,z)
    cc=b.finish_circuit()
    assert cc.num_qubits<=128
    assert cc.operation_statistics().num_toffoli_like==plan["t"]
    return cc

def best_batch(delta,p):
    n=(len(delta)-1).bit_length();width=delta.shape[1]*p
    rows=packed_rows(delta,p)
    options=[]
    for s in range(min(6,n)):
        q=workspace(n,width,s)
        if q<=128:
            options.append(dict(kind="local",s=s,q=q,t=plan_cost(block_plans(delta,p,s),n,s)))
    for s in range(1,min(7,n)):
        q=quotient_plan(rows,n,width,s)
        if q is not None:
            options.append(q)
    return min(options,key=lambda x:(x["t"],x["q"]))

def compile_batch(delta,p,plan):
    if plan["kind"]=="local":return compile_circuit(delta,p,plan["s"])
    return compile_quotient(delta,p,plan)

def smoke():
    from dfthcsos.scoreinfra.circuits import recover_words_from_circuits
    rng=np.random.default_rng(51)
    for n,s,p,j in [(6,2,4,2),(7,3,5,3),(8,2,4,3)]:
        # Nonconstant shared complete low tables with different high coefficients.
        A=1<<n;L=1<<s
        a=rng.integers(0,1<<p,(L,j*2))
        v=rng.integers(0,1<<p,(3,L,j*2))
        words=np.tile(a,(A//L,1))
        for i in range(A//L):
            for k in range(3):
                if (i>>k)&1:words[i*L:(i+1)*L]^=v[k]
        ds=deltas(words,j)
        plans=[quotient_plan(packed_rows(d,p),n,j*p,s) for d in ds]
        assert all(q is not None for q in plans)
        for d,q in zip(ds,plans):
            assert [eval_quotient(q,i,n) for i in range(A)]==packed_rows(d,p)
        cs=[compile_quotient(d,p,q) for d,q in zip(ds,plans)]
        got,_,t=recover_words_from_circuits(cs,num_vectors=A,num_angles=2*j,shots_per_address=64,seed=81)
        np.testing.assert_array_equal(got,words)
        assert t==2*sum(q["t"] for q in plans)
    print("Cross-block quotient native synthetic smoke PASS",flush=True)

def resource_audit(heuristic_costs,lam,out):
    # Necessary PSD-rank bound from the existing benchmark investigation.
    # Do not interpret these resource budgets as feasible factorization shapes.
    rows=[]
    for R,B,C in [(65,60,32),(65,60,24),(65,60,16),(65,60,8),
                  (65,60,5),(65,32,8),(65,24,8),(48,24,8),
                  (48,32,8),(32,32,12)]:
        if min(R*B,R*C)<290:continue
        for p in (10,9,8,7):
            h=heuristic_costs(76,R,B,C,p)
            n=(76+R*B-1).bit_length()
            for j in range(1,min(75,(128-2*n+1)//p)+1):
                Q=h["persistent_qubits"]+j*p+max(h["temporary_qubits"],n-1)
                dense=2*(76+R*B-2)*math.ceil(75/j)
                budget=TARGET/(lam*Q)-h["toffoli"]
                rows.append(dict(shape=[R,B,C],brot=p,j=j,Q=Q,heuristic_T=h["toffoli"],
                                 temporary=h["temporary_qubits"],lookup_budget=budget,
                                 dense_score=lam*Q*(dense+h["toffoli"]),
                                 zero_lookup_score=lam*Q*h["toffoli"]))
    emit(out,{"assumed_lambda":lam,"target":TARGET,"necessary_rank":290,
              "best_dense_designs":sorted(rows,key=lambda x:x["dense_score"])[:30],
              "all":rows,"note":"Necessary budget only; realignment and chemistry feasibility not established."})

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--verifiers",type=Path,required=True)
    p.add_argument("--incumbent",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args();sys.path.insert(0,str(a.verifiers))
    from dfthcsos.verify import load_inputs,evaluate_words,heuristic_costs,passes_accuracy,verify
    from dfthcsos.scoreinfra.circuits import load_circuits,recover_words_from_circuits,submission_sha256
    from dfthcsos.example_submission.angle_k_reference_circuit import build_angle_k_family
    a.output.mkdir(parents=True,exist_ok=True)
    smoke()
    with np.load(a.incumbent/"submission.npz",allow_pickle=False) as f:
        pp={k:np.array(f[k]) for k in KEYS}
        ed=np.array(f["tree_edges"])
    cs=load_circuits(a.incumbent)
    assert submission_sha256(cs,a.incumbent/"submission.npz",ed)==SOURCE_HASH,"Unexpected source artifact"
    inp=load_inputs(pp);n=inp.num_orbitals
    words,layout,t=recover_words_from_circuits(cs,num_vectors=inp.num_vectors,num_angles=n-1,shots_per_address=64,seed=103)
    p=layout.brot
    base=evaluate_words(inp,words,ed,p)
    assert passes_accuracy(base)
    assert abs(t-63584)<1e-8
    resource_audit(heuristic_costs,float(base["lambda_eff"]),a.output/"budget.json")
    print("Verified source angle table recovered",flush=True)
    # Exact Hamiltonian table: compare globally shared quotient against local
    # rank plans independently per batch. Include official reference as control.
    synth=[]
    for j in range(1,min(words.shape[1],(128-2*((len(words)-1).bit_length())+1)//p)+1):
        ds=deltas(words,j);plans=[best_batch(d,p) for d in ds]
        T=2*sum(q["t"] for q in plans);width=j*p;nb=(len(words)-1).bit_length()
        tmp=max(q["q"]-nb-width for q in plans)
        synth.append(dict(j=j,T=T,temp=tmp,kind="hybrid",quotient_batches=sum(q["kind"]=="quotient" for q in plans)))
        synth.append(dict(j=j,T=2*(len(words)-2)*len(ds),temp=nb-1,kind="reference",quotient_batches=0))
    emit(a.output/"lookup.json",synth)
    # Screen only on the already verified angle table. No new high-dimensional
    # nonlinear fits. C truncation is the joint SVD of weights and offsets.
    candidates=[];screen=[]
    for C in (32,24,16,8,5):
        q=pp if C==32 else compress_c(pp,C)
        for rounds in (0,5) if C==32 else (0,):
            qq=q if rounds==0 else rotate_params(q,rounds)
            m=base if C==32 and not rounds else evaluate_words(load_inputs(qq),words,ed,p)
            row=dict(C=C,rotation_rounds=rounds,metrics=m,accuracy_pass=bool(passes_accuracy(m)))
            if row["accuracy_pass"]:
                h=heuristic_costs(n,*qq["W"].shape,p)
                options=[]
                for v in synth:
                    Q=h["persistent_qubits"]+v["j"]*p+max(h["temporary_qubits"],v["temp"])
                    T=h["toffoli"]+v["T"]
                    options.append(dict(**v,Q=Q,total_T=T,predicted_score=float(m["lambda_eff"])*T*Q))
                selected=min(options,key=lambda x:x["predicted_score"])
                row.update(selected);candidates.append((row["predicted_score"],qq,row))
            screen.append(row);emit(a.output/"screen.json",screen)
    if not candidates:return
    score,qq,row=min(candidates,key=lambda x:x[0])
    emit(a.output/"selected.json",row)
    print("Best predicted score",score,"incumbent",INCUMBENT,flush=True)
    if score>=INCUMBENT:return
    j=row["j"]
    if row["kind"]=="reference":
        circuits=build_angle_k_family(words,p,j)
    else:
        ds=deltas(words,j)
        circuits=[compile_batch(d,p,best_batch(d,p)) for d in ds]
    actual_T=2*sum(c.operation_statistics().num_toffoli_like for c in circuits)
    assert actual_T==row["T"],(actual_T,row)
    dest=a.output/"candidate";dest.mkdir(exist_ok=False)
    np.savez(dest/"submission.npz",**qq,tree_edges=ed)
    for k,c in enumerate(circuits):c.to_file(dest/f"angle_k_{k}.kmb",format="kmb")
    receipt=verify(dest,salt="quantum-circuit-local-v1",shots_per_address=64)
    receipt["improvement"]=REF3/float(receipt["score"])
    emit(a.output/"native.json",receipt)
    assert receipt["status"]=="PASS"
    print("Native receipt",receipt,flush=True)

if __name__=="__main__":main()

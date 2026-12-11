"""Certified rank-42 GF(4096) products and sparse timestamped exception history.

GF(8^4) interpolation uses six finite points plus infinity. Each GF(8)
product uses six binary products. A complete basis-pair certificate
checks the resulting rank decomposition. The dynamic decoder replaces
the per-round extra-history flags with timestamped bounded stack slots.
"""
from functools import lru_cache
import argparse
from pathlib import Path
from . import benchmark2_rank45 as ar
from .benchmark2_tower_inverse import TowerBuilder
from .benchmark2_shared_inverse import Regular as RegularParent, Dynamic as DynamicParent, pair_tensor_selftest
from .benchmark2_fixed_pair_bm import selftest

@lru_cache(None)
def rank42():
    g=next(a for a in range(2,4096) if all(ar.power(a,4095//p)!=1 for p in (3,5,7,13)))
    u=ar.power(g,585)
    small=[1,u,ar.mul(u,u)]
    basis=[ar.mul(ar.power(g,j),x) for j in range(4) for x in small]
    c3,c12=ar.coordinates(small),ar.coordinates(basis)
    pts=sorted(c3)[:6]
    weights=[]
    for x in pts:
        w=1
        for y in pts:
            if x!=y:w=ar.mul(w,ar.mul(g^y,ar.power(x^y,4094)))
        weights.append(w)
    weights.append(ar.power(g,6)^ar.xor_sum(ar.mul(w,ar.power(x,6)) for w,x in zip(weights,pts)))
    masks=(1,2,4,3,5,6)
    leaf=(1^u^ar.power(u,2),ar.power(u,2)^u^ar.power(u,3),
          ar.power(u,4)^ar.power(u,2)^ar.power(u,3),u,ar.power(u,2),ar.power(u,3))
    evals=[]
    for b in range(12):
        c=c12[1<<b]
        coeff=[ar.xor_sum(x for i,x in enumerate(small) if c&(1<<(3*j+i))) for j in range(4)]
        evals.append([c3[ar.xor_sum(ar.mul(a,ar.power(x,j)) for j,a in enumerate(coeff))] for x in pts]+[c3[coeff[-1]]])
    terms=tuple((sum(((evals[b][j]&m).bit_count()%2)<<b for b in range(12)),ar.mul(w,z))
                for j,w in enumerate(weights) for m,z in zip(masks,leaf))
    assert len(terms)==42 and all(m and w for m,w in terms)
    for i in range(12):
        for j in range(12):
            assert ar.xor_sum(w for m,w in terms if m&(1<<i) and m&(1<<j))==ar.mul(1<<i,1<<j)
    return terms

class Rank42Tower(TowerBuilder):
    def ixor_gf2_mul(self,a,b,*,target,field,control=True):
        import kickmix as km
        if field.degree!=12:return super().ixor_gf2_mul(a,b,target=target,field=field,control=control)
        if control is False:return
        p=self.builder
        masked=None
        if control is not True and control is not None:
            masked=p.alloc_qubits(12);p.init_and(control,a,masked)
        left=a if masked is None else masked
        temp=p.alloc_qubits(3);x,y,z=temp
        for m,w in rank42():
            ar.parity(p,left,m,x);ar.parity(p,b,m,y)
            p.init_and(x,y,z)
            p.cx(z,km.array([target[i] for i in range(12) if w&(1<<i)]))
            p.del_and(x,y,z)
            ar.parity(p,b,m,y);ar.parity(p,left,m,x)
        p.free(temp)
        if masked is not None:p.del_and(control,a,masked);p.free(masked)

class Regular(RegularParent):
    def __init__(self,p,field):
        super().__init__(p,field);self.b=Rank42Tower(p)

class Dynamic(DynamicParent):
    def __init__(self,p,field):
        super().__init__(p,field);self.b=Rank42Tower(p)

    def tag_xor(self,ptr,extra,tags,k):
        p=self.p;sel=p.alloc_qubits(1)[0]
        for i,tag in enumerate(tags):
            p.flip_if_equal(ptr,i,target=sel,control=extra)
            for b,q in enumerate(tag):
                if (k+1)&(1<<b):p.cx(sel,q)
            p.flip_if_equal(ptr,i,target=sel,control=extra)
        p.free(sel)

    def top_extra(self,ptr,tags,k,extra):
        p=self.p
        for i,tag in enumerate(tags):
            p.flip_if_equal(ptr+tag,(i+1)|((k+1)<<len(ptr)),target=extra)

    def dynamic_bm(self,S,C,B,L,hist,ptr,swaps,tags,reverse=False):
        p=self.p;t=len(S)//2;cap=len(hist)
        for k in (range(2*t-1,-1,-1) if reverse else range(2*t)):
            hi=min(t,k//2+2)
            prev=swaps[k-1] if k else False
            swap=swaps[k]
            extra=p.alloc_qubits(1)[0]
            raw,d=p.alloc_qubits(12),p.alloc_qubits(12)
            active=p.alloc_qubits(1)[0]
            if reverse:
                self.top_extra(ptr,tags,k,extra)
                B=B[1:]+B[:1]
                self.degree_update(L,k,swap)
                p.isub(1,target=ptr,control=extra)
                self.tag_xor(ptr,extra,tags,k)
                self.stack_swap(d,ptr,extra,hist)
                self.masked_inverse_xor(B[-1],swap,d)
                self.regular_recover(C,B,prev,k,d)
                self.swap_shear(C,B,d,hi,swap)
                self.shear_c(C,B,d,hi)
                self.discrepancy(S,C,k,raw)
                p.cx(prev,active);p.cx(swap,active);p.cx(extra,active)
                p.del_and(active,raw,d)
                p.cx(extra,active);p.cx(swap,active);p.cx(prev,active)
                self.extra_flag(raw,prev,swap,ptr,cap,extra,True)
                self.swap_flag(raw,B,L,k,hi,prev,swap,True)
                self.erase_discrepancy(S,C,k,raw)
            else:
                self.discrepancy(S,C,k,raw)
                self.swap_flag(raw,B,L,k,hi,prev,swap)
                self.extra_flag(raw,prev,swap,ptr,cap,extra)
                p.cx(prev,active);p.cx(swap,active);p.cx(extra,active)
                p.init_and(active,raw,d)
                p.cx(extra,active);p.cx(swap,active);p.cx(prev,active)
                self.erase_discrepancy(S,C,k,raw)
                self.shear_c(C,B,d,hi)
                self.swap_shear(C,B,d,hi,swap)
                self.masked_inverse_xor(B[-1],swap,d)
                self.regular_recover(C,B,prev,k,d)
                self.stack_swap(d,ptr,extra,hist)
                self.tag_xor(ptr,extra,tags,k)
                p.iadd(1,target=ptr,control=extra)
                self.top_extra(ptr,tags,k,extra)
                self.degree_update(L,k,swap)
                B=B[-1:]+B[:-1]
            p.free(raw+d);p.free(active);p.free(extra)
        return B

    def build(self,S,E,borrow,cap,poly):
        p=self.p;t=len(S)//2
        C=[p.alloc_qubits(12) for _ in range(t+1)]
        B=[p.alloc_qubits(12) for _ in range(t+1)]
        L=p.alloc_qubits((t+1).bit_length())
        hist=[p.alloc_qubits(12) for _ in range(cap)]
        ptr=p.alloc_qubits(cap.bit_length())
        swaps=p.alloc_qubits(2*t)
        tags=[p.alloc_qubits((2*t).bit_length()) for _ in range(cap)]
        p.x(C[0][0]);p.x(B[0][0])
        with p.mark("bounded_exception_bm_forward"):
            B=self.dynamic_bm(S,C,B,L,hist,ptr,swaps,tags)
        if poly:
            flags=p.alloc_qubits(t)
            for j,f in enumerate(flags,1):
                p.flip_if_less_than(L,j,target=f);p.x(f)
            with p.mark("polynomial_inverse_phase"):
                self.polynomial_phase(S,C,E,flags,borrow)
            for j,f in enumerate(flags,1):
                p.x(f);p.flip_if_less_than(L,j,target=f)
            p.free(flags)
        else:
            self.evaluator(S,C);self.exact_phase(C,S[:t],E);self.evaluator(S,C,True)
        with p.mark("bounded_exception_bm_reverse"):
            B=self.dynamic_bm(S,C,B,L,hist,ptr,swaps,tags,True)
        p.x(C[0][0]);p.x(B[0][0])
        for w in C+B+hist+tags:p.free(w)
        p.free(L+ptr+swaps)

def build(m,n,mode,cap):
    import kickmix as km
    p=km.CircuitBuilder()
    S=[p.create_quantum_register(12,name=f"S{i}") for i in range(n)]
    E=[p.create_classical_register(12,name=f"E{i}") for i in range(m)]
    obj=(Dynamic if mode==3 else Regular)(p,km.GF2Field(12))
    obj.measurement_high=mode==3
    if mode==3:obj.build(S,E,True,cap,True)
    else:obj.build(S,E,True)
    return p.finish_circuit()

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--m",type=int,default=4095);p.add_argument("--n",type=int,default=70)
    p.add_argument("--block",type=int,choices=(0,3),default=0)
    p.add_argument("--slots",type=int,default=2)
    p.add_argument("--output",type=Path);p.add_argument("--algebra-only",action="store_true")
    a=p.parse_args()
    print("Certified binary product rank:",len(rank42()),flush=True)
    if a.algebra_only:pair_tensor_selftest();selftest();return
    c=build(a.m,a.n,a.block,a.slots)
    print("Native qubits",c.num_qubits,"operations",len(c),"Toffoli-like",c.operation_statistics().num_toffoli_like,flush=True)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    c.to_file(a.output,format="kmb")

if __name__=="__main__":main()

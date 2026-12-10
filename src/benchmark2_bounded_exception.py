"""Bounded-exception reversible BM with reconstructible common history.

Every swap and every immediately-following non-swap discrepancy is recovered
from the updated polynomials. Only nonzero discrepancies in longer gaps need
a saved field word. A bounded stack handles those rare gaps without using
one word per round. Degree and overflow guards preserve reversibility even
when the decoder's approximation budget is exceeded.
"""
from __future__ import annotations
import argparse
from pathlib import Path
from .benchmark2_polynomial_inverse import Decoder as Parent
from .benchmark2_fixed_pair_bm import selftest

class Decoder(Parent):
    def conjunction(self,controls,target,reverse=False):
        p=self.p
        chain=p.alloc_qubits(len(controls)-2)
        for i in range(len(chain)):
            p.init_and(controls[0] if i==0 else chain[i-1],controls[i+1],chain[i])
        a=chain[-1] if len(chain) else controls[0]
        if reverse:p.del_and(a,controls[-1],target)
        else:p.init_and(a,controls[-1],target)
        for i in range(len(chain)-1,-1,-1):
            p.del_and(controls[0] if i==0 else chain[i-1],controls[i+1],chain[i])
        p.free(chain)

    def discrepancy(self,S,C,k,d):
        p=self.p
        p.cx(S[k],d)
        # Two extra degree positions allow a single singular-pivot jump.
        for i in range(1,min(len(C)-1,(k+1)//2+2,k)+1):
            self.product(C[i],S[k-i],d)

    def erase_discrepancy(self,S,C,k,d):
        p=self.p
        mask=p.alloc_bits(12)
        p.hmr(d,mask);p.cz(S[k],mask)
        for i in range(1,min(len(C)-1,(k+1)//2+2,k)+1):
            p.gf2_phase_by_product(C[i],S[k-i],mask=mask,field=self.gf)
        p.free(mask)

    def swap_flag(self,raw,B,L,k,hi,prev,flag,reverse=False):
        p=self.p
        nz,space,upper,lower,no_prev=p.alloc_qubits(5)
        p.flip_if_equal(raw,0,target=nz);p.x(nz)
        p.flip_if_equal(B[-1]+B[0] if k else B[-1],0,target=space)
        p.flip_if_less_than(L,k//2+1,target=upper)
        p.flip_if_less_than(L,max(0,k+1-hi),target=lower);p.x(lower)
        p.x(no_prev);p.cx(prev,no_prev)
        self.conjunction([nz,space,upper,lower,no_prev],flag,reverse)
        p.cx(prev,no_prev);p.x(no_prev)
        p.x(lower);p.flip_if_less_than(L,max(0,k+1-hi),target=lower)
        p.flip_if_less_than(L,k//2+1,target=upper)
        p.flip_if_equal(B[-1]+B[0] if k else B[-1],0,target=space)
        p.x(nz);p.flip_if_equal(raw,0,target=nz)
        p.free([nz,space,upper,lower,no_prev])

    def extra_flag(self,raw,prev,swap,ptr,cap,flag,reverse=False):
        p=self.p
        nz,room,no_prev,no_swap=p.alloc_qubits(4)
        p.flip_if_equal(raw,0,target=nz);p.x(nz)
        p.flip_if_less_than(ptr,cap,target=room)
        p.x(no_prev);p.cx(prev,no_prev)
        p.x(no_swap);p.cx(swap,no_swap)
        self.conjunction([nz,room,no_prev,no_swap],flag,reverse)
        p.cx(swap,no_swap);p.x(no_swap)
        p.cx(prev,no_prev);p.x(no_prev)
        p.flip_if_less_than(ptr,cap,target=room)
        p.x(nz);p.flip_if_equal(raw,0,target=nz)
        p.free([nz,room,no_prev,no_swap])

    def stack_swap(self,d,ptr,extra,hist):
        p=self.p
        sel=p.alloc_qubits(1)[0]
        for i,w in enumerate(hist):
            p.flip_if_equal(ptr,i,target=sel,control=extra)
            p.cswap(sel,d,w)
            p.flip_if_equal(ptr,i,target=sel,control=extra)
        p.free(sel)

    def regular_recover(self,C,B,prev,k,d):
        # Before the current shift, B=z*C_old/d_prev.
        if k==0:return
        p=self.p
        dp=p.alloc_qubits(12)
        self.masked_inverse_xor(B[0],prev,dp)
        self.odd_recover(C,B,prev,dp,0 if k==1 else 1,d)
        self.masked_inverse_xor(B[0],prev,dp)
        p.free(dp)

    def degree_update(self,L,k,flag):
        p=self.p
        p.cx(flag,L)
        p.iadd((k+2)%(1<<len(L)),target=L,control=flag)

    def swap_shear(self,C,B,d,hi,swap):
        p=self.p
        sd=p.alloc_qubits(12)
        p.init_and(swap,d,sd)
        self.shear_b(C,B,sd,hi)
        p.del_and(swap,d,sd)
        p.free(sd)

    def dynamic_bm(self,S,C,B,L,hist,ptr,swaps,extras,reverse=False):
        p=self.p;t=len(S)//2;cap=len(hist)
        for k in (range(2*t-1,-1,-1) if reverse else range(2*t)):
            hi=min(t,k//2+2)
            prev=swaps[k-1] if k else False
            swap,extra=swaps[k],extras[k]
            raw,d=p.alloc_qubits(12),p.alloc_qubits(12)
            active=p.alloc_qubits(1)[0]
            if reverse:
                B=B[1:]+B[:1]
                self.degree_update(L,k,swap)
                p.isub(1,target=ptr,control=extra)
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
                p.iadd(1,target=ptr,control=extra)
                self.degree_update(L,k,swap)
                B=B[-1:]+B[:-1]
            p.free(raw+d);p.free(active)
        return B

    def build(self,S,E,borrow,cap,poly):
        p=self.p;t=len(S)//2
        C=[p.alloc_qubits(12) for _ in range(t+1)]
        B=[p.alloc_qubits(12) for _ in range(t+1)]
        L=p.alloc_qubits((t+1).bit_length())
        hist=[p.alloc_qubits(12) for _ in range(cap)]
        ptr=p.alloc_qubits(cap.bit_length())
        swaps=p.alloc_qubits(2*t);extras=p.alloc_qubits(2*t)
        p.x(C[0][0]);p.x(B[0][0])
        with p.mark("bounded_exception_bm_forward"):
            B=self.dynamic_bm(S,C,B,L,hist,ptr,swaps,extras)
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
            B=self.dynamic_bm(S,C,B,L,hist,ptr,swaps,extras,True)
        p.x(C[0][0]);p.x(B[0][0])
        for w in C+B+hist:p.free(w)
        p.free(L+ptr+swaps+extras)

def build(m,n,borrow,cap,poly):
    import kickmix as km
    p=km.CircuitBuilder()
    S=[p.create_quantum_register(12,name=f"S{i}") for i in range(n)]
    E=[p.create_classical_register(12,name=f"E{i}") for i in range(m)]
    Decoder(p,km.GF2Field(12)).build(S,E,borrow,cap,poly)
    return p.finish_circuit()

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--m",type=int,default=4095)
    p.add_argument("--n",type=int,default=70)
    p.add_argument("--block",type=int,default=1,help="1=borrowed polynomial phase, 0=dedicated, 2=exact Chien")
    p.add_argument("--slots",type=int,default=4)
    p.add_argument("--output",type=Path)
    p.add_argument("--algebra-only",action="store_true")
    a=p.parse_args()
    if a.algebra_only:selftest();return
    if a.slots<1: p.error("positive exception capacity required")
    c=build(a.m,a.n,a.block==1,a.slots,a.block!=2)
    print("Native qubits",c.num_qubits,"operations",len(c),"Toffoli-like",c.operation_statistics().num_toffoli_like,flush=True)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    c.to_file(a.output,format="kmb")

if __name__=="__main__":main()

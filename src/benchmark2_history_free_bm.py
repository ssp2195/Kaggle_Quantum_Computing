"""History-free regular-pair BM, independently derived from normalized B.

For a regular pair let C'=C+d B+o z C/d, B'=z^2 C/d.
At the beginning of pair j>0, B has zero z coefficient. The
new z coefficient of C' therefore determines o:
 o=d*(C'[1]+d*B'[3]).
For j=0, B=z and the extra term d must be included.
This removes the saved odd discrepancy words entirely. Guarding the
preconditions makes the update reversible even off the regular profile.
"""
from __future__ import annotations
import argparse
from pathlib import Path
from .benchmark2_fixed_pair_bm import Decoder as Parent, selftest
from . import benchmark2_rank45 as ar

class Decoder(Parent):
    def flag_parts2(self,d,B,j):
        p=self.p
        nz,space=p.alloc_qubits(2)
        p.flip_if_equal(d,0,target=nz);p.x(nz)
        if j:
            p.flip_if_equal(B[-1]+B[0],0,target=space)
        else:
            p.flip_if_equal(B[-1],0,target=space)
        return nz,space

    def clear_flag_parts2(self,d,B,j,nz,space):
        p=self.p
        p.flip_if_equal(B[-1]+B[0] if j else B[-1],0,target=space)
        p.x(nz);p.flip_if_equal(d,0,target=nz)
        p.free(nz);p.free(space)

    def odd_recover(self,C,B,flag,d,j,o):
        # B is the once-shifted polynomial from the even round.
        # d is effective (zero when inactive). Compute directly:
        # o=d*(C[1]+d*B[1]+(j==0 ? d : 0)).
        p=self.p
        a=p.alloc_qubits(12)
        p.cx(C[1],a)
        if j:self.product(d,B[1],a)
        else:p.cx(d,a)
        self.product(d,a,o)
        if j:self.product(d,B[1],a)
        else:p.cx(d,a)
        p.cx(C[1],a)
        p.free(a)

    def bm(self,S,C,B,history,flags,reverse=False):
        p=self.p;t=len(S)//2
        for j in (range(t-1,-1,-1) if reverse else range(t)):
            k=2*j;hi=j+1;flag=flags[j]
            raw,d,o=(p.alloc_qubits(12) for _ in range(3))
            if not reverse:
                self.discrepancy(S,C,k,raw)
                a,b=self.flag_parts2(raw,B,j)
                p.init_and(a,b,flag)
                self.clear_flag_parts2(raw,B,j,a,b)
                p.init_and(flag,raw,d)
                self.erase_discrepancy(S,C,k,raw)
                self.shear_c(C,B,d,hi)
                self.shear_b(C,B,d,hi)
                B=B[-1:]+B[:-1]
                # Compute odd discrepancy only into a temporary.
                self.discrepancy(S,C,k+1,raw)
                p.init_and(flag,raw,o)
                self.erase_discrepancy(S,C,k+1,raw)
                self.shear_c(C,B,o,hi)
                self.odd_recover(C,B,flag,d,j,o)
                self.masked_inverse_xor(B[0],flag,d)
                B=B[-1:]+B[:-1]
            else:
                B=B[1:]+B[:1]
                self.masked_inverse_xor(B[0],flag,d)
                self.odd_recover(C,B,flag,d,j,o)
                self.shear_c(C,B,o,hi)
                self.discrepancy(S,C,k+1,raw)
                p.del_and(flag,raw,o)
                self.erase_discrepancy(S,C,k+1,raw)
                B=B[1:]+B[:1]
                self.shear_b(C,B,d,hi)
                self.shear_c(C,B,d,hi)
                self.discrepancy(S,C,k,raw)
                p.del_and(flag,raw,d)
                a,b=self.flag_parts2(raw,B,j)
                p.del_and(a,b,flag)
                self.clear_flag_parts2(raw,B,j,a,b)
                self.erase_discrepancy(S,C,k,raw)
            p.free(raw+d+o)
        return B

    def root_and(self,sigma,chain,reverse=False):
        p=self.p
        p.x(sigma)
        if reverse:
            for i in range(10,-1,-1):
                p.del_and(sigma[0] if i==0 else chain[i-1],sigma[i+1],chain[i])
        else:
            for i in range(11):
                p.init_and(sigma[0] if i==0 else chain[i-1],sigma[i+1],chain[i])
        p.x(sigma)

    def exact_phase(self,C,W,E):
        # Keep root-test AND scaffold for zero-Toffoli cleanup.
        p=self.p;gf=self.gf
        sigma,derivative,omega,located=(p.alloc_qubits(12) for _ in range(4))
        chain=p.alloc_qubits(11)
        flag=chain[-1]
        for j,mask in enumerate(E):
            self.values_xor(C,W,sigma,derivative,omega)
            self.root_and(sigma,chain)
            p.init_and(flag,omega,located)
            inv,sc=self.b.init_gf2_inverse_with_scaffold(derivative,field=gf)
            p.gf2_phase_by_product(located,inv,mask=mask,field=gf)
            self.b.del_gf2_inverse_with_scaffold(derivative,target=inv,scaffold=sc,field=gf)
            p.free(inv+sc)
            p.del_and(flag,omega,located)
            self.root_and(sigma,chain,reverse=True)
            self.values_xor(C,W,sigma,derivative,omega)
            if j+1<len(E):self.scale(C,W,1)
        self.scale(C,W,1-len(E))
        p.free(sigma+derivative+omega+located+chain)

    def build(self,S,E,block,slots):
        p=self.p;t=len(S)//2
        C=[p.alloc_qubits(12) for _ in range(t+1)]
        B=[p.alloc_qubits(12) for _ in range(t+1)]
        flags=p.alloc_qubits(t)
        p.x(C[0][0]);p.x(B[0][0])
        with p.mark("history_free_bm_forward"):B=self.bm(S,C,B,[],flags)
        with p.mark("triangular_evaluator"):self.evaluator(S,C)
        with p.mark("phase"):
            if block:self.bucket_phase(C,S[:t],E,block,slots)
            else:self.exact_phase(C,S[:t],E)
        with p.mark("triangular_evaluator_inverse"):self.evaluator(S,C,reverse=True)
        with p.mark("history_free_bm_reverse"):B=self.bm(S,C,B,[],flags,reverse=True)
        p.x(B[0][0]);p.x(C[0][0])
        for w in C+B:p.free(w)
        p.free(flags)

def build(m,n,block=0,slots=4):
    import kickmix as km
    p=km.CircuitBuilder()
    S=[p.create_quantum_register(12,name=f"S{i}") for i in range(n)]
    E=[p.create_classical_register(12,name=f"E{i}") for i in range(m)]
    Decoder(p,km.GF2Field(12)).build(S,E,block,slots)
    return p.finish_circuit()

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--m",type=int,default=4095)
    p.add_argument("--n",type=int,default=70)
    p.add_argument("--block",type=int,default=0)
    p.add_argument("--slots",type=int,default=4)
    p.add_argument("--output",type=Path)
    p.add_argument("--algebra-only",action="store_true")
    a=p.parse_args()
    if a.algebra_only:selftest();return
    if not a.output:p.error("--output required")
    c=build(a.m,a.n,a.block,a.slots)
    print("Native qubits",c.num_qubits,"operations",len(c),"Toffoli-like",c.operation_statistics().num_toffoli_like,flush=True)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    c.to_file(a.output,format="kmb")

if __name__=="__main__":main()

"""Packed regular Euclid decoder with in-register continuant synthesis.

The quotient slots of the two shrinking remainder registers are converted
reversibly into the two growing Bezout continuants. No separate locator or
BM history bank is needed. The final remainder is already the evaluator.
Borrowed phase workspace is cleaned using the determinant relation
F*C + Omega*B = z**n, and is restored after phase computation.

Regular-degree Euclid can halt early on exceptional inputs; the native
verifier, not a profile assumption, decides the score.
"""
from __future__ import annotations
import argparse
from pathlib import Path
from .benchmark2_shifted_inverse import Regular as Parent
from .benchmark2_fast_convolution import FastConvolution
from .benchmark2_fixed_pair_bm import selftest

class Decoder(Parent):
    def linear_product(self,q0,q1,A,B):
        # (q0+q1*z)*A via 3 products per two adjacent coefficients.
        p=self.p;gf=self.gf
        qs,a,z=(p.alloc_qubits(12) for _ in range(3))
        p.cx(q0,qs);p.cx(q1,qs)
        for j in range(0,len(A)-1,2):
            self.product(q0,A[j],z)
            p.cx(z,B[j]);p.cx(z,B[j+1])
            p.del_gf2_mul(q0,A[j],target=z,field=gf)
            self.product(q1,A[j+1],z)
            p.cx(z,B[j+1]);p.cx(z,B[j+2])
            p.del_gf2_mul(q1,A[j+1],target=z,field=gf)
            p.cx(A[j],a);p.cx(A[j+1],a)
            self.product(qs,a,B[j+1])
            p.cx(A[j+1],a);p.cx(A[j],a)
        if len(A)%2:
            j=len(A)-1
            self.product(q0,A[j],B[j]);self.product(q1,A[j],B[j+1])
        p.cx(q1,qs);p.cx(q0,qs);p.free(qs+a+z)

    def quotient(self,F,G,df,dg,flag,q0,q1,clear=False):
        # Recover or clear the two leading quotient coefficients using
        # one shared inverse. F still holds the pre-division remainder.
        p=self.p;gf=self.gf
        inv,sc=self.b.init_gf2_inverse_with_scaffold(G[dg],field=gf)
        mi=p.alloc_qubits(12);p.init_and(flag,inv,mi)
        if not clear:self.product(F[df],mi,q1)
        num=p.alloc_qubits(12);p.cx(F[dg],num)
        if dg:self.product(q1,G[dg-1],num)
        if clear:p.del_gf2_mul(num,mi,target=q0,field=gf)
        else:self.product(num,mi,q0)
        p.cx(F[dg],num)
        if dg:p.del_gf2_mul(q1,G[dg-1],target=num,field=gf)
        p.free(num)
        if clear:p.del_gf2_mul(F[df],mi,target=q1,field=gf)
        p.del_and(flag,inv,mi);p.free(mi)
        self.b.del_gf2_inverse_with_scaffold(G[dg],target=inv,scaffold=sc,field=gf)
        p.free(inv+sc)

    def division(self,F,G,df,dg,flag,reverse=False):
        p=self.p
        q0,q1=p.alloc_qubits(12),p.alloc_qubits(12)
        if reverse:
            p.cswap(flag,q1,F[df]);p.cswap(flag,q0,F[dg])
            self.linear_product(q0,q1,G[:dg+1],F[:df+1])
            self.quotient(F,G,df,dg,flag,q0,q1,True)
        else:
            self.quotient(F,G,df,dg,flag,q0,q1)
            self.linear_product(q0,q1,G[:dg+1],F[:df+1])
            p.cswap(flag,q1,F[df]);p.cswap(flag,q0,F[dg])
        p.free(q0+q1)

    def main_eea(self,F,G,af,reverse=False):
        n=len(G);t=n//2
        records=[]
        f,g=F,G
        for i in range(t):
            records.append((f,g,n-i,n-i-1,af[i],True if i==0 else af[i-1]))
            f,g=g,f
        for f,g,df,dg,flag,prev in (reversed(records) if reverse else records):
            if reverse:
                self.division(f,g,df,dg,flag,True)
                self.leading_flag(g[dg],prev,flag,True)
            else:
                self.leading_flag(g[dg],prev,flag)
                self.division(f,g,df,dg,flag)
        return records

    def continuants(self,records,one,reverse=False):
        p=self.p
        A=[one];B=[]
        todo=[]
        for i,(f,g,df,dg,flag,prev) in enumerate(records):
            B=B+[f[dg],f[df]]
            if i:todo.append((A,B,i,flag))
            A,B=B,A
        for A0,B0,i,flag in (reversed(todo) if reverse else todo):
            q0,q1=p.alloc_qubits(12),p.alloc_qubits(12)
            if reverse:
                self.quotient(B0,A0,i+1,i,flag,q0,q1)
                self.linear_product(q0,q1,A0,B0)
                p.cswap(flag,q0,B0[i]);p.cswap(flag,q1,B0[i+1])
            else:
                p.cswap(flag,q0,B0[i]);p.cswap(flag,q1,B0[i+1])
                self.linear_product(q0,q1,A0,B0)
                self.quotient(B0,A0,i+1,i,flag,q0,q1,True)
            p.free(q0+q1)
        # Recompute layout pointers independently of the execution loop.
        A=[one];B=[]
        for f,g,df,dg,flag,prev in records:
            B=B+[f[dg],f[df]];A,B=B,A
        return (B,A) if len(records)%2 else (A,B)  # even, odd

    def mask_B_prod(self,B,W,F,af):
        p=self.p;gf=self.gf
        tmp=p.alloc_qubits(12)
        for j in range(len(F)):
            p.init_and(af[j],B[j],tmp)
            for i in range(len(F)-j):self.product(tmp,W[i],F[i+j])
            p.del_and(af[j],B[j],tmp)
        p.free(tmp)

    def det_workspace(self,C,B,W,F,af,reverse=False):
        p=self.p;gf=self.gf
        safe=p.alloc_qubits(12);zero=p.alloc_qubits(1)[0]
        p.cx(C[0],safe);p.flip_if_equal(C[0],0,target=zero);p.cx(zero,safe[0])
        inv,sc=self.b.init_gf2_inverse_with_scaffold(safe,field=gf)
        # Normalize coefficients except C[0], which is not used by the
        # unit-diagonal triangular transform.
        for w in C[1:]+B:self.field_scale(w,inv,safe)
        if reverse:
            self.mask_B_prod(B,W,F,af)
            self.triangular(C,F,0,len(F),True)
        elif self.measurement_det:
            masks=[p.alloc_bits(12) for _ in F]
            for i in range(len(F)-1,-1,-1):
                p.hmr(F[i],masks[i])
                for j in range(1,i+1):
                    p.gf2_phase_by_product(C[j],F[i-j],mask=masks[i],field=gf)
            tmp=p.alloc_qubits(12)
            for j in range(len(F)):
                p.init_and(af[j],B[j],tmp)
                for i in range(len(F)-j):
                    p.gf2_phase_by_product(tmp,W[i],mask=masks[i+j],field=gf)
                p.del_and(af[j],B[j],tmp)
            p.free(tmp)
            for m in masks:p.free(m)
        else:
            self.triangular(C,F,0,len(F))
            self.mask_B_prod(B,W,F,af)
        for w in C[1:]+B:self.field_scale(w,safe,inv)
        self.b.del_gf2_inverse_with_scaffold(safe,target=inv,scaffold=sc,field=gf)
        p.free(inv+sc)
        p.cx(zero,safe[0]);p.flip_if_equal(C[0],0,target=zero);p.cx(C[0],safe)
        p.free(safe);p.free(zero)

    # The packed Euclid remainder is already Omega; its other low words
    # have been cleaned by the determinant relation before calling phase.
    def evaluator(self,S,C,reverse=False):pass
    def eliminate_high(self,S,C,reverse=False):pass

    def build(self,S,E,measurement_det):
        import kickmix as km
        p=self.p;n=len(S);t=n//2
        self.measurement_det=measurement_det
        F=[p.alloc_qubits(12) for _ in range(n+1)]
        p.x(F[-1][0])
        af=p.alloc_qubits(t)
        one=p.alloc_qubits(12);pad=p.alloc_qubits(12);p.x(one[0])
        with p.mark("packed_main_eea"):
            rec=self.main_eea(F,S,af)
            even,odd=self.continuants(rec,one)
        if len(even)<t+1:even=even+[pad]
        if len(odd)<t+1:odd=odd+[pad]
        assert len(even)==len(odd)==t+1
        parity=p.alloc_qubits(1)[0]
        p.cx(af,parity)
        def canonicalize():
            p.cswap(parity,km.array([q for w in even for q in w]),
                    km.array([q for w in odd for q in w]))
            p.cswap(parity,km.array([q for w in S[:t] for q in w]),
                    km.array([q for w in F[:t] for q in w]))
        canonicalize()
        with p.mark("determinant_workspace"):
            self.det_workspace(even,odd,S[:t],F[:t],af)
        with p.mark("packed_polynomial_inverse"):
            self.polynomial_phase(S[:t]+F[:t],even,E,af,True)
        with p.mark("restore_determinant_workspace"):
            self.det_workspace(even,odd,S[:t],F[:t],af,True)
        canonicalize();p.cx(af,parity);p.free(parity)
        with p.mark("packed_main_eea_reverse"):
            self.continuants(rec,one,True)
            self.main_eea(F,S,af,True)
        p.x(one[0]);p.free(one+pad+af)
        p.x(F[-1][0])
        for w in F:p.free(w)

def build(m,n,measurement_det):
    import kickmix as km
    p=km.CircuitBuilder()
    S=[p.create_quantum_register(12,name=f"S{i}") for i in range(n)]
    E=[p.create_classical_register(12,name=f"E{i}") for i in range(m)]
    Decoder(p,km.GF2Field(12)).build(S,E,measurement_det)
    return p.finish_circuit()

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--m",type=int,default=4095)
    p.add_argument("--n",type=int,default=70)
    p.add_argument("--block",type=int,default=0)
    p.add_argument("--slots",type=int,default=2)
    p.add_argument("--output",type=Path)
    p.add_argument("--algebra-only",action="store_true")
    a=p.parse_args()
    if a.algebra_only:selftest();return
    c=build(a.m,a.n,bool(a.block))
    print("Native qubits",c.num_qubits,"operations",len(c),"Toffoli-like",c.operation_statistics().num_toffoli_like,flush=True)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    c.to_file(a.output,format="kmb")

if __name__=="__main__":main()

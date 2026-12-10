"""Polynomial-inverse phase stage for DQI.

Write locator C=A^2+z D^2 over characteristic two. At a nonzero
root, A^2=z D^2. Align A,D by monomial shifts and solve a small
Bezout problem with packed quotient storage. If U A'+V D'=c z^k,
and k is the common alignment shift, then at roots
  1/C' = (z^(2*(a-k)+1) U^2 + V^2)/c^2.
Only the final root test and a bilinear phase product are needed per
position. The regular-degree EEA is an approximate algorithm on
off-profile inputs; all operations restore the input exactly.
"""
from __future__ import annotations
import argparse
from pathlib import Path
from .benchmark2_history_free_bm import Decoder as Parent
from .benchmark2_tower_inverse import frobenius_xor
from .benchmark2_fixed_pair_bm import selftest
from . import benchmark2_rank45 as ar

class Decoder(Parent):
    def pow_inplace(self,w,exp,inv_exp):
        p=self.p
        tmp=p.alloc_qubits(12)
        frobenius_xor(p,w,tmp,exp)
        p.swap(w,tmp)
        frobenius_xor(p,w,tmp,inv_exp)
        p.free(tmp)

    def rotations(self,words,shift,reverse=False):
        import kickmix as km
        p=self.p
        for i in range(12):
            lane=km.array([w[i] for w in words])
            (p.right_rotate if reverse else p.left_rotate)(lane,shift)

    def alignment(self,C,flags):
        p=self.p
        h=(len(C)-1)//2
        A=C[::2];D=C[1::2]
        extra=[]
        while len(A)<h+2:
            w=p.alloc_qubits(12);extra.append(w);A.append(w)
        while len(D)<h+1:
            w=p.alloc_qubits(12);extra.append(w);D.append(w)
        wt=p.alloc_qubits((len(flags)+1).bit_length())
        a=p.alloc_qubits(len(wt));b=p.alloc_qubits(len(wt))
        for f in flags:p.iadd(1,target=wt,control=f)
        p.iadd(h+1,target=a)
        p.isub(wt[1:],target=a)
        p.cx(a,b)
        p.isub(1,target=b,control=wt[0])
        return A,D,extra,wt,a,b

    def align(self,A,D,a,b,reverse=False):
        if reverse:
            self.rotations(D,b,True);self.rotations(A,a,True)
            for w in A+D:self.pow_inplace(w,2,2048)
        else:
            for w in A+D:self.pow_inplace(w,2048,2)
            self.rotations(A,a);self.rotations(D,b)

    def ratio(self,a,b,flag,q,clear=False):
        p=self.p;gf=self.gf
        r,sc=self.b.init_gf2_div_with_scaffold(a,b,field=gf)
        if clear:p.del_and(flag,r,q)
        else:p.init_and(flag,r,q)
        self.b.del_gf2_div_with_scaffold(a,b,target=r,scaffold=sc,field=gf)
        p.free(r+sc)

    def leading_flag(self,w,prev,f,reverse=False):
        p=self.p;nz=p.alloc_qubits(1)[0]
        p.flip_if_equal(w,0,target=nz);p.x(nz)
        if reverse:p.del_and(prev,nz,f)
        else:p.init_and(prev,nz,f)
        p.x(nz);p.flip_if_equal(w,0,target=nz);p.free(nz)

    def division(self,F,G,df,dg,flag,reverse=False):
        p=self.p
        for shift in ((0,1) if reverse else (1,0)):
            index=dg+shift
            assert index<=df
            q=p.alloc_qubits(12)
            if reverse:
                p.cswap(flag,q,F[index])
                for j in range(dg+1):self.product(q,G[j],F[j+shift])
                self.ratio(F[index],G[dg],flag,q,True)
            else:
                self.ratio(F[index],G[dg],flag,q)
                for j in range(dg+1):self.product(q,G[j],F[j+shift])
                p.cswap(flag,q,F[index])
            p.free(q)

    def eea(self,A,D,af,reverse=False):
        h=len(D)-1
        F,G=A,D
        records=[]
        for i in range(h+1):
            records.append((F,G,h+1-i,h-i,af[i],True if i==0 else af[i-1]))
            F,G=G,F
        for F0,G0,df,dg,flag,prev in (reversed(records) if reverse else records):
            if reverse:
                self.division(F0,G0,df,dg,flag,True)
                self.leading_flag(G0[dg],prev,flag,True)
            else:
                self.leading_flag(G0[dg],prev,flag)
                self.division(F0,G0,df,dg,flag)
        return records,F

    def gcd_xor(self,records,finalF,c):
        p=self.p
        stop=p.alloc_qubits(1)[0]
        for F,G,df,dg,flag,prev in records:
            p.x(flag);p.init_and(prev,flag,stop);p.x(flag)
            p.ccx(stop,F[df],c)
            p.x(flag);p.del_and(prev,flag,stop);p.x(flag)
        p.ccx(records[-1][4],finalF[0],c)
        p.free(stop)

    def cofactor(self,records,U,V,reverse=False):
        import kickmix as km
        p=self.p
        K=len(records)
        order=range(K) if reverse else range(K-1,-1,-1)
        for i in order:
            F,G,df,dg,flag,prev=records[i]
            q1,q0=p.alloc_qubits(12),p.alloc_qubits(12)
            p.init_and(flag,F[df],q1);p.init_and(flag,F[dg],q0)
            hi=K-1-i
            def swap():
                p.cswap(flag,km.array([q for w in U[:hi+2] for q in w]),
                        km.array([q for w in V[:hi+2] for q in w]))
            def shear():
                for j in range(hi+1):
                    self.product(q0,U[j],V[j])
                    self.product(q1,U[j],V[j+1])
            if reverse:shear();swap()
            else:swap();shear()
            p.del_and(flag,F[dg],q0);p.del_and(flag,F[df],q1)
            p.free(q1+q0)

    def eliminate_high(self,S,C,reverse=False):
        t=len(S)//2
        for i in (range(t,len(S)) if reverse else range(len(S)-1,t-1,-1)):
            for j in range(1,t+1):self.product(C[j],S[i-j],S[i])

    def field_scale(self,w,f,fi):
        p=self.p
        tmp=p.alloc_qubits(12)
        self.product(w,f,tmp)
        p.swap(w,tmp)
        p.del_gf2_mul(w,fi,target=tmp,field=self.gf)
        p.free(tmp)

    def normalize(self,W,c,reverse=False):
        p=self.p
        zero=p.alloc_qubits(1)[0]
        p.flip_if_equal(c,0,target=zero)
        safe=p.alloc_qubits(12);p.cx(c,safe);p.cx(zero,safe[0])
        inv,sc=self.b.init_gf2_inverse_with_scaffold(safe,field=self.gf)
        f,fi=p.alloc_qubits(12),p.alloc_qubits(12)
        frobenius_xor(p,inv,f,2);frobenius_xor(p,safe,fi,2)
        for w in W:
            self.field_scale(w,fi if reverse else f,f if reverse else fi)
        frobenius_xor(p,safe,fi,2);frobenius_xor(p,inv,f,2)
        p.free(f+fi)
        self.b.del_gf2_inverse_with_scaffold(safe,target=inv,scaffold=sc,field=self.gf)
        p.free(inv+sc)
        p.cx(zero,safe[0]);p.cx(c,safe);p.free(safe)
        p.flip_if_equal(c,0,target=zero);p.free(zero)

    def linear_phase(self,C,W,U,V,E,parity):
        p=self.p;gf=self.gf
        import kickmix as km
        for b in range(12):
            p.left_rotate(km.array([w[b] for w in U]),1,control=parity)
        for w in U+V:self.pow_inplace(w,2,2048)
        sigma,omega,invword,located=(p.alloc_qubits(12) for _ in range(4))
        chain=p.alloc_qubits(11);flag=chain[-1]
        words=[(i,w) for i,w in enumerate(C)]+[(i,w) for i,w in enumerate(W)]
        words += [(2*i+1,w) for i,w in enumerate(U)]+[(2*i,w) for i,w in enumerate(V)]
        def scale(steps):
            for i,w in words:
                f=gf.pow(gf.primitive_element,(-i*steps)%4095)
                if f!=1:p.gf2_imul(f,target=w,field=gf)
        def sums():
            for w in C:p.cx(w,sigma)
            for w in W:p.cx(w,omega)
            for w in U+V:p.cx(w,invword)
        for j,mask in enumerate(E):
            sums()
            self.root_and(sigma,chain)
            p.init_and(flag,omega,located)
            p.gf2_phase_by_product(located,invword,mask=mask,field=gf)
            p.del_and(flag,omega,located)
            self.root_and(sigma,chain,True)
            sums()
            if j+1<len(E):scale(1)
        scale(1-len(E))
        p.free(sigma+omega+invword+located+chain)
        for w in U+V:self.pow_inplace(w,2048,2)
        for b in range(12):
            p.right_rotate(km.array([w[b] for w in U]),1,control=parity)

    def polynomial_phase(self,S,C,E,flags,borrow):
        p=self.p;t=len(S)//2
        if borrow:self.eliminate_high(S,C)
        self.evaluator(S,C)
        A,D,pad,wt,a,b=self.alignment(C,flags)
        K=len(D);size=K+1
        pool=S[t:] if borrow else []
        extra=[]
        while len(pool)<2*size:
            w=p.alloc_qubits(12);extra.append(w);pool.append(w)
        U,V=pool[:size],pool[size:2*size]
        c=p.alloc_qubits(12)
        af=p.alloc_qubits(K)
        p.x(U[0][0])
        self.align(A,D,a,b)
        rec,F=self.eea(A,D,af)
        self.gcd_xor(rec,F,c)
        self.cofactor(rec,U,V)
        self.eea(A,D,af,True)
        self.align(A,D,a,b,True)
        self.normalize(S[:t],c)
        self.linear_phase(C,S[:t],U,V,E,wt[0])
        self.normalize(S[:t],c,True)
        self.align(A,D,a,b)
        rec,F=self.eea(A,D,af)
        self.cofactor(rec,U,V,True)
        self.gcd_xor(rec,F,c)
        self.eea(A,D,af,True)
        self.align(A,D,a,b,True)
        p.x(U[0][0])
        p.free(c+af)
        for w in extra+pad:p.free(w)
        p.iadd(1,target=b,control=wt[0]);p.cx(a,b)
        p.iadd(wt[1:],target=a);p.isub(t//2+1,target=a)
        for f in reversed(flags):p.isub(1,target=wt,control=f)
        p.free(wt+a+b)
        self.evaluator(S,C,True)
        if borrow:self.eliminate_high(S,C,True)

    def build(self,S,E,borrow):
        p=self.p;t=len(S)//2
        C=[p.alloc_qubits(12) for _ in range(t+1)]
        B=[p.alloc_qubits(12) for _ in range(t+1)]
        flags=p.alloc_qubits(t)
        p.x(C[0][0]);p.x(B[0][0])
        with p.mark("history_free_bm_forward"):B=self.bm(S,C,B,[],flags)
        with p.mark("polynomial_inverse_phase"):self.polynomial_phase(S,C,E,flags,borrow)
        with p.mark("history_free_bm_reverse"):B=self.bm(S,C,B,[],flags,True)
        p.x(B[0][0]);p.x(C[0][0])
        for w in C+B:p.free(w)
        p.free(flags)

def build(m,n,borrow):
    import kickmix as km
    p=km.CircuitBuilder()
    S=[p.create_quantum_register(12,name=f"S{i}") for i in range(n)]
    E=[p.create_classical_register(12,name=f"E{i}") for i in range(m)]
    Decoder(p,km.GF2Field(12)).build(S,E,borrow)
    return p.finish_circuit()

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--m",type=int,default=4095)
    p.add_argument("--n",type=int,default=70)
    p.add_argument("--block",type=int,default=0,help="1 borrows high syndrome words")
    p.add_argument("--slots",type=int,default=4)
    p.add_argument("--output",type=Path)
    p.add_argument("--algebra-only",action="store_true")
    a=p.parse_args()
    if a.algebra_only:selftest();return
    c=build(a.m,a.n,bool(a.block))
    print("Native qubits",c.num_qubits,"operations",len(c),"Toffoli-like",c.operation_statistics().num_toffoli_like,flush=True)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    c.to_file(a.output,format="kmb")

if __name__=="__main__":main()

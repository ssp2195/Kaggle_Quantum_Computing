"""Shared-inverse shifted polynomial decoder with target-conjugated pair products.

One missing leading coefficient can be repaired by a monomial shift of the
active polynomial. The cofactor replay includes that shift. The actual
monomial gcd degree determines a Laurent exponent offset, rather than
assuming that the initial alignment shift is the gcd degree.
"""
from __future__ import annotations
import argparse
from pathlib import Path
from .benchmark2_polynomial_inverse import Decoder as RegularParent
from .benchmark2_bounded_exception import Decoder as DynamicParent
from .benchmark2_fast_convolution import FastConvolution,cross_plan
from .benchmark2_fixed_pair_bm import selftest

class ShiftedPhase(FastConvolution):
    def linear_product(self,q0,q1,A,B):
        """XOR (q0+z*q1)*A into B with a three-product pair tensor.

        Conjugating the two outer target products by CNOTs fans them
        into the middle output without allocating a product word.
        All source and destination words must be disjoint.
        """
        p=self.p
        assert len(B)==len(A)+1
        qs,a=(p.alloc_qubits(12) for _ in range(2))
        p.cx(q0,qs);p.cx(q1,qs)
        for j in range(0,len(A)-1,2):
            p.cx(B[j],B[j+1]);p.cx(B[j+2],B[j+1])
            self.product(q0,A[j],B[j])
            self.product(q1,A[j+1],B[j+2])
            p.cx(B[j+2],B[j+1]);p.cx(B[j],B[j+1])
            p.cx(A[j],a);p.cx(A[j+1],a)
            self.product(qs,a,B[j+1])
            p.cx(A[j+1],a);p.cx(A[j],a)
        if len(A)%2:
            j=len(A)-1
            self.product(q0,A[j],B[j]);self.product(q1,A[j],B[j+1])
        p.cx(q1,qs);p.cx(q0,qs);p.free(qs+a)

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

    def shift_flag(self,G,dg,prev,used,s,reverse=False):
        p=self.p
        if dg==0:return
        zero,nz,room=p.alloc_qubits(3)
        p.flip_if_equal(G[dg],0,target=zero)
        p.flip_if_equal(G[dg-1],0,target=nz);p.x(nz)
        p.x(room);p.cx(used,room)
        a,b=p.alloc_qubits(2)
        p.init_and(zero,nz,a);p.init_and(prev,room,b)
        if reverse:p.del_and(a,b,s)
        else:p.init_and(a,b,s)
        p.del_and(prev,room,b);p.del_and(zero,nz,a)
        p.free(a);p.free(b)
        p.cx(used,room);p.x(room)
        p.x(nz);p.flip_if_equal(G[dg-1],0,target=nz)
        p.flip_if_equal(G[dg],0,target=zero)
        p.free([zero,nz,room])

    def rotate_if(self,words,flag,reverse=False):
        import kickmix as km
        p=self.p
        for i in range(12):
            lane=km.array([w[i] for w in words])
            (p.right_rotate if reverse else p.left_rotate)(lane,1,control=flag)

    def shifted_eea(self,A,D,af,sf,used,reverse=False):
        p=self.p
        h=len(D)-1
        F,G=A,D
        records=[]
        for i in range(h+1):
            records.append((F,G,h+1-i,h-i,af[i],True if i==0 else af[i-1],sf[i]))
            F,G=G,F
        for F0,G0,df,dg,flag,prev,s in (reversed(records) if reverse else records):
            if reverse:
                self.division(F0,G0,df,dg,flag,True)
                self.leading_flag(G0[dg],prev,flag,True)
                if dg:
                    self.rotate_if(G0[:dg+1],s,True)
                    p.cx(s,used)
                    self.shift_flag(G0,dg,prev,used,s,True)
            else:
                if dg:
                    self.shift_flag(G0,dg,prev,used,s)
                    p.cx(s,used)
                    self.rotate_if(G0[:dg+1],s)
                self.leading_flag(G0[dg],prev,flag)
                self.division(F0,G0,df,dg,flag)
        return records,F

    def shifted_cofactor(self,records,U,V,reverse=False):
        import kickmix as km
        p=self.p
        K=len(records)
        for i in (range(K) if reverse else range(K-1,-1,-1)):
            F,G,df,dg,flag,prev,s=records[i]
            q1,q0=p.alloc_qubits(12),p.alloc_qubits(12)
            p.init_and(flag,F[df],q1);p.init_and(flag,F[dg],q0)
            hi=K-i  # at most one additional degree from a repaired pivot
            def swap():
                p.cswap(flag,km.array([q for w in U[:hi+2] for q in w]),
                        km.array([q for w in V[:hi+2] for q in w]))
            def shear():
                self.linear_product(q0,q1,U[:hi+1],V[:hi+2])
            if reverse:self.rotate_if(V,s,True);shear();swap()
            else:swap();shear();self.rotate_if(V,s)
            p.del_and(flag,F[dg],q0);p.del_and(flag,F[df],q1)
            p.free(q1+q0)

    def offset_add(self,af,b,offset,reverse=False):
        p=self.p;K=len(af)
        if reverse:
            for f in reversed(af):p.isub(1,target=offset,control=f)
            p.isub(b,target=offset)
            p.isub((2-K)%(1<<len(offset)),target=offset)
        else:
            p.iadd((2-K)%(1<<len(offset)),target=offset)
            p.iadd(b,target=offset)
            for f in af:p.iadd(1,target=offset,control=f)

    def shifted_linear_phase(self,C,W,U,V,E,parity,offset):
        p=self.p;gf=self.gf
        self.rotations(U,offset);self.rotations(V,offset)
        self.rotate_if(U,parity)
        for w in U+V:self.pow_inplace(w,2,2048)
        sigma,omega,invword,located=(p.alloc_qubits(12) for _ in range(4))
        chain=p.alloc_qubits(11);flag=chain[-1]
        words=[(i,w) for i,w in enumerate(C)]+[(i,w) for i,w in enumerate(W)]
        words += [(2*(i-2)+1,w) for i,w in enumerate(U)]+[(2*(i-2),w) for i,w in enumerate(V)]
        def scale(steps):
            for i,w in words:
                f=gf.pow(gf.primitive_element,(-i*steps)%4095)
                if f!=1:p.gf2_imul(f,target=w,field=gf)
        def sums():
            for w in C:p.cx(w,sigma)
            for w in W:p.cx(w,omega)
            for w in U+V:p.cx(w,invword)
        for j,mask in enumerate(E):
            sums();self.root_and(sigma,chain)
            p.init_and(flag,omega,located)
            p.gf2_phase_by_product(located,invword,mask=mask,field=gf)
            p.del_and(flag,omega,located);self.root_and(sigma,chain,True)
            sums()
            if j+1<len(E):scale(1)
        scale(1-len(E))
        p.free(sigma+omega+invword+located+chain)
        for w in U+V:self.pow_inplace(w,2048,2)
        self.rotate_if(U,parity,True)
        self.rotations(V,offset,True);self.rotations(U,offset,True)

    def eliminate_high(self,S,C,reverse=False):
        if getattr(self,"measurement_high",False) and not reverse:
            self.erase_high(S,C)
        else:
            FastConvolution.eliminate_high(self,S,C,reverse)

    def polynomial_phase(self,S,C,E,flags,borrow):
        p=self.p;t=len(S)//2
        if borrow:self.eliminate_high(S,C)
        self.evaluator(S,C)
        A,D,pad,wt,a,b=self.alignment(C,flags)
        K=len(D);size=K+4
        pool=S[t:] if borrow else []
        extra=[]
        while len(pool)<2*size:
            w=p.alloc_qubits(12);extra.append(w);pool.append(w)
        U,V=pool[:size],pool[size:2*size]
        c=p.alloc_qubits(12);offset=p.alloc_qubits((K+5).bit_length()+1)
        af=p.alloc_qubits(K);sf=p.alloc_qubits(K);used=p.alloc_qubits(1)[0]
        p.x(U[0][0])
        self.align(A,D,a,b)
        rec,F=self.shifted_eea(A,D,af,sf,used)
        self.gcd_xor([r[:6] for r in rec],F,c)
        self.offset_add(af,b,offset)
        self.shifted_cofactor(rec,U,V)
        self.shifted_eea(A,D,af,sf,used,True)
        self.align(A,D,a,b,True)
        self.normalize(S[:t],c)
        self.shifted_linear_phase(C,S[:t],U,V,E,wt[0],offset)
        self.normalize(S[:t],c,True)
        self.align(A,D,a,b)
        rec,F=self.shifted_eea(A,D,af,sf,used)
        self.shifted_cofactor(rec,U,V,True)
        self.offset_add(af,b,offset,True)
        self.gcd_xor([r[:6] for r in rec],F,c)
        self.shifted_eea(A,D,af,sf,used,True)
        self.align(A,D,a,b,True)
        p.x(U[0][0])
        p.free(c+af+sf+offset);p.free(used)
        for w in extra+pad:p.free(w)
        p.iadd(1,target=b,control=wt[0]);p.cx(a,b)
        p.iadd(wt[1:],target=a);p.isub(t//2+1,target=a)
        for f in reversed(flags):p.isub(1,target=wt,control=f)
        p.free(wt+a+b)
        self.evaluator(S,C,True)
        if borrow:self.eliminate_high(S,C,True)

class Regular(ShiftedPhase,RegularParent):
    pass

class Dynamic(ShiftedPhase,DynamicParent):
    pass

def build(m,n,mode,cap):
    import kickmix as km
    p=km.CircuitBuilder()
    S=[p.create_quantum_register(12,name=f"S{i}") for i in range(n)]
    E=[p.create_classical_register(12,name=f"E{i}") for i in range(m)]
    obj=(Dynamic if mode in (2,3) else Regular)(p,km.GF2Field(12))
    obj.measurement_high=mode in (1,3)
    if isinstance(obj,Dynamic):obj.build(S,E,True,cap,True)
    else:obj.build(S,E,True)
    return p.finish_circuit()

def pair_tensor_selftest():
    # Exhaustively verify the local binary bilinear map including arbitrary
    # initial target contents. By bilinearity this also holds over GF(2^12).
    from itertools import product
    for q0,q1,a0,a1,b0,b1,b2 in product(range(2),repeat=7):
        x,y,z=b0,b1,b2
        y^=x^z
        x^=q0*a0;z^=q1*a1
        y^=z^x
        y^=(q0^q1)*(a0^a1)
        assert (x,y,z)==(b0^(q0*a0),b1^(q0*a1)^(q1*a0),b2^(q1*a1))

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--m",type=int,default=4095)
    p.add_argument("--n",type=int,default=70)
    p.add_argument("--block",type=int,default=0,help="0=regular reversible, 1=regular MBUC, 2=dynamic reversible, 3=dynamic MBUC")
    p.add_argument("--slots",type=int,default=2)
    p.add_argument("--output",type=Path)
    p.add_argument("--algebra-only",action="store_true")
    a=p.parse_args()
    if a.algebra_only:
        pair_tensor_selftest()
        selftest()
        for k in (2,4,8,17,35):
            print("Karatsuba interval",k,len(cross_plan(k,k,35)),flush=True)
        return
    c=build(a.m,a.n,a.block,a.slots)
    print("Native qubits",c.num_qubits,"operations",len(c),"Toffoli-like",c.operation_statistics().num_toffoli_like,flush=True)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    c.to_file(a.output,format="kmb")

if __name__=="__main__":main()

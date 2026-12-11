"""Two-residue cofactor replay: trade additional EEA passes for lower peak width.

The shifted Bezout polynomials are evaluated in two coprime quotient rings
F[z]/(z^L+c). CRT reconstruction is linear, so its two contributions can
be applied as successive diagonal phases without ever holding both residues.
"""
from pathlib import Path
import argparse
from .benchmark2_repaired_rotation import Decoder as Parent
from .benchmark2_projective_pairs import Decoder as PairedParent
from .benchmark2_rank42_compact import rank42
from .benchmark2_interpolated_fraction import interp_selftest,repaired_selftest
from . import benchmark2_rank45 as ar

class CRT:
    def controlled_scale(self,w,c,flag):
        if c==1:return
        p=self.p
        tmp=p.alloc_qubits(12)
        p.cswap(flag,w,tmp)
        p.gf2_imul(c,target=tmp,field=self.gf)
        p.cswap(flag,w,tmp)
        p.free(tmp)

    def ring_shift(self,W,s,c,flag,reverse=False):
        # Multiplication by z^s in F[z]/(z^L+c).
        p=self.p;L=len(W);q,r=divmod(s,L)
        if reverse:
            for _ in range(r):self.rotate_if(W,flag,True)
        for i,w in enumerate(W):
            f=ar.power(c,q+int(i+r>=L))
            if reverse:f=ar.power(f,4094)
            self.controlled_scale(w,f,flag)
        if not reverse:
            for _ in range(r):self.rotate_if(W,flag)

    def ring_offset(self,W,offset,c,reverse=False):
        for i in (range(len(offset)-1,-1,-1) if reverse else range(len(offset))):
            self.ring_shift(W,1<<i,c,offset[i],reverse)

    def ring_cofactor(self,records,U,V,c,reverse=False):
        import kickmix as km
        p=self.p;K=len(records);L=len(U)
        wrap=p.alloc_qubits(12)
        for i in (range(K) if reverse else range(K-1,-1,-1)):
            F,G,df,dg,flag,prev,s=records[i]
            q0,q1=(p.alloc_qubits(12) for _ in range(2))
            p.init_and(flag,F[df],q1);p.init_and(flag,F[dg],q0)
            hi=min(L,K-i+2)
            def swap():
                p.cswap(flag,km.array([q for w in U[:hi] for q in w]),
                        km.array([q for w in V[:hi] for q in w]))
            def shear():
                if hi<L:
                    self.linear_product(q0,q1,U[:hi-1],V[:hi])
                else:
                    self.linear_product(q0,q1,U,V+[wrap])
                    if c!=1:p.gf2_imul(c,target=wrap,field=self.gf)
                    p.cx(wrap,V[0])
                    if c!=1:p.gf2_imul(ar.power(c,4094),target=wrap,field=self.gf)
                    p.del_gf2_mul(q1,U[-1],target=wrap,field=self.gf)
            if reverse:self.ring_shift(V,1,c,s,True);shear();swap()
            else:swap();shear();self.ring_shift(V,1,c,s)
            p.del_and(flag,F[dg],q0);p.del_and(flag,F[df],q1)
            p.free(q0+q1)
        p.free(wrap)

    def residue_phase(self,C,W,U,V,E,parity,offset,c,other):
        p=self.p;gf=self.gf;L=len(U)
        self.ring_offset(U,offset,c);self.ring_offset(V,offset,c)
        self.ring_shift(U,1,c,parity)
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
        den=ar.power(c^other,4094)
        for j,mask in enumerate(E):
            x=int(gf.pow(gf.primitive_element,(-j)%4095))
            weight=ar.power(ar.mul(ar.power(x,L)^other,den),2)
            if weight:
                sums();self.root_and(sigma,chain)
                p.init_and(flag,omega,located)
                if weight!=1:p.gf2_imul(weight,target=invword,field=gf)
                p.gf2_phase_by_product(located,invword,mask=mask,field=gf)
                if weight!=1:p.gf2_imul(ar.power(weight,4094),target=invword,field=gf)
                p.del_and(flag,omega,located);self.root_and(sigma,chain,True)
                sums()
            if j+1<len(E):scale(1)
        scale(1-len(E))
        p.free(sigma+omega+invword+located+chain)
        for w in U+V:self.pow_inplace(w,2048,2)
        self.ring_shift(U,1,c,parity,True)
        self.ring_offset(V,offset,c,True);self.ring_offset(U,offset,c,True)

    def polynomial_phase(self,S,C,E,flags,borrow):
        assert not borrow
        p=self.p;t=len(S)//2
        A,D,pad,wt,a,b=self.alignment(C,flags)
        K=len(D);L=(K+5)//2
        U=[p.alloc_qubits(12) for _ in range(L)]
        V=[p.alloc_qubits(12) for _ in range(L)]
        c=p.alloc_qubits(12);offset=p.alloc_qubits((K+5).bit_length()+1)
        def enter():
            af=p.alloc_qubits(K);sf=p.alloc_qubits(K);used=p.alloc_qubits(1)[0]
            self.align(A,D,a,b)
            rec,F=self.shifted_eea(A,D,af,sf,used)
            return af,sf,used,rec,F
        def leave(af,sf,used,rec,F):
            self.shifted_eea(A,D,af,sf,used,True);self.align(A,D,a,b,True)
            p.free(af+sf);p.free(used)
        p.x(U[0][0])
        st=enter();af,sf,used,rec,F=st
        self.gcd_xor([r[:6] for r in rec],F,c);self.offset_add(af,b,offset)
        self.ring_cofactor(rec,U,V,1);leave(*st)
        self.normalize(S[:t],c)
        self.residue_phase(C,S[:t],U,V,E,wt[0],offset,1,2)
        st=enter();rec=st[3]
        self.ring_cofactor(rec,U,V,1,True)
        self.ring_cofactor(rec,U,V,2);leave(*st)
        self.residue_phase(C,S[:t],U,V,E,wt[0],offset,2,1)
        self.normalize(S[:t],c,True)
        st=enter();af,sf,used,rec,F=st
        self.ring_cofactor(rec,U,V,2,True)
        self.offset_add(af,b,offset,True);self.gcd_xor([r[:6] for r in rec],F,c)
        leave(*st)
        p.x(U[0][0])
        p.free(c+offset)
        for w in U+V+pad:p.free(w)
        p.iadd(1,target=b,control=wt[0]);p.cx(a,b)
        p.iadd(wt[1:],target=a);p.isub(t//2+1,target=a)
        for f in reversed(flags):p.isub(1,target=wt,control=f)
        p.free(wt+a+b)

class Decoder(CRT,Parent):pass
class Paired(CRT,PairedParent):pass

def selftest():
    import random
    rng=random.Random(654)
    for L in (3,5,11):
        for _ in range(100):
            P=[rng.randrange(4096) for j in range(2*L)]
            x=rng.randrange(1,4096)
            def ev(A):
                return ar.xor_sum(ar.mul(v,ar.power(x,i)) for i,v in enumerate(A))
            R=[ev([P[i]^ar.mul(c,P[i+L]) for i in range(L)]) for c in (1,2)]
            reconstructed=ar.mul(ar.mul(ar.power(x,L)^2,R[0])^ar.mul(ar.power(x,L)^1,R[1]),ar.power(3,4094))
            assert reconstructed==ev(P)
    print("CRT cofactor reconstruction passed",flush=True)

def build(m,n,mode):
    import kickmix as km
    p=km.CircuitBuilder()
    S=[p.create_quantum_register(12,name=f"S{i}") for i in range(n)]
    E=[p.create_classical_register(12,name=f"E{i}") for i in range(m)]
    (Paired if mode==2 else Decoder)(p,km.GF2Field(12)).build(S,E)
    return p.finish_circuit()

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--m",type=int,default=4095);p.add_argument("--n",type=int,default=70)
    p.add_argument("--block",type=int,default=1);p.add_argument("--slots",type=int,default=2)
    p.add_argument("--output",type=Path);p.add_argument("--algebra-only",action="store_true")
    a=p.parse_args()
    if a.algebra_only:rank42();interp_selftest();repaired_selftest();selftest();return
    c=build(a.m,a.n,a.block)
    print("Native qubits",c.num_qubits,"operations",len(c),"Toffoli-like",c.operation_statistics().num_toffoli_like,flush=True)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    c.to_file(a.output,format="kmb")

if __name__=="__main__":main()

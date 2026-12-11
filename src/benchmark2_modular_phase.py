"""In-place modular error polynomial via characteristic-two splitting.

Pad locator and evaluator by square-free root-free factors to odd degree.
For C=A^2+zD^2, solve A Qe=We mod D and A Qo=Wo mod D
in the evaluator's own coefficient bank. If T is the polynomial-part
operator A/D at infinity, then Ro=Qe+T(Qo),
Re=quot(We/D)+(z+T^2)Qo+T(Ro).
Thus R=W/C' mod C is reconstructed without any Bezout output bank.
"""
from pathlib import Path
from functools import lru_cache
import argparse
from .benchmark2_repaired_rotation import Decoder as Parent
from .benchmark2_crt_phase import CRT
from .benchmark2_repaired_projective import Decoder as PairedParent
from .benchmark2_rank42_compact import rank42
from .benchmark2_interpolated_fraction import interp_selftest,repaired_selftest
from . import benchmark2_rank45 as ar

@lru_cache(None)
def quadratics(n):
    out=[]
    for v in range(1,4096):
        tr=ar.xor_sum(ar.power(v,1<<i) for i in range(12))
        if tr==1:out.append(v)
        if len(out)==n:return tuple(out)
    if n==0:return ()
    raise ValueError("too many factors")

class Modular(CRT):
    def pad_quadratic(self,W,beta,flag,reverse=False):
        p=self.p
        for i in (range(len(W)) if reverse else range(len(W)-1,-1,-1)):
            if not reverse:self.controlled_scale(W[i],beta,flag)
            if i>=1:p.ccx(flag,W[i-1],W[i])
            if i>=2:p.ccx(flag,W[i-2],W[i])
            if reverse:self.controlled_scale(W[i],ar.power(beta,4094),flag)

    def degree_pad(self,C,W,wt,reverse=False):
        p=self.p;N=len(C)-1
        def odd():
            p.x(wt[0]);self.rotate_if(C,wt[0],reverse);self.rotate_if(W,wt[0],reverse);p.x(wt[0])
        if reverse:odd()
        f=p.alloc_qubits(1)[0]
        betas=quadratics(N//2)
        for k in (range(len(betas)-1,-1,-1) if reverse else range(len(betas))):
            p.flip_if_less_than(wt,N-2*(k+1)+1,target=f)
            self.pad_quadratic(C,betas[k],f,reverse)
            self.pad_quadratic(W,betas[k],f,reverse)
            p.flip_if_less_than(wt,N-2*(k+1)+1,target=f)
        p.free(f)
        if not reverse:odd()

    def factors_for(self,w,flag):
        p=self.p
        safe=p.alloc_qubits(12);p.init_and(flag,w,safe)
        p.x(safe[0]);p.cx(flag,safe[0])
        inv,sc=self.b.init_gf2_inverse_with_scaffold(safe,field=self.gf)
        return safe,inv,sc

    def clear_factors(self,w,flag,fac):
        p=self.p;safe,inv,sc=fac
        self.b.del_gf2_inverse_with_scaffold(safe,target=inv,scaffold=sc,field=self.gf)
        p.free(inv+sc)
        p.cx(flag,safe[0]);p.x(safe[0]);p.del_and(flag,w,safe);p.free(safe)

    def scale_controlled(self,X,w,flag,inverse=False):
        fac=self.factors_for(w,flag);safe,inv,sc=fac
        for x in X:self.field_scale(x,inv if inverse else safe,safe if inverse else inv)
        self.clear_factors(w,flag,fac)

    def scalar_div(self,Xs,G,flag,reverse=False):
        p=self.p;fac=self.factors_for(G[-1],flag);safe,inv,sc=fac
        q=p.alloc_qubits(12)
        for X in Xs:
            assert len(X)==len(G)
            if not reverse:self.field_scale(X[-1],inv,safe)
            p.init_and(flag,X[-1],q)
            for x,g in zip(X[:-1],G[:-1]):self.product(q,g,x)
            p.del_and(flag,X[-1],q)
            if reverse:self.field_scale(X[-1],safe,inv)
        p.free(q);self.clear_factors(G[-1],flag,fac)

    def triangular_inverse(self,C,F,lo,hi,fac,fi):
        if hi<=lo:return
        if hi==lo+1:self.field_scale(F[lo],fi,fac);return
        mid=(lo+hi)//2
        self.triangular_inverse(C,F,lo,mid,fac,fi)
        self.cross(C,F,lo,mid,hi)
        self.triangular_inverse(C,F,mid,hi,fac,fi)

    def apply_poly(self,C,Xs,flag,reverse=False,prefix=None):
        p=self.p;L=len(Xs[0])
        if prefix is None:prefix=L
        C=C[:L]
        mask=[p.alloc_qubits(12) for _ in C[1:]]
        for w,z in zip(C[1:],mask):p.init_and(flag,w,z)
        fac=self.factors_for(C[0],flag);safe,inv,sc=fac
        # Clear the inversion scaffold only after all transformations.
        M=[safe]+mask
        for X in Xs:
            if not reverse:
                if prefix<L:self.cross(M,X,0,prefix,L)
                self.triangular_scaled(M,X,0,prefix,safe,inv)
            else:
                self.triangular_inverse(M,X,0,prefix,safe,inv)
                if prefix<L:self.cross(M,X,0,prefix,L)
        self.clear_factors(C[0],flag,fac)
        for w,z in zip(C[1:],mask):p.del_and(flag,w,z);p.free(z)

    def lift(self,B,A,Xs,flag,reverse=False):
        # X=(Q,q) -> q+polynomial_part(B*Q/A).
        a=len(A)-1
        if not reverse:
            for X in Xs:self.rotate_if(X,flag)
        Y=[X[::-1] for X in Xs]
        if reverse:
            self.apply_poly(A[::-1],Y,flag)
            self.apply_poly(B[::-1],Y,flag,True,a)
            self.scale_controlled([y[-1] for y in Y],A[-1],flag,True)
            for X in Xs:self.rotate_if(X,flag,True)
        else:
            self.scale_controlled([y[-1] for y in Y],A[-1],flag)
            self.apply_poly(B[::-1],Y,flag,False,a)
            self.apply_poly(A[::-1],Y,flag,True)

    def shift_test(self,A,B,prev,s,reverse=False):
        if len(A)<=1:return
        p=self.p;zero,nz,bnz,a,b=p.alloc_qubits(5)
        p.flip_if_equal(A[-1],0,target=zero)
        p.flip_if_equal(A[-2],0,target=nz);p.x(nz)
        p.flip_if_equal(B[0],0,target=bnz);p.x(bnz)
        p.init_and(zero,nz,a);p.init_and(prev,bnz,b)
        if reverse:p.del_and(a,b,s)
        else:p.init_and(a,b,s)
        p.del_and(prev,bnz,b);p.del_and(zero,nz,a)
        p.x(bnz);p.flip_if_equal(B[0],0,target=bnz)
        p.x(nz);p.flip_if_equal(A[-2],0,target=nz)
        p.flip_if_equal(A[-1],0,target=zero)
        p.free([zero,nz,bnz,a,b])

    def modular_shift(self,B,Xs,flag,reverse=False):
        p=self.p
        if not reverse:
            for X in Xs:self.rotate_if(X,flag)
        # X0 is the old top coefficient after rotation. Divide by the
        # leading B coefficient, use as the reduction quotient, multiply
        # by B0. The flag guarantees both divisors are nonzero.
        self.scale_controlled([X[0] for X in Xs],B[0] if reverse else B[-1],flag,True)
        q=p.alloc_qubits(12)
        for X in Xs:
            p.init_and(flag,X[0],q)
            for x,b in zip(X[1:],B[1:-1]):self.product(q,b,x)
            p.del_and(flag,X[0],q)
        p.free(q)
        self.scale_controlled([X[0] for X in Xs],B[-1] if reverse else B[0],flag)
        if reverse:
            for X in Xs:self.rotate_if(X,flag,True)

    def solve(self,B,A,Xs,prev,reverse=False):
        # deg B=a+1, deg A<=a. Solve A*R=W modulo B.
        p=self.p;a=len(A)-1
        assert len(B)==a+2 and all(len(X)==a+1 for X in Xs)
        s,f=p.alloc_qubits(2)
        if a:self.shift_test(A,B,prev,s);self.rotate_if(A,s)
        self.leading_flag(A[-1],prev,f)
        if reverse:
            if a:self.modular_shift(B,Xs,s,True);self.lift(B,A,Xs,f,True)
        else:self.scalar_div(Xs,A,f)
        if a:
            self.division(B,A,a+1,a,f)
            self.solve(A,B[:a],[X[:a] for X in Xs],f,reverse)
            self.division(B,A,a+1,a,f,True)
        if reverse:self.scalar_div(Xs,A,f,True)
        elif a:self.lift(B,A,Xs,f);self.modular_shift(B,Xs,s)
        self.leading_flag(A[-1],prev,f,True)
        if a:self.rotate_if(A,s,True);self.shift_test(A,B,prev,s,True)
        p.free([s,f])

    def quotient_add(self,A,D,X,Y,flag):
        # Y ^= polynomial_part(A*X/D), with deg X=deg Y<h.
        p=self.p;L=len(Y);A=A[::-1][:L];X=X[::-1];Y=Y[::-1]
        self.apply_poly(D[::-1],[Y],flag)
        M=[p.alloc_qubits(12) for _ in A]
        for a,m in zip(A,M):p.init_and(flag,a,m)
        self.conv_interval(M,X,Y,0,L)
        for a,m in zip(A,M):p.del_and(flag,a,m);p.free(m)
        self.apply_poly(D[::-1],[Y],flag,True)

    def reconstruct(self,C,W,flag,reverse=False):
        p=self.p;A=C[::2];D=C[1::2];h=len(D)-1
        We=W[::2];Wo=W[1::2]
        assert len(We)==h+1 and len(Wo)==h
        Ro=We[:h];Re=[We[-1]]+Wo
        def solve_top(rev):
            if not h:
                self.scalar_div([We],D,flag,rev);return
            if not rev:self.scalar_div([A,We],D,flag)
            else:self.scalar_div([A],D,flag)
            self.solve(D,A[:h],[We[:h],Wo],flag,rev)
            self.scalar_div([A,We] if rev else [A],D,flag,True)
        def H(rev):
            zero=p.alloc_qubits(12)
            for w in C:self.pow_inplace(w,2,2048)
            num=C[::-1]
            den=[w for d in D[::-1] for w in (d,zero)]
            if rev:
                self.apply_poly(den,[Re[::-1]],flag)
                self.apply_poly(num,[Re[::-1]],flag,True)
            else:
                self.apply_poly(num,[Re[::-1]],flag)
                self.apply_poly(den,[Re[::-1]],flag,True)
            for w in C:self.pow_inplace(w,2048,2)
            p.free(zero)
        if reverse:
            if h:self.quotient_add(A,D,Ro,Re[:h],flag);H(True);self.quotient_add(A,D,Wo,Ro,flag)
            solve_top(True)
        else:
            solve_top(False)
            if h:self.quotient_add(A,D,Wo,Ro,flag);H(False);self.quotient_add(A,D,Ro,Re[:h],flag)
        return [w for pair in zip(Re,Ro) for w in pair]+[Re[-1]]

    def scan(self,C,R,E):
        p=self.p;gf=self.gf
        sigma,val=(p.alloc_qubits(12) for _ in range(2));chain=p.alloc_qubits(11);f=chain[-1]
        words=list(enumerate(C))+list(enumerate(R))
        def scale(steps):
            for i,w in words:
                a=gf.pow(gf.primitive_element,(-i*steps)%4095)
                if a!=1:p.gf2_imul(a,target=w,field=gf)
        def sums():
            for w in C:p.cx(w,sigma)
            for w in R:p.cx(w,val)
        for j,mask in enumerate(E):
            sums();self.root_and(sigma,chain)
            for a,b in zip(val,mask):
                p.push_condition(b);p.cz(f,a);p.pop_condition()
            self.root_and(sigma,chain,True);sums()
            if j+1<len(E):scale(1)
        scale(1-len(E));p.free(sigma+val+chain)

    def polynomial_phase(self,S,C,E,flags,borrow):
        assert not borrow
        p=self.p;t=len(S)//2;W=S[:t];extra=[]
        if t%2==0:
            extra=[p.alloc_qubits(12) for _ in range(2)]
            C=C+[extra[0]];W=W+[extra[1]]
        wt=p.alloc_qubits((t+1).bit_length())
        for f in flags:p.iadd(1,target=wt,control=f)
        self.degree_pad(C,W,wt)
        for w in C+W:self.pow_inplace(w,2048,2)
        active=p.alloc_qubits(1)[0];self.leading_flag(C[-1],True,active)
        R=self.reconstruct(C,W,active)
        for w in C+W:self.pow_inplace(w,2,2048)
        self.scan(C,R,E)
        for w in C+W:self.pow_inplace(w,2048,2)
        self.reconstruct(C,W,active,True)
        self.leading_flag(C[-1],True,active,True);p.free(active)
        for w in C+W:self.pow_inplace(w,2,2048)
        self.degree_pad(C,W,wt,True)
        for f in reversed(flags):p.isub(1,target=wt,control=f)
        p.free(wt)
        for w in extra:p.free(w)

class Decoder(Modular,Parent):pass
class Paired(Modular,PairedParent):pass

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
    if a.algebra_only:rank42();interp_selftest();repaired_selftest();assert len(quadratics(17))==17;return
    c=build(a.m,a.n,a.block)
    print("Native qubits",c.num_qubits,"operations",len(c),"Toffoli-like",c.operation_statistics().num_toffoli_like,flush=True)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    c.to_file(a.output,format="kmb")

if __name__=="__main__":main()

"""In-place Laurent continued fractions for DQI.

The syndrome register is recursively converted to degree-one quotients
using a half-workspace series reciprocal. Quotients are replaced by
numerator and denominator continuants in the same register. No separate
BM locator/auxiliary banks are allocated.

Characteristic two: g=1/f implies g=f*g^2. Compute the low half of g
by truncated doubling, update the high half of f in place using a
triangular convolution, swap the low half, and measure-delete the old
low coefficients using the same identity in descending order.
Regular-profile exceptions are counted by the full verifier.
"""
from functools import lru_cache
from pathlib import Path
import argparse
from . import benchmark2_rank45 as ar
from .benchmark2_rank42_compact import Regular as Parent, rank42
from .benchmark2_fast_convolution import karatsuba,bits
from .benchmark2_fixed_pair_bm import selftest

@lru_cache(None)
def interval_plan(a,b,lo,hi):
    n=1<<(max(a,b)-1).bit_length()
    A=(1<<a)-1;B=(1<<b)-1;W=((1<<hi)-1)^((1<<lo)-1)
    terms={}
    for x,y,w in karatsuba(n):
        x&=A;y&=B;w&=W
        if x and y and w:terms[x,y]=terms.get((x,y),0)^w
    plan=tuple((x,y,w) for (x,y),w in terms.items() if w)
    direct=tuple((1<<i,1<<j,1<<(i+j)) for i in range(a) for j in range(b) if lo<=i+j<hi)
    if len(direct)<len(plan):plan=direct
    for i in range(a):
        for j in range(b):
            assert ar.xor_sum(w for x,y,w in plan if x&(1<<i) and y&(1<<j))==((1<<(i+j))&W)
    return plan

class Decoder(Parent):
    def conv_interval(self,A,B,G,lo,hi):
        # G has physical output indexing 0..hi-1; only lo..hi-1 touched.
        if lo>=hi:return
        p=self.p
        x,y=(p.alloc_qubits(12) for _ in range(2))
        for ma,mb,mw in interval_plan(len(A),len(B),lo,hi):
            ia,ib,iw=tuple(bits(ma)),tuple(bits(mb)),tuple(bits(mw))
            a=A[ia[0]] if len(ia)==1 else x
            b=B[ib[0]] if len(ib)==1 else y
            if len(ia)>1:
                for i in ia:p.cx(A[i],x)
            if len(ib)>1:
                for i in ib:p.cx(B[i],y)
            target=G[iw[0]]
            for i in iw[1:]:p.cx(target,G[i])
            self.product(a,b,target)
            for i in iw[1:]:p.cx(target,G[i])
            if len(ib)>1:
                for i in ib:p.cx(B[i],y)
            if len(ia)>1:
                for i in ia:p.cx(A[i],x)
        p.free(x+y)

    def low_inverse(self,F,G,flag):
        p=self.p;gf=self.gf
        inv,sc=self.b.init_gf2_inverse_with_scaffold(F[0],field=gf)
        p.init_and(flag,inv,G[0])
        self.b.del_gf2_inverse_with_scaffold(F[0],target=inv,scaffold=sc,field=gf)
        p.free(inv+sc)
        k=1
        while k<len(G):
            hi=min(2*k,len(G))
            for w in G[:k]:self.pow_inplace(w,2,2048)
            for parity in (0,1):
                low=(k+1-parity)//2;h=(hi+1-parity)//2
                self.conv_interval(G[:k],F[parity:hi:2],G[parity:hi:2],low,h)
            for w in G[:k]:self.pow_inplace(w,2048,2)
            k=hi

    def triangular_scaled(self,C,F,lo,hi,fac,fi):
        if hi<=lo:return
        if hi==lo+1:self.field_scale(F[lo],fac,fi);return
        mid=(lo+hi)//2
        self.triangular_scaled(C,F,mid,hi,fac,fi)
        self.cross(C,F,lo,mid,hi)
        self.triangular_scaled(C,F,lo,mid,fac,fi)

    def erase_low(self,F,G,flag):
        # After controlled swapping, G holds the original low coefficients
        # on the active branch and zero otherwise. Descending deletion
        # leaves every lower coefficient required for its own phase live.
        p=self.p;gf=self.gf
        mask=p.alloc_bits(12);sq=p.alloc_qubits(12)
        from .benchmark2_tower_inverse import frobenius_xor
        for i in range(len(G)-1,0,-1):
            p.hmr(G[i],mask)
            for j in range(i//2+1):
                frobenius_xor(p,G[j],sq,2)
                p.gf2_phase_by_product(F[i-2*j],sq,mask=mask,field=gf)
                frobenius_xor(p,G[j],sq,2)
        p.free(mask);p.free(sq)
        inv,sc=self.b.init_gf2_inverse_with_scaffold(F[0],field=gf)
        p.del_and(flag,inv,G[0])
        self.b.del_gf2_inverse_with_scaffold(F[0],target=inv,scaffold=sc,field=gf)
        p.free(inv+sc)

    def reciprocal(self,F,flag):
        p=self.p;m=len(F)//2
        G=[p.alloc_qubits(12) for _ in range(m)]
        self.low_inverse(F,G,flag)
        for w in G:self.pow_inplace(w,2,2048)
        fac,fi=(p.alloc_qubits(12) for _ in range(2))
        # On inactive branches the transform is identity (all G=0).
        p.cx(G[0],fac);p.x(fac[0]);p.cx(flag,fac[0])
        p.init_and(flag,F[0],fi);self.pow_inplace(fi,2,2048)
        p.x(fi[0]);p.cx(flag,fi[0])
        for parity in (0,1):
            words=F[parity::2];lo=(m+1-parity)//2
            self.triangular_scaled(G,words,lo,len(words),fac,fi)
            if lo<len(words):self.cross(G,words,0,lo,len(words))
        p.cx(flag,fi[0]);p.x(fi[0]);self.pow_inplace(fi,2048,2);p.del_and(flag,F[0],fi)
        p.cx(flag,fac[0]);p.x(fac[0]);p.cx(G[0],fac)
        p.free(fac+fi)
        for w in G:self.pow_inplace(w,2048,2)
        for f,g in zip(F,G):p.cswap(flag,f,g)
        self.erase_low(F,G,flag)
        for w in G:p.free(w)

    def fraction(self,S,flags,reverse=False):
        t=len(flags)
        for i in (range(t-1,-1,-1) if reverse else range(t)):
            f=flags[i];prev=True if i==0 else flags[i-1]
            if reverse:
                self.reciprocal(S[2*i:],f)
                self.leading_flag(S[2*i],prev,f,True)
            else:
                self.leading_flag(S[2*i],prev,f)
                self.reciprocal(S[2*i:],f)

    def inactive_permutation(self,A,B,flag,reverse):
        # Layout after the step is (B,A). Inactive step multiplies both
        # continuants by x using two stored quotient slots as low words.
        # Arbitrary off-profile slot contents are preserved by permutation.
        import kickmix as km
        p=self.p;p.x(flag)
        def swap():
            p.cswap(flag,km.array([q for w in A for q in w]),km.array([q for w in B[1:] for q in w]))
        def rotate(rev):
            for bit in range(12):
                lane=km.array([w[bit] for w in B])
                (p.left_rotate if rev else p.right_rotate)(lane,2,control=flag)
        if reverse:swap();rotate(True)
        else:rotate(False);swap()
        p.x(flag)

    def continuants(self,S,flags,one,reverse=False):
        p=self.p;A=[one];B=[];todo=[]
        for i in range(len(flags)-1,-1,-1):
            B=B+[S[2*i+1],S[2*i]]
            todo.append((A,B,flags[i]))
            A,B=B,A
        for A0,B0,f in (reversed(todo) if reverse else todo):
            dg=len(A0)-1;df=dg+1
            q0,q1=(p.alloc_qubits(12) for _ in range(2))
            if reverse:
                self.inactive_permutation(A0,B0,f,True)
                self.quotient(B0,A0,df,dg,f,q0,q1)
                self.linear_product(q0,q1,A0,B0)
                p.cswap(f,q0,B0[dg]);p.cswap(f,q1,B0[df])
            else:
                p.cswap(f,q0,B0[dg]);p.cswap(f,q1,B0[df])
                self.linear_product(q0,q1,A0,B0)
                self.quotient(B0,A0,df,dg,f,q0,q1,True)
                self.inactive_permutation(A0,B0,f,False)
            p.free(q0+q1)
        return A[::-1],B[::-1]

    def evaluator(self,S,C,reverse=False):pass
    def eliminate_high(self,S,C,reverse=False):pass

    def build(self,S,E):
        p=self.p;t=len(S)//2
        one=p.alloc_qubits(12);p.x(one[0])
        flags=p.alloc_qubits(t)
        with p.mark("inplace_fraction"):self.fraction(S,flags)
        with p.mark("inplace_continuants"):C,W=self.continuants(S,flags,one)
        # W is the evaluator already; no borrowed high syndrome exists.
        # The second half is an unused shape placeholder in borrow=False.
        with p.mark("inplace_fraction_phase"):self.polynomial_phase(W+[None]*t,C,E,flags,False)
        with p.mark("inplace_continuants_reverse"):self.continuants(S,flags,one,True)
        with p.mark("inplace_fraction_reverse"):self.fraction(S,flags,True)
        p.x(one[0]);p.free(one+flags)

def classical_fraction(S):
    S=list(S);flags=[]
    for k in range(0,len(S),2):
        f=S[k:];active=bool(f[0]) and (not flags or flags[-1]);flags.append(active)
        if not active:continue
        g=[ar.power(f[0],4094)]
        for i in range(1,len(f)):
            g.append(ar.xor_sum(ar.mul(f[i-2*j],ar.mul(g[j],g[j])) for j in range(i//2+1)))
        S[k:]=g
    A=[1];B=[]
    for k in range(len(flags)-1,-1,-1):
        q1,q0=S[2*k:2*k+2]
        if flags[k]:
            out=B+[0,0]
            for i,v in enumerate(A):
                out[i]^=ar.mul(q0,v);out[i+1]^=ar.mul(q1,v)
            A,B=out,A
        else:A,B=[q0]+A,[q1]+B
    return A[::-1],B[::-1],flags

def fraction_selftest():
    import random
    rng=random.Random(271)
    g=next(a for a in range(2,4096) if all(ar.power(a,4095//p)!=1 for p in (3,5,7,13)))
    for t in (2,4,8,35):
        total=40;passed=0
        for _ in range(total):
            weight=rng.randrange(t+1);roots=rng.sample(range(4095),weight)
            values=[rng.randrange(1,4096) for _ in roots]
            S=[ar.xor_sum(ar.mul(v,ar.power(g,(j*(i+1))%4095)) for j,v in zip(roots,values)) for i in range(2*t)]
            C,W,f=classical_fraction(S)
            if sum(f)!=weight:continue
            assert C[0]
            c0=ar.power(C[0],4094);C=[ar.mul(v,c0) for v in C];W=[ar.mul(v,c0) for v in W]
            expected=[1]
            for j in roots:
                x=ar.power(g,j)
                expected=[a^b for a,b in zip(expected+[0],[0]+[ar.mul(x,v) for v in expected])]
            assert C==expected+[0]*(t-weight)
            assert W==[ar.xor_sum(ar.mul(C[j],S[i-j]) for j in range(i+1)) for i in range(t)]
            passed+=1
        assert passed>=int(total*.85)
        print("fraction",t,passed,total,flush=True)

def build(m,n):
    import kickmix as km
    p=km.CircuitBuilder()
    S=[p.create_quantum_register(12,name=f"S{i}") for i in range(n)]
    E=[p.create_classical_register(12,name=f"E{i}") for i in range(m)]
    Decoder(p,km.GF2Field(12)).build(S,E)
    return p.finish_circuit()

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--m",type=int,default=4095);p.add_argument("--n",type=int,default=70)
    p.add_argument("--block",type=int,default=0);p.add_argument("--slots",type=int,default=2)
    p.add_argument("--output",type=Path);p.add_argument("--algebra-only",action="store_true")
    a=p.parse_args()
    if a.algebra_only:rank42();fraction_selftest();return
    c=build(a.m,a.n)
    print("Native qubits",c.num_qubits,"operations",len(c),"Toffoli-like",c.operation_statistics().num_toffoli_like,flush=True)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    c.to_file(a.output,format="kmb")

if __name__=="__main__":main()

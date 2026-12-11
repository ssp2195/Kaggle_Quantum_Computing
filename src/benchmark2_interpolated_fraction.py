"""Field-level interpolation and degree-two pivot repair for the in-place CF decoder.

A polynomial product of lengths a,b has rank at most a+b-1 over GF(4096).
The evaluations and interpolation are Clifford-only, and each pointwise
product uses the certified rank-42 multiplier. A degree-two continued
fraction pivot consumes four syndrome slots; the same reciprocal kernel
handles degree one and two using a guarded last coefficient.
"""
from functools import lru_cache
from pathlib import Path
import argparse
from . import benchmark2_rank45 as ar
from .benchmark2_inplace_fraction import Decoder as Parent, interval_plan, fraction_selftest
from .benchmark2_rank42_compact import rank42

@lru_cache(None)
def interp_plan(n):
    assert 1<=n<=4096
    g=next(a for a in range(2,4096) if all(ar.power(a,4095//p)!=1 for p in (3,5,7,13)))
    points=[0]+[ar.power(g,i) for i in range(n-1)]
    prod=[1]
    for x in points:
        out=[0]*(len(prod)+1)
        for i,c in enumerate(prod):out[i]^=ar.mul(c,x);out[i+1]^=c
        prod=out
    ans=[]
    for x in points:
        q=[0]*n;q[-1]=prod[-1]
        for j in range(n-2,-1,-1):q[j]=prod[j+1]^ar.mul(x,q[j+1])
        assert prod[0]==ar.mul(x,q[0])
        den=0
        for c in reversed(q):den=ar.mul(den,x)^c
        assert den
        inv=ar.power(den,4094)
        ans.append((x,tuple(ar.mul(c,inv) for c in q)))
    return tuple(ans)

def interp_selftest():
    for n in (1,3,7,17,35,69):
        plan=interp_plan(n)
        for i in range(n):
            v=[ar.power(x,i) for x,_ in plan]
            for j in range(n):
                assert ar.xor_sum(ar.mul(a,w[j]) for a,(_,w) in zip(v,plan))==int(i==j)

class Interpolation(Parent):
    def evaluate(self,A,tmp,x,reverse=False):
        p=self.p;gf=self.gf
        if x==0:p.cx(A[0],tmp);return
        if reverse:
            inv=ar.power(x,4094)
            for w in A[:-1]:
                p.cx(w,tmp)
                if inv!=1:p.gf2_imul(inv,target=tmp,field=gf)
            p.cx(A[-1],tmp)
        else:
            p.cx(A[-1],tmp)
            for w in reversed(A[:-1]):
                if x!=1:p.gf2_imul(x,target=tmp,field=gf)
                p.cx(w,tmp)

    def conv_interval(self,A,B,G,lo,hi):
        if hi<=lo or not A or not B:return
        n=len(A)+len(B)-1
        if len(interval_plan(len(A),len(B),lo,hi))<=n:
            return super().conv_interval(A,B,G,lo,hi)
        p=self.p;gf=self.gf
        a,b,z=(p.alloc_qubits(12) for _ in range(3))
        for point,weights in interp_plan(n):
            selected=[(i,weights[i]) for i in range(lo,min(hi,n)) if weights[i]]
            if not selected:continue
            self.evaluate(A,a,point);self.evaluate(B,b,point)
            self.product(a,b,z)
            cur=1
            for i,w in selected:
                ratio=ar.mul(w,ar.power(cur,4094))
                if ratio!=1:p.gf2_imul(ratio,target=z,field=gf)
                p.cx(z,G[i]);cur=w
            if cur!=1:p.gf2_imul(ar.power(cur,4094),target=z,field=gf)
            p.del_gf2_mul(a,b,target=z,field=gf)
            self.evaluate(B,b,point,True);self.evaluate(A,a,point,True)
        p.free(a+b+z)

    def cross(self,C,S,lo,mid,hi):
        src=mid-lo;dst=hi-mid
        if not src or not dst:return
        A=C[1:min(len(C),src+dst)]
        if not A:return
        self.conv_interval(A,S[lo:mid],[None]*(src-1)+S[mid:hi],src-1,src+dst-1)

    def linear_product(self,q0,q1,A,B):
        if len(A)<6:return super().linear_product(q0,q1,A,B)
        self.conv_interval([q0,q1],A,B,0,len(B))

class Repaired(Interpolation):
    def pivot_flags(self,F,prev,skip,alive,repair,reverse=False):
        p=self.p
        zero,nz1,noskip,can,reg,a=p.alloc_qubits(6)
        p.flip_if_equal(F[0],0,target=zero)
        p.x(noskip);p.cx(skip,noskip)
        p.init_and(prev,noskip,can)
        p.x(zero);p.init_and(can,zero,reg);p.x(zero)
        if len(F)>=4:
            p.flip_if_equal(F[1],0,target=nz1);p.x(nz1)
            p.init_and(can,zero,a)
        if reverse:
            p.cx(skip,alive);p.cx(reg,alive);p.cx(repair,alive)
            if len(F)>=4:p.del_and(a,nz1,repair)
        else:
            if len(F)>=4:p.init_and(a,nz1,repair)
            p.cx(skip,alive);p.cx(reg,alive);p.cx(repair,alive)
        if len(F)>=4:
            p.del_and(can,zero,a)
            p.x(nz1);p.flip_if_equal(F[1],0,target=nz1)
        p.x(zero);p.del_and(can,zero,reg);p.x(zero)
        p.del_and(prev,noskip,can)
        p.cx(skip,noskip);p.x(noskip)
        p.flip_if_equal(F[0],0,target=zero)
        p.free([zero,nz1,noskip,can,reg,a])

    def reciprocal_repaired(self,F,active,regular):
        p=self.p;gf=self.gf;m=len(F)//2
        G=[p.alloc_qubits(12) for _ in range(m)]
        self.low_inverse(F,G,active)
        for w in G:self.pow_inplace(w,2,2048)
        fac,fi,rfac,rfi=(p.alloc_qubits(12) for _ in range(4))
        p.cx(G[0],fac);p.x(fac[0]);p.cx(active,fac[0])
        p.init_and(active,F[0],fi);self.pow_inplace(fi,2,2048)
        p.x(fi[0]);p.cx(active,fi[0])
        # The last word is the original leading zero on the repaired
        # branch, and is not part of its shorter reciprocal.
        p.init_and(regular,G[0],rfac);p.x(rfac[0]);p.cx(regular,rfac[0])
        p.init_and(regular,F[0],rfi);self.pow_inplace(rfi,2,2048)
        p.x(rfi[0]);p.cx(regular,rfi[0])
        self.field_scale(F[-1],rfac,rfi)
        for j in range(1,m):
            self.b.ixor_gf2_mul(G[j],F[-1-2*j],target=F[-1],field=gf,control=regular)
        p.cx(regular,rfi[0]);p.x(rfi[0]);self.pow_inplace(rfi,2048,2);p.del_and(regular,F[0],rfi)
        p.cx(regular,rfac[0]);p.x(rfac[0]);p.del_and(regular,G[0],rfac)
        p.free(rfac+rfi)
        for parity in (0,1):
            words=F[parity:len(F)-1:2];lo=(m+1-parity)//2
            self.triangular_scaled(G,words,lo,len(words),fac,fi)
            if lo<len(words):self.cross(G,words,0,lo,len(words))
        p.cx(active,fi[0]);p.x(fi[0]);self.pow_inplace(fi,2048,2);p.del_and(active,F[0],fi)
        p.cx(active,fac[0]);p.x(fac[0]);p.cx(G[0],fac)
        p.free(fac+fi)
        for w in G:self.pow_inplace(w,2048,2)
        for f,g in zip(F,G):p.cswap(active,f,g)
        self.erase_low(F,G,active)
        for w in G:p.free(w)

    def fraction_repaired(self,S,flags,repairs,reverse=False):
        p=self.p;t=len(flags)
        for i in (range(t-1,-1,-1) if reverse else range(t)):
            F=S[2*i:];f=flags[i];r=repairs[i]
            prev=True if i==0 else flags[i-1]
            skip=False if i==0 else repairs[i-1]
            if not reverse:self.pivot_flags(F,prev,skip,f,r)
            active,regular=p.alloc_qubits(2)
            p.cx(f,active);p.cx(skip,active)
            p.cx(active,regular);p.cx(r,regular)
            if reverse:
                if len(F)>4:self.rotate_if(F[3:],r)
                self.reciprocal_repaired(F,active,regular)
                if len(F)>=4:self.rotate_if(F,r,True)
            else:
                if len(F)>=4:self.rotate_if(F,r)
                self.reciprocal_repaired(F,active,regular)
                if len(F)>4:self.rotate_if(F[3:],r,True)
            p.cx(r,regular);p.cx(active,regular)
            p.cx(skip,active);p.cx(f,active)
            p.free([active,regular])
            if reverse:self.pivot_flags(F,prev,skip,f,r,True)

    def quotient3(self,F,G,flag,qs,clear=False):
        p=self.p;gf=self.gf;d=len(G)-1
        inv,sc=self.b.init_gf2_inverse_with_scaffold(G[d],field=gf)
        mi=p.alloc_qubits(12);p.init_and(flag,inv,mi)
        num=p.alloc_qubits(12);mask=p.alloc_bits(12)
        for k in (range(3) if clear else range(2,-1,-1)):
            p.cx(F[d+k],num)
            terms=[(qs[j],G[d+k-j]) for j in range(k+1,3) if d+k>=j]
            for a,b in terms:self.product(a,b,num)
            if clear:p.del_gf2_mul(num,mi,target=qs[k],field=gf)
            else:self.product(num,mi,qs[k])
            p.hmr(num,mask);p.cz(F[d+k],mask)
            for a,b in terms:p.gf2_phase_by_product(a,b,mask=mask,field=gf)
        p.free(num);p.free(mask)
        p.del_and(flag,inv,mi);p.free(mi)
        self.b.del_gf2_inverse_with_scaffold(G[d],target=inv,scaffold=sc,field=gf)
        p.free(inv+sc)

    def degree_two(self,A,B,flag,reverse=False):
        # Output layout A=old P extended by two, B=old Q extended
        # by one, with a conditional prefix swap to align the banks.
        import kickmix as km
        p=self.p;d=len(B)-2
        qs=[p.alloc_qubits(12) for _ in range(3)]
        slots=[B[-1],A[-2],A[-1]]
        def swap():
            p.cswap(flag,km.array([q for w in A[:d+1] for q in w]),
                    km.array([q for w in B[:d+1] for q in w]))
        if reverse:
            self.quotient3(A,B[:d+1],flag,qs)
            self.conv_interval(qs,B[:d+1],A,0,len(A))
            swap()
            for q,w in zip(qs,slots):p.cswap(flag,q,w)
        else:
            for q,w in zip(qs,slots):p.cswap(flag,q,w)
            swap()
            self.conv_interval(qs,B[:d+1],A,0,len(A))
            self.quotient3(A,B[:d+1],flag,qs,True)
        for q in qs:p.free(q)

    def continuants_repaired(self,S,flags,repairs,one,reverse=False):
        p=self.p;A=[one];B=[];todo=[]
        for i in range(len(flags)-1,-1,-1):
            B=B+[S[2*i+1],S[2*i]]
            todo.append((i,A,B,flags[i],repairs[i],False if i==0 else repairs[i-1]))
            A,B=B,A
        for i,A0,B0,f,r,skip in (reversed(todo) if reverse else todo):
            dg=len(A0)-1;df=dg+1
            reg=p.alloc_qubits(1)[0];p.cx(f,reg);p.cx(r,reg);p.cx(skip,reg)
            q0,q1=(p.alloc_qubits(12) for _ in range(2))
            if reverse:
                if len(A0)>=2:self.degree_two(B0,A0,r,True)
                self.inactive_permutation(A0,B0,f,True)
                self.quotient(B0,A0,df,dg,reg,q0,q1)
                self.linear_product(q0,q1,A0,B0)
                p.cswap(reg,q0,B0[dg]);p.cswap(reg,q1,B0[df])
            else:
                p.cswap(reg,q0,B0[dg]);p.cswap(reg,q1,B0[df])
                self.linear_product(q0,q1,A0,B0)
                self.quotient(B0,A0,df,dg,reg,q0,q1,True)
                self.inactive_permutation(A0,B0,f,False)
                if len(A0)>=2:self.degree_two(B0,A0,r)
            p.free(q0+q1);p.cx(skip,reg);p.cx(r,reg);p.cx(f,reg);p.free(reg)
        return A[::-1],B[::-1]

    def build(self,S,E):
        p=self.p;t=len(S)//2
        one=p.alloc_qubits(12);p.x(one[0])
        flags=p.alloc_qubits(t);repairs=p.alloc_qubits(t)
        with p.mark("repaired_fraction"):self.fraction_repaired(S,flags,repairs)
        with p.mark("repaired_continuants"):C,W=self.continuants_repaired(S,flags,repairs,one)
        with p.mark("repaired_fraction_phase"):self.polynomial_phase(W+[None]*t,C,E,flags,False)
        with p.mark("repaired_continuants_reverse"):self.continuants_repaired(S,flags,repairs,one,True)
        with p.mark("repaired_fraction_reverse"):self.fraction_repaired(S,flags,repairs,True)
        p.x(one[0]);p.free(one+flags+repairs)

def classical_repaired(S):
    S=list(S);t=len(S)//2;flags=[False]*t;rep=[False]*t;i=0
    while i<t:
        k=2*i
        if S[k]:d=1
        elif i+1<t and S[k+1]:d=2
        else:break
        f=S[k+d-1:];g=[ar.power(f[0],4094)]
        for j in range(1,len(f)):
            g.append(ar.xor_sum(ar.mul(f[j-2*l],ar.mul(g[l],g[l])) for l in range(j//2+1)))
        flags[i:i+d]=[True]*d
        if d==2:rep[i]=True;S[k:]=g[:3]+[0]+g[3:]
        else:S[k:]=g
        i+=d
    A=[1];B=[]
    for i in range(t-1,-1,-1):
        q1,q0=S[2*i:2*i+2]
        if i and rep[i-1]:
            A,B=B+[q0,q1],A
        elif rep[i]:
            # A is old P with [zero,q0] appended; B is old Q.
            q2,q1=q1,q0;q0=A[-1]
            new=B+[0,0];old=A[:-2]
            for j in range(len(B)):new[j]=old[j] if j<len(old) else 0
            for j,x in enumerate(B):
                for k,q in enumerate((q0,q1,q2)):new[j+k]^=ar.mul(x,q)
            A,B=new,B+[0]
        elif flags[i]:
            out=B+[0,0]
            for j,v in enumerate(A):
                out[j]^=ar.mul(q0,v);out[j+1]^=ar.mul(q1,v)
            A,B=out,A
        else:A,B=[q0]+A,[q1]+B
    return A[::-1],B[::-1],flags

def repaired_selftest():
    import random
    rng=random.Random(412)
    g=next(a for a in range(2,4096) if all(ar.power(a,4095//p)!=1 for p in (3,5,7,13)))
    for t in (2,4,8,35):
        passed=0
        for trial in range(40):
            w=2 if trial<10 else rng.randrange(t+1)
            roots=rng.sample(range(4095),w);values=[rng.randrange(1,4096) for _ in roots]
            if trial<10:values[1]=ar.mul(values[0],ar.power(g,(roots[0]-roots[1])%4095))
            S=[ar.xor_sum(ar.mul(v,ar.power(g,(j*(i+1))%4095)) for j,v in zip(roots,values)) for i in range(2*t)]
            C,W,f=classical_repaired(S)
            if sum(f)!=w:continue
            assert C[0]
            c0=ar.power(C[0],4094);C=[ar.mul(v,c0) for v in C];W=[ar.mul(v,c0) for v in W]
            expected=[1]
            for j in roots:
                x=ar.power(g,j);expected=[a^b for a,b in zip(expected+[0],[0]+[ar.mul(x,v) for v in expected])]
            assert C==expected+[0]*(t-w),(t,trial,C,expected)
            assert W==[ar.xor_sum(ar.mul(C[j],S[i-j]) for j in range(i+1)) for i in range(t)]
            passed+=1
        assert passed>=38
        print("repaired CF",t,passed,40,flush=True)

def build(m,n,mode):
    import kickmix as km
    p=km.CircuitBuilder()
    S=[p.create_quantum_register(12,name=f"S{i}") for i in range(n)]
    E=[p.create_classical_register(12,name=f"E{i}") for i in range(m)]
    (Repaired if mode else Interpolation)(p,km.GF2Field(12)).build(S,E)
    return p.finish_circuit()

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--m",type=int,default=4095);p.add_argument("--n",type=int,default=70)
    p.add_argument("--block",type=int,choices=(0,1),default=1);p.add_argument("--slots",type=int,default=2)
    p.add_argument("--output",type=Path);p.add_argument("--algebra-only",action="store_true")
    a=p.parse_args()
    if a.algebra_only:rank42();interp_selftest();fraction_selftest();repaired_selftest();return
    c=build(a.m,a.n,a.block)
    print("Native qubits",c.num_qubits,"operations",len(c),"Toffoli-like",c.operation_statistics().num_toffoli_like,flush=True)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    c.to_file(a.output,format="kmb")

if __name__=="__main__":main()

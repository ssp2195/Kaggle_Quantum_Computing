"""Paired projective continued fractions with a repaired first pivot.

For f0!=0 set a=1/f0, c=f1/f0, R=(f_i+c*f_{i-1})_{i>=2}.
The second reciprocal of the original continued fraction is
    a^-2 (R^-1 + a*z^2)/(1+c*z).
Carry a reversible global scale lambda so the whole suffix never
needs multiplication by a^-2. Only the four quotient slots are scaled.
A zero first pivot is handled by the degree-two reciprocal in the same
kernel; a zero second pivot halts this bounded-profile experiment.
"""
from pathlib import Path
import argparse
from .benchmark2_repaired_rotation import Decoder as Parent
from .benchmark2_interpolated_fraction import interp_selftest
from .benchmark2_rank42_compact import rank42
from . import benchmark2_rank45 as ar

class Decoder(Parent):
    def factors(self,F,reg,clear=None):
        p=self.p;gf=self.gf
        raw,sc=self.b.init_gf2_inverse_with_scaffold(F[0],field=gf)
        if clear is None:
            a,ai,c=(p.alloc_qubits(12) for _ in range(3))
            p.init_and(reg,raw,a);p.x(a[0]);p.cx(reg,a[0])
            p.init_and(reg,F[0],ai);p.x(ai[0]);p.cx(reg,ai[0])
            bm=p.alloc_qubits(12);p.init_and(reg,F[1],bm)
            self.product(bm,a,c);p.del_and(reg,F[1],bm);p.free(bm)
        else:
            a,ai,c=clear
            bm=p.alloc_qubits(12);p.init_and(reg,F[1],bm)
            p.del_gf2_mul(bm,a,target=c,field=gf)
            p.del_and(reg,F[1],bm);p.free(bm)
            p.cx(reg,ai[0]);p.x(ai[0]);p.del_and(reg,F[0],ai)
            p.cx(reg,a[0]);p.x(a[0]);p.del_and(reg,raw,a)
            p.free(a+ai+c)
        self.b.del_gf2_inverse_with_scaffold(F[0],target=raw,scaffold=sc,field=gf)
        p.free(raw+sc)
        return (a,ai,c)

    def first_shear(self,F,reg,reverse=False):
        a,ai,c=self.factors(F,reg)
        for i in (range(2,len(F)) if reverse else range(len(F)-1,1,-1)):
            self.product(c,F[i-1],F[i])
        self.factors(F,reg,(a,ai,c))

    def second_shear(self,F,a,c,reg2,reverse=False):
        p=self.p
        cc=p.alloc_qubits(12);p.init_and(reg2,c,cc)
        if not reverse and len(F)>4:p.ccx(reg2,a,F[4])
        for i in (range(len(F)-1,2,-1) if reverse else range(3,len(F))):
            self.product(cc,F[i-1],F[i])
        if reverse and len(F)>4:p.ccx(reg2,a,F[4])
        p.del_and(reg2,c,cc);p.free(cc)

    def update_lambda(self,lam,a,ai,reverse=False):
        self.pow_inplace(a,2,2048);self.pow_inplace(ai,2,2048)
        self.field_scale(lam,ai if reverse else a,a if reverse else ai)
        self.pow_inplace(ai,2048,2);self.pow_inplace(a,2048,2)

    def conditional_inverse(self,w,flag):
        p=self.p;gf=self.gf
        inv,sc=self.b.init_gf2_inverse_with_scaffold(w,field=gf)
        tmp=p.alloc_qubits(12);p.init_and(flag,inv,tmp)
        self.b.del_gf2_inverse_with_scaffold(w,target=inv,scaffold=sc,field=gf);p.free(inv+sc)
        p.cswap(flag,w,tmp)
        inv,sc=self.b.init_gf2_inverse_with_scaffold(w,field=gf)
        p.del_and(flag,inv,tmp)
        self.b.del_gf2_inverse_with_scaffold(w,target=inv,scaffold=sc,field=gf);p.free(inv+sc);p.free(tmp)

    def scale_slots(self,lam,jobs,reverse=False):
        p=self.p;gf=self.gf
        inv,sc=self.b.init_gf2_inverse_with_scaffold(lam,field=gf)
        for words,flag,use_inv in jobs:
            a,b=(inv,lam) if use_inv!=reverse else (lam,inv)
            f,fi=(p.alloc_qubits(12) for _ in range(2))
            p.init_and(flag,a,f);p.x(f[0]);p.cx(flag,f[0])
            p.init_and(flag,b,fi);p.x(fi[0]);p.cx(flag,fi[0])
            for w in words:self.field_scale(w,f,fi)
            p.cx(flag,fi[0]);p.x(fi[0]);p.del_and(flag,b,fi)
            p.cx(flag,f[0]);p.x(f[0]);p.del_and(flag,a,f)
            p.free(f+fi)
        self.b.del_gf2_inverse_with_scaffold(lam,target=inv,scaffold=sc,field=gf);p.free(inv+sc)

    def guarded_reciprocal(self,F,active,full):
        p=self.p;gf=self.gf;m=(len(F)+1)//2
        G=[p.alloc_qubits(12) for _ in range(m)]
        self.low_inverse(F,G,active)
        for w in G:self.pow_inplace(w,2,2048)
        fac,fi=(p.alloc_qubits(12) for _ in range(2))
        p.cx(G[0],fac);p.x(fac[0]);p.cx(active,fac[0])
        p.init_and(active,F[0],fi);self.pow_inplace(fi,2,2048)
        p.x(fi[0]);p.cx(active,fi[0])
        self.field_scale(F[-1],fac,fi)
        if m>1:
            tmp=p.alloc_qubits(12);mask=p.alloc_bits(12)
            for j in range(1,m):self.product(G[j],F[-1-2*j],tmp)
            p.ccx(full,tmp,F[-1])
            p.hmr(tmp,mask)
            for j in range(1,m):p.gf2_phase_by_product(G[j],F[-1-2*j],mask=mask,field=gf)
            p.free(tmp);p.free(mask)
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

    def pair_reciprocal(self,F,reg1,flag2,sing,reverse=False):
        p=self.p
        if reverse:self.list_left(F[:4],sing,True)
        carry=p.alloc_qubits(12)
        p.cswap(reg1,F[1],carry)
        self.list_left(F[1:],reg1)
        self.guarded_reciprocal(F[1:],flag2,sing)
        self.list_left(F[1:],reg1,True)
        p.cswap(reg1,F[1],carry);p.free(carry)
        if not reverse:self.list_left(F[:4],sing)

    def projective(self,S,flags,repairs,lam,reverse=False):
        p=self.p;t=len(flags)
        for i in (reversed(range(0,t,2)) if reverse else range(0,t,2)):
            F=S[2*i:];f=flags[i];sing=repairs[i]
            prev=True if i==0 else flags[i-1]
            if len(F)==2:
                if reverse:
                    self.scale_slots(lam,[(F,f,False)],True)
                    self.reciprocal(F,f);self.leading_flag(F[0],prev,f,True)
                else:
                    self.leading_flag(F[0],prev,f);self.reciprocal(F,f)
                    self.scale_slots(lam,[(F,f,False)])
                continue
            if not reverse:self.pivot_flags(F,prev,False,f,sing)
            reg1,reg2=p.alloc_qubits(2)
            p.cx(f,reg1);p.cx(sing,reg1)
            f2=flags[i+1]
            if reverse:
                p.cx(f2,reg2);p.cx(sing,reg2)
                self.scale_slots(lam,[(F[:2],reg1,False),(F[:2],sing,True),
                                      (F[2:3],f2,True),(F[3:4],reg2,True)],True)
                self.conditional_inverse(lam,sing)
                a,ai,c=self.factors(F,reg1)
                self.update_lambda(lam,a,ai,True)
                self.second_shear(F,a,c,reg2,True)
                self.factors(F,reg1,(a,ai,c))
                self.pair_reciprocal(F,reg1,f2,sing,True)
                p.cx(sing,reg2);p.cx(f2,reg2)
                p.cx(sing,f2);self.leading_flag(F[2],reg1,f2,True)
                self.first_shear(F,reg1,True)
            else:
                self.first_shear(F,reg1)
                self.leading_flag(F[2],reg1,f2);p.cx(sing,f2)
                self.pair_reciprocal(F,reg1,f2,sing)
                p.cx(f2,reg2);p.cx(sing,reg2)
                a,ai,c=self.factors(F,reg1)
                self.second_shear(F,a,c,reg2)
                self.update_lambda(lam,a,ai)
                self.factors(F,reg1,(a,ai,c))
                self.conditional_inverse(lam,sing)
                self.scale_slots(lam,[(F[:2],reg1,False),(F[:2],sing,True),
                                      (F[2:3],f2,True),(F[3:4],reg2,True)])
                p.cx(sing,reg2);p.cx(f2,reg2)
            p.cx(sing,reg1);p.cx(f,reg1);p.free([reg1,reg2])
            if reverse:self.pivot_flags(F,prev,False,f,sing,True)

    def build(self,S,E):
        p=self.p;t=len(S)//2
        one,lam=p.alloc_qubits(12),p.alloc_qubits(12)
        p.x(one[0]);p.x(lam[0])
        flags=p.alloc_qubits(t);rep=p.alloc_qubits(t)
        with p.mark("projective_pairs"):self.projective(S,flags,rep,lam)
        with p.mark("projective_continuants"):C,W=self.continuants_repaired(S,flags,rep,one)
        with p.mark("projective_phase"):self.polynomial_phase(W+[None]*t,C,E,flags,False)
        with p.mark("projective_continuants_reverse"):self.continuants_repaired(S,flags,rep,one,True)
        with p.mark("projective_pairs_reverse"):self.projective(S,flags,rep,lam,True)
        p.x(one[0]);p.x(lam[0]);p.free(one+lam+flags+rep)

def reciprocal(f):
    g=[ar.power(f[0],4094)]
    for i in range(1,len(f)):
        g.append(ar.xor_sum(ar.mul(f[i-2*j],ar.mul(g[j],g[j])) for j in range(i//2+1)))
    return g

def projective_slots(S):
    S=list(S);t=len(S)//2;flags=[False]*t;rep=[False]*t;lam=1
    for i in range(0,t,2):
        k=2*i;F=S[k:]
        if not F[0]:
            if len(F)<4 or not F[1]:break
            g=reciprocal(F[1:]);lam=ar.power(lam,4094)
            S[k:]=[ar.mul(v,ar.power(lam,4094)) for v in g[:3]]+[0]+g[3:]
            flags[i:i+2]=[True,True];rep[i]=True
            continue
        if len(F)==2:
            S[k:]=[ar.mul(v,lam) for v in reciprocal(F)];flags[i]=True;break
        a=ar.power(F[0],4094);c=ar.mul(F[1],a)
        R=[F[j]^ar.mul(c,F[j-1]) for j in range(2,len(F))]
        lam=ar.mul(lam,ar.mul(a,a));flags[i]=True
        S[k:k+2]=[ar.mul(v,lam) for v in F[:2]]
        if not R[0]:S[k+2:]=R;break
        T=reciprocal(R)
        if len(T)>2:T[2]^=a
        for j in range(1,len(T)):T[j]^=ar.mul(c,T[j-1])
        flags[i+1]=True
        S[k+2:]=[ar.mul(v,ar.power(lam,4094)) for v in T[:2]]+T[2:]
    return S,flags,rep

def classical_projective(S):
    S,flags,rep=projective_slots(S);t=len(flags);A=[1];B=[]
    for i in range(t-1,-1,-1):
        q1,q0=S[2*i:2*i+2]
        if i and rep[i-1]:A,B=B+[q0,q1],A
        elif rep[i]:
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

def selftest():
    import random
    rng=random.Random(619)
    g=next(a for a in range(2,4096) if all(ar.power(a,4095//p)!=1 for p in (3,5,7,13)))
    for t in (2,4,8,35):
        passed=0
        for trial in range(60):
            w=2 if trial<15 else rng.randrange(t+1)
            roots=rng.sample(range(4095),w);vals=[rng.randrange(1,4096) for _ in roots]
            if trial<15:vals[1]=ar.mul(vals[0],ar.power(g,(roots[0]-roots[1])%4095))
            S=[ar.xor_sum(ar.mul(v,ar.power(g,(j*(i+1))%4095)) for j,v in zip(roots,vals)) for i in range(2*t)]
            C,W,f=classical_projective(S)
            if sum(f)!=w:continue
            inv=ar.power(C[0],4094);C=[ar.mul(x,inv) for x in C];W=[ar.mul(x,inv) for x in W]
            expected=[1]
            for j in roots:
                x=ar.power(g,j);expected=[a^b for a,b in zip(expected+[0],[0]+[ar.mul(x,v) for v in expected])]
            assert C==expected+[0]*(t-w),(t,trial,C,expected)
            assert W==[ar.xor_sum(ar.mul(C[j],S[i-j]) for j in range(i+1)) for i in range(t)]
            passed+=1
        assert passed>=55
        print("projective pairs",t,passed,60,flush=True)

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
    p.add_argument("--block",type=int,default=1);p.add_argument("--slots",type=int,default=2)
    p.add_argument("--output",type=Path);p.add_argument("--algebra-only",action="store_true")
    a=p.parse_args()
    if a.algebra_only:rank42();interp_selftest();selftest();return
    c=build(a.m,a.n)
    print("Native qubits",c.num_qubits,"operations",len(c),"Toffoli-like",c.operation_statistics().num_toffoli_like,flush=True)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    c.to_file(a.output,format="kmb")

if __name__=="__main__":main()

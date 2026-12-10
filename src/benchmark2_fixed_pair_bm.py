"""Independent fixed-pair Berlekamp–Massey DQI experiment.

The regular profile swaps on even rounds and uses only one saved discrepancy
per pair. Off-profile inputs may get the wrong phase, but all inputs are
reversibly restored. No verifier seeds, shots or error words enter synthesis.
The optional bucket stage similarly accepts bounded slot overflow; both are
judged by the unmodified full verifier, including repetition overhead.
"""
from __future__ import annotations
import argparse
from pathlib import Path
from . import benchmark2_rank45 as ar
from .benchmark2_tower_inverse import TowerBuilder

def classical_locator(s):
    """Standalone algebraic model of the fixed-pair recurrence."""
    t=len(s)//2
    C=[1]+[0]*t
    B=[1]+[0]*t
    for k in range(2*t):
        d=s[k]^ar.xor_sum(ar.mul(C[i],s[k-i]) for i in range(1,min(t,(k+1)//2,k)+1))
        hi=min(t,k//2+1)
        if k%2==0 and B[-1]:
            d=0
        for i in range(1,hi+1):
            C[i]^=ar.mul(d,B[i-1])
        if k%2==0:
            inv=ar.power(d,4094)
            for i in range(1,hi+1):
                B[i-1]^=ar.mul(inv,C[i])
            B[-1]^=inv
        B=[B[-1]]+B[:-1]
    return C

def selftest():
    import random
    rng=random.Random(847213)
    g=next(x for x in range(2,4096) if all(ar.power(x,4095//p)!=1 for p in (3,5,7,13)))
    for t in (2,4,8,35):
        total=100 if t<35 else 40
        passed=0
        for _ in range(total):
            w=rng.randrange(t+1)
            roots=rng.sample(range(4095),w)
            err=[rng.randrange(1,4096) for _ in roots]
            s=[ar.xor_sum(ar.mul(e,ar.power(g,(j*(i+1))%4095)) for j,e in zip(roots,err)) for i in range(2*t)]
            c=classical_locator(s)
            expected=[1]
            for j in roots:
                x=ar.power(g,j)
                expected=[a^b for a,b in zip(expected+[0],[0]+[ar.mul(x,v) for v in expected])]
            passed+=c==expected+[0]*(t-w)
        print("model",t,passed,total,flush=True)
        assert passed>=int(total*.85)
    ar.rank_terms()

class Decoder:
    def __init__(self,p,field):
        self.p=p
        self.gf=field
        self.b=TowerBuilder(p)

    def product(self,a,b,target):
        self.b.ixor_gf2_mul(a,b,target=target,field=self.gf)

    def discrepancy(self,S,C,k,d):
        p=self.p
        p.cx(S[k],d)
        for i in range(1,min(len(C)-1,(k+1)//2,k)+1):
            self.product(C[i],S[k-i],d)

    def erase_discrepancy(self,S,C,k,d):
        p=self.p
        mask=p.alloc_bits(12)
        p.hmr(d,mask)
        p.cz(S[k],mask)
        for i in range(1,min(len(C)-1,(k+1)//2,k)+1):
            p.gf2_phase_by_product(C[i],S[k-i],mask=mask,field=self.gf)
        p.free(mask)

    def flag_parts(self,d,B):
        p=self.p
        a,b=p.alloc_qubits(2)
        p.flip_if_equal(d,0,target=a)
        p.x(a)
        p.flip_if_equal(B[-1],0,target=b)
        return a,b

    def clear_flag_parts(self,d,B,a,b):
        p=self.p
        p.flip_if_equal(B[-1],0,target=b)
        p.x(a)
        p.flip_if_equal(d,0,target=a)
        p.free(a);p.free(b)

    def masked_inverse_xor(self,src,flag,d):
        p=self.p
        inv,sc=self.b.init_gf2_inverse_with_scaffold(src,field=self.gf)
        p.ccx(flag,inv,d)
        self.b.del_gf2_inverse_with_scaffold(src,target=inv,scaffold=sc,field=self.gf)
        p.free(inv+sc)

    def shear_c(self,C,B,d,hi):
        for i in range(1,hi+1):
            self.product(d,B[i-1],C[i])

    def shear_b(self,C,B,d,hi):
        p=self.p
        inv,sc=self.b.init_gf2_inverse_with_scaffold(d,field=self.gf)
        for i in range(1,hi+1):
            self.product(inv,C[i],B[i-1])
        p.cx(inv,B[-1])
        self.b.del_gf2_inverse_with_scaffold(d,target=inv,scaffold=sc,field=self.gf)
        p.free(inv+sc)

    def bm(self,S,C,B,history,flags,reverse=False):
        p=self.p
        t=len(S)//2
        order=range(2*t-1,-1,-1) if reverse else range(2*t)
        for k in order:
            hi=min(t,k//2+1)
            if k%2:
                d=history[k//2]
                if reverse:
                    B=B[1:]+B[:1]
                    self.shear_c(C,B,d,hi)
                    self.erase_discrepancy(S,C,k,d)
                else:
                    self.discrepancy(S,C,k,d)
                    self.shear_c(C,B,d,hi)
                    B=B[-1:]+B[:-1]
                continue
            flag=flags[k//2]
            raw=p.alloc_qubits(12)
            d=p.alloc_qubits(12)
            if reverse:
                self.masked_inverse_xor(B[0],flag,d)
                B=B[1:]+B[:1]
                self.shear_b(C,B,d,hi)
                self.shear_c(C,B,d,hi)
                self.discrepancy(S,C,k,raw)
                p.del_and(flag,raw,d)
                a,b=self.flag_parts(raw,B)
                p.del_and(a,b,flag)
                self.clear_flag_parts(raw,B,a,b)
                self.erase_discrepancy(S,C,k,raw)
            else:
                self.discrepancy(S,C,k,raw)
                a,b=self.flag_parts(raw,B)
                p.init_and(a,b,flag)
                self.clear_flag_parts(raw,B,a,b)
                p.init_and(flag,raw,d)
                self.erase_discrepancy(S,C,k,raw)
                self.shear_c(C,B,d,hi)
                self.shear_b(C,B,d,hi)
                B=B[-1:]+B[:-1]
                self.masked_inverse_xor(B[0],flag,d)
            p.free(raw+d)
        return B

    def evaluator(self,S,C,reverse=False):
        # Omega = (S*C) mod z^t, in-place triangular convolution.
        t=len(S)//2
        for i in (range(t) if reverse else range(t-1,-1,-1)):
            for j in range(1,i+1):
                self.product(C[j],S[i-j],S[i])

    def scale(self,C,W,steps):
        p=self.p;gf=self.gf
        for i in range(1,len(C)):
            f=gf.pow(gf.primitive_element,(-i*steps)%4095)
            if f!=1:p.gf2_imul(f,target=C[i],field=gf)
        for i,w in enumerate(W):
            f=gf.pow(gf.primitive_element,(-(i+1)*steps)%4095)
            if f!=1:p.gf2_imul(f,target=w,field=gf)

    def values_xor(self,C,W,sigma,derivative,omega):
        p=self.p
        for i in range(len(C)):
            p.cx(C[i],sigma)
            if i%2:p.cx(C[i],derivative)
        for w in W:p.cx(w,omega)

    def exact_phase(self,C,W,E):
        p=self.p;gf=self.gf
        sigma,derivative,omega,located=(p.alloc_qubits(12) for _ in range(4))
        flag=p.alloc_qubits(1)[0]
        for j,mask in enumerate(E):
            self.values_xor(C,W,sigma,derivative,omega)
            p.flip_if_equal(sigma,0,target=flag)
            p.init_and(flag,omega,located)
            inv,sc=self.b.init_gf2_inverse_with_scaffold(derivative,field=gf)
            p.gf2_phase_by_product(located,inv,mask=mask,field=gf)
            self.b.del_gf2_inverse_with_scaffold(derivative,target=inv,scaffold=sc,field=gf)
            p.free(inv+sc)
            p.del_and(flag,omega,located)
            p.flip_if_equal(sigma,0,target=flag)
            self.values_xor(C,W,sigma,derivative,omega)
            if j+1<len(E):self.scale(C,W,1)
        self.scale(C,W,1-len(E))
        p.free(sigma+derivative+omega+located);p.free(flag)

    def bucket_phase(self,C,W,E,block,slots):
        # Each root is routed to its rank modulo slots in a block. Overflow
        # may affect phase, never reversibility. HMR of the gathered words
        # is corrected by replaying the selector and applying controlled CZ.
        p=self.p;gf=self.gf
        if slots not in (2,4,8):raise ValueError("slots must be 2,4,8")
        sigma,derivative,omega=(p.alloc_qubits(12) for _ in range(3))
        for start in range(0,len(E),block):
            end=min(start+block,len(E))
            roots=p.alloc_qubits(end-start)
            count=p.alloc_qubits(slots.bit_length()-1)
            sel=p.alloc_qubits(1)[0]
            vals=[(p.alloc_qubits(12),p.alloc_qubits(12),p.alloc_qubits(12)) for _ in range(slots)]
            for j in range(start,end):
                r=roots[j-start]
                self.values_xor(C,W,sigma,derivative,omega)
                p.flip_if_equal(sigma,0,target=r)
                for k,(d,w,m) in enumerate(vals):
                    p.flip_if_equal(count,k,target=sel,control=r)
                    p.ccx(sel,derivative,d);p.ccx(sel,omega,w)
                    p.ccx(sel,E[j],m)
                    p.flip_if_equal(count,k,target=sel,control=r)
                p.iadd(1,target=count,control=r)
                self.values_xor(C,W,sigma,derivative,omega)
                if j+1<end:self.scale(C,W,1)
            measured=[]
            for d,w,m in vals:
                inv,sc=self.b.init_gf2_inverse_with_scaffold(d,field=gf)
                err=p.alloc_qubits(12)
                self.product(w,inv,err)
                p.cz(err,m)
                p.del_gf2_mul(w,inv,target=err,field=gf)
                p.free(err)
                self.b.del_gf2_inverse_with_scaffold(d,target=inv,scaffold=sc,field=gf)
                p.free(inv+sc)
                bits=(p.alloc_bits(12),p.alloc_bits(12),p.alloc_bits(12))
                for x,y in zip((d,w,m),bits):p.hmr(x,y)
                measured.append(bits)
                p.free(d+w+m)
            for j in range(end-1,start-1,-1):
                r=roots[j-start]
                self.values_xor(C,W,sigma,derivative,omega)
                p.isub(1,target=count,control=r)
                for k,(d,w,m) in enumerate(measured):
                    p.flip_if_equal(count,k,target=sel,control=r)
                    for x,y in zip((derivative,omega,E[j]),(d,w,m)):
                        for a,b in zip(x,y):
                            p.push_condition(b);p.cz(sel,a);p.pop_condition()
                    p.flip_if_equal(count,k,target=sel,control=r)
                p.flip_if_equal(sigma,0,target=r)
                self.values_xor(C,W,sigma,derivative,omega)
                if j>start:self.scale(C,W,-1)
            for d,w,m in measured:p.free(d+w+m)
            p.free(roots+count);p.free(sel)
            self.scale(C,W,end-start)
        self.scale(C,W,-len(E))
        p.free(sigma+derivative+omega)

    def build(self,S,E,block,slots):
        p=self.p;t=len(S)//2
        C=[p.alloc_qubits(12) for _ in range(t+1)]
        B=[p.alloc_qubits(12) for _ in range(t+1)]
        hist=[p.alloc_qubits(12) for _ in range(t)]
        flags=p.alloc_qubits(t)
        p.x(C[0][0]);p.x(B[0][0])
        with p.mark("fixed_pair_bm_forward"):B=self.bm(S,C,B,hist,flags)
        with p.mark("triangular_evaluator"):self.evaluator(S,C)
        with p.mark("phase"):
            if block:self.bucket_phase(C,S[:t],E,block,slots)
            else:self.exact_phase(C,S[:t],E)
        with p.mark("triangular_evaluator_inverse"):self.evaluator(S,C,reverse=True)
        with p.mark("fixed_pair_bm_reverse"):B=self.bm(S,C,B,hist,flags,reverse=True)
        p.x(B[0][0]);p.x(C[0][0])
        for w in C+B+hist:p.free(w)
        p.free(flags)

def build(m,n,block=0,slots=4):
    import kickmix as km
    if n%2 or n<2:raise ValueError("even n required")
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

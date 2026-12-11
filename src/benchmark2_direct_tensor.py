"""Rank-adaptive middle products with direct weighted target accumulation.

Choose a certified tensor from ordinary or either transposed polynomial
multiplication, including cyclic and additive-subfield quotient rings.
The rank-one field product is accumulated directly into a chosen output
word. Clifford conjugation broadcasts its weighted contribution to all
other output words, eliminating the separate product accumulator.
"""
from functools import lru_cache
from pathlib import Path
import argparse
from . import benchmark2_rank45 as ar
from .benchmark2_middle_blocks import choice,middle_plan,certify
from .benchmark2_interpolated_fraction import interp_plan,interval_plan
from .benchmark2_transposed_fraction import Transposed,selftest as transpose_selftest
from .benchmark2_compact_transcript import Decoder as Compact,selftest as compact_selftest
from .benchmark2_short_reciprocal import Single as ShortSingle,Paired as ShortPaired
from .benchmark2_fast_convolution import bits

@lru_cache(None)
def evaluation(n):
    return tuple((x,tuple(ar.power(x,i) for i in range(n))) for x,_ in interp_plan(n))

def sparse(v):
    return tuple((i,w) for i,w in enumerate(v) if w)

@lru_cache(None)
def eval_tensor(a,b,lo,hi):
    n,kind=choice(a,b,lo,hi)
    if kind:
        certify(a,b,lo,hi,n,kind)
        base=middle_plan(n,kind)
    else:
        base=interp_plan(a+b-1)
    return tuple((sparse(tuple(ar.power(x,i) for i in range(a))),
                  sparse(tuple(ar.power(x,i) for i in range(b))),
                  tuple((i,w[i]) for i in range(lo,hi) if w[i]))
                 for x,w in base if any(w[lo:hi]))

@lru_cache(None)
def tensor(a,b,lo,hi):
    c=hi-lo
    direct=tuple((tuple((i,1) for i in bits(x)),tuple((i,1) for i in bits(y)),tuple((i,1) for i in bits(w)))
                 for x,y,w in interval_plan(a,b,lo,hi))
    options=[direct,eval_tensor(a,b,lo,hi)]
    # Contract U with AB, reverse B, then transpose the U input and
    # product output. Zero padding outside the requested interval is exact.
    def trans(a,b):
        shift=lo-b+1
        first=max(0,-shift);last=min(b+c-1,a-shift)
        if first>=last:return ()
        base=eval_tensor(c,b,first,last)
        return tuple((tuple((i+shift,w) for i,w in z),
                      tuple((b-1-i,w) for i,w in y),
                      tuple((lo+i,w) for i,w in x)) for x,y,z in base)
    options.append(trans(a,b))
    options.append(tuple((y,x,z) for x,y,z in trans(b,a)))
    plan=min((o for o in options if o),key=len)
    # Complete field-basis tensor equality for all requested coefficients.
    for i in range(a):
        for j in range(b):
            out=[0]*c
            for x,y,z in plan:
                v=ar.mul(dict(x).get(i,0),dict(y).get(j,0))
                if v:
                    for k,w in z:out[k-lo]^=ar.mul(v,w)
            assert out==[int(i+j==k) for k in range(lo,hi)],(a,b,lo,hi,i,j)
    return plan

class DirectTensor(Transposed):
    def weighted_product(self,a,b,G,weights):
        p=self.p;gf=self.gf
        j,wp=weights[0];pivot=G[j]
        def scale(w):
            if w!=1:p.gf2_imul(w,target=pivot,field=gf)
        def broadcast():
            cur=1
            for i,w in weights[1:]:
                scale(ar.mul(w,ar.power(cur,4094)));p.cx(pivot,G[i]);cur=w
            scale(ar.power(cur,4094))
        scale(ar.power(wp,4094));broadcast()
        self.product(a,b,pivot)
        broadcast();scale(wp)

    def conv_interval(self,A,B,G,lo,hi):
        if not A or not B or hi<=lo:return
        hi=min(hi,len(A)+len(B)-1)
        if hi<=lo:return
        sa=max(0,lo-len(B)+1);sb=max(0,lo-len(A)+1)
        A=A[sa:min(len(A),hi)];B=B[sb:min(len(B),hi)]
        G=G[sa+sb:];lo-=sa+sb;hi-=sa+sb
        p=self.p
        x,y=(p.alloc_qubits(12) for _ in range(2))
        for xa,yb,zw in tensor(len(A),len(B),lo,hi):
            if len(xa)==1 and xa[0][1]==1:a=A[xa[0][0]]
            else:a=x;self.linear_eval(A,x,xa)
            if len(yb)==1 and yb[0][1]==1:b=B[yb[0][0]]
            else:b=y;self.linear_eval(B,y,yb)
            self.weighted_product(a,b,G,zw)
            if b is y:self.linear_eval(B,y,yb,True)
            if a is x:self.linear_eval(A,x,xa,True)
        p.free(x+y)

class CompactTensor(DirectTensor,Compact):pass
class ShortTensor(DirectTensor,ShortSingle):pass
class PairedTensor(DirectTensor,ShortPaired):pass

def build(m,n,mode,limit,stage="full"):
    import kickmix as km
    p=km.CircuitBuilder()
    S=[p.create_quantum_register(12,name=f"S{i}") for i in range(n)]
    E=[p.create_classical_register(12,name=f"E{i}") for i in range(m)]
    obj=[CompactTensor,ShortTensor,PairedTensor][mode-1](p,km.GF2Field(12))
    if mode==1:obj.workspace=limit;obj.chunked=True
    else:obj.limit=limit
    if stage=="full":obj.build(S,E)
    else:
        assert mode==1
        t=n//2;obj.base_live=13*n+18
        flags=p.alloc_qubits(t);rep=p.alloc_qubits(t)
        obj.fraction_repaired(S,flags,rep)
        if stage=="continuants":
            one=p.alloc_qubits(12);p.x(one[0])
            obj.continuants_repaired(S,flags,rep,one)
            wt,ptr,tags=obj.pack(flags,rep);flags,rep=obj.unpack(t,wt,ptr,tags)
            obj.continuants_repaired(S,flags,rep,one,True)
            p.x(one[0]);p.free(one)
        obj.fraction_repaired(S,flags,rep,True)
        p.free(flags+rep)
    return p.finish_circuit()

def selftest():
    compact_selftest();transpose_selftest()
    for a,b,lo,hi in [(3,4,2,5),(17,11,10,17),(11,17,10,17),(35,18,17,35),(17,17,0,17),(8,2,0,8)]:
        print("rank-adaptive tensor",a,b,lo,hi,len(tensor(a,b,lo,hi)),flush=True)
    # Test the actual weighted target conjugation on nonzero targets.
    import random
    rng=random.Random(81)
    for _ in range(500):
        w=[rng.randrange(1,4096) for _ in range(4)]
        old=[rng.randrange(4096) for _ in w];q=rng.randrange(4096)
        y=old[:];y[0]=ar.mul(y[0],ar.power(w[0],4094))
        for i in range(1,len(w)):y[i]^=ar.mul(y[0],w[i])
        y[0]^=q
        for i in range(1,len(w)):y[i]^=ar.mul(y[0],w[i])
        y[0]=ar.mul(y[0],w[0])
        assert y==[x^ar.mul(q,c) for x,c in zip(old,w)]

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--m",type=int,default=4095);p.add_argument("--n",type=int,default=70)
    p.add_argument("--block",type=int,choices=(1,2,3),default=1);p.add_argument("--slots",type=int,default=1518)
    p.add_argument("--output",type=Path);p.add_argument("--algebra-only",action="store_true")
    p.add_argument("--targeted",action="store_true")
    a=p.parse_args()
    if a.algebra_only:selftest();return
    if a.targeted:
        import src.benchmark2_repaired_rotation as test
        test.build=lambda m,n,stage="full":build(m,n,a.block,a.slots,stage)
        test.targeted();return
    c=build(a.m,a.n,a.block,a.slots)
    print("Native qubits",c.num_qubits,"operations",len(c),"Toffoli-like",c.operation_statistics().num_toffoli_like,flush=True)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    c.to_file(a.output,format="kmb")

if __name__=="__main__":main()

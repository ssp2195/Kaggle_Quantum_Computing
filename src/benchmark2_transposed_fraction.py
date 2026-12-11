"""Transposed interpolation for truncated middle products.

For output interval [lo,hi), let c=hi-lo and B' reverse B. The
coefficient of A[j] in <U, (AB)[lo:hi]> equals coefficient
j-(lo-(len(B)-1)) of U B'. Transposing a length-(b+c-1) evaluation
algorithm yields a rank <= b+c-1 middle-product algorithm. Choose
the cheapest of ordinary, both transpositions, and existing Karatsuba.
"""
from pathlib import Path
from functools import lru_cache
import argparse
from .benchmark2_short_reciprocal import Single as ShortSingle, Paired as ShortPaired
from .benchmark2_short_reciprocal import ModSingle as ShortModSingle, ModPaired as ShortModPaired
from .benchmark2_short_reciprocal import selftest as short_selftest
from .benchmark2_interpolated_fraction import interp_plan,interp_selftest,repaired_selftest
from .benchmark2_inplace_fraction import interval_plan
from .benchmark2_rank42_compact import rank42
from . import benchmark2_rank45 as ar

@lru_cache(None)
def transpose_plan(a,b,lo,hi):
    c=hi-lo;shift=lo-b+1
    out=[]
    for x,weights in interp_plan(b+c-1):
        linear=tuple((i,weights[i-shift]) for i in range(a)
                     if 0<=i-shift<len(weights) and weights[i-shift])
        if linear:out.append((x,linear))
    return tuple(out)

class Transposed:
    def linear_eval(self,A,tmp,terms,reverse=False):
        p=self.p;gf=self.gf
        if not terms:return
        def scale(w):
            if w!=1:p.gf2_imul(w,target=tmp,field=gf)
        if reverse:
            scale(ar.power(terms[-1][1],4094))
            for k in range(len(terms)-1,0,-1):
                i,w=terms[k];p.cx(A[i],tmp)
                scale(ar.mul(w,ar.power(terms[k-1][1],4094)))
            p.cx(A[terms[0][0]],tmp)
        else:
            p.cx(A[terms[0][0]],tmp)
            for k in range(1,len(terms)):
                i,w=terms[k]
                scale(ar.mul(terms[k-1][1],ar.power(w,4094)))
                p.cx(A[i],tmp)
            scale(terms[-1][1])

    def conv_interval(self,A,B,G,lo,hi):
        if hi<=lo or not A or not B:return
        hi=min(hi,len(A)+len(B)-1)
        if hi<=lo:return
        sa=max(0,lo-len(B)+1);sb=max(0,lo-len(A)+1)
        A=A[sa:min(len(A),hi)];B=B[sb:min(len(B),hi)]
        G=G[sa+sb:];lo-=sa+sb;hi-=sa+sb
        a,b,c=len(A),len(B),hi-lo
        if a+b-1<=min(a+c-1,b+c-1):
            return super().conv_interval(A,B,G,lo,hi)
        if a<b:A,B=B,A;a,b=b,a
        plan=transpose_plan(a,b,lo,hi)
        if len(plan)>=min(a+b-1,len(interval_plan(a,b,lo,hi))):
            return super().conv_interval(A,B,G,lo,hi)
        p=self.p;gf=self.gf
        x,y,z=(p.alloc_qubits(12) for _ in range(3))
        Br=B[::-1]
        for point,terms in plan:
            self.linear_eval(A,x,terms)
            self.evaluate(Br,y,point)
            self.product(x,y,z)
            p.cx(z,G[lo])
            if point:
                for i in range(lo+1,hi):
                    if point!=1:p.gf2_imul(point,target=z,field=gf)
                    p.cx(z,G[i])
                f=ar.power(point,(-(hi-lo-1))%4095)
                if f!=1:p.gf2_imul(f,target=z,field=gf)
            p.del_gf2_mul(x,y,target=z,field=gf)
            self.evaluate(Br,y,point,True)
            self.linear_eval(A,x,terms,True)
        p.free(x+y+z)

class Single(Transposed,ShortSingle):pass
class Paired(Transposed,ShortPaired):pass
class ModSingle(Transposed,ShortModSingle):pass
class ModPaired(Transposed,ShortModPaired):pass

def selftest():
    for a,b,lo,hi in [(7,4,3,7),(13,7,6,13),(19,9,8,19),(35,17,16,35),(16,8,0,8),(15,9,4,10),(9,5,8,12)]:
        plan=transpose_plan(a,b,lo,hi)
        for i in range(a):
            for j in range(b):
                for r in range(hi-lo):
                    v=ar.xor_sum(ar.mul(ar.mul(dict(t).get(i,0),ar.power(x,b-1-j)),ar.power(x,r)) for x,t in plan)
                    assert v==int(i+j==lo+r),(a,b,lo,hi,i,j,r)
    print("Transposed convolution tensor certificate passed",flush=True)

def build(m,n,mode,limit):
    import kickmix as km
    p=km.CircuitBuilder()
    S=[p.create_quantum_register(12,name=f"S{i}") for i in range(n)]
    E=[p.create_classical_register(12,name=f"E{i}") for i in range(m)]
    obj=[Single,Paired,ModSingle,ModPaired][mode-1](p,km.GF2Field(12))
    obj.limit=limit;obj.build(S,E)
    return p.finish_circuit()

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--m",type=int,default=4095);p.add_argument("--n",type=int,default=70)
    p.add_argument("--block",type=int,default=1);p.add_argument("--slots",type=int,default=23)
    p.add_argument("--output",type=Path);p.add_argument("--algebra-only",action="store_true")
    a=p.parse_args()
    if a.algebra_only:rank42();interp_selftest();repaired_selftest();short_selftest();selftest();return
    c=build(a.m,a.n,a.block,a.slots)
    print("Native qubits",c.num_qubits,"operations",len(c),"Toffoli-like",c.operation_statistics().num_toffoli_like,flush=True)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    c.to_file(a.output,format="kmb")

if __name__=="__main__":main()

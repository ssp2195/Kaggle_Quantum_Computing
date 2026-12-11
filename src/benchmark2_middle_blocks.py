"""Middle-product interpolation and blockwise measurement-cleaned reciprocal.

Only the high half of the reciprocal is replaced by short out-of-place
blocks, in decreasing coefficient order. The old block is measured in X;
its phase is corrected after the entire high half has been generated,
using f=g*f^2 and the still-live original low half of f.
Cyclic/subfield interpolation is restricted to intervals that have no
aliasing under the corresponding split modulus.
"""
from functools import lru_cache
from pathlib import Path
import argparse
from . import benchmark2_rank45 as ar
from .benchmark2_repaired_rotation import Decoder as Parent
from .benchmark2_repaired_rotation import targeted as previous_targeted
from .benchmark2_interpolated_fraction import interp_selftest,repaired_selftest,interval_plan
from .benchmark2_rank42_compact import rank42

@lru_cache(None)
def generator():
    return next(a for a in range(2,4096) if all(ar.power(a,4095//p)!=1 for p in (3,5,7,13)))

@lru_cache(None)
def choice(a,b,lo,hi):
    direct=min(len(interval_plan(a,b,lo,hi)),a+b-1)
    options=[(direct,0)]
    for n in range(max(hi,a+b-1-lo),a+b-1):
        if 4095%n==0:options.append((n,1));break
    for n in (2,4,8,16,64):
        if n>=max(hi,a+b-lo) and n<a+b-1:options.append((n,2))
    return min(options)

@lru_cache(None)
def middle_plan(n,kind):
    g=generator()
    if kind==1:
        points=[ar.power(g,(4095//n)*j) for j in range(n)]
        return tuple((x,tuple(ar.power(x,(-i)%4095) for i in range(n))) for x in points)
    assert kind==2
    points=[0]+[ar.power(g,(4095//(n-1))*j) for j in range(n-1)]
    out=[]
    for x in points:
        q=[0]*n;q[-1]=1
        for j in range(n-2,-1,-1):
            q[j]=(1 if j+1==1 else 0)^ar.mul(x,q[j+1])
        assert ar.mul(x,q[0])==0
        out.append((x,tuple(q)))
    return tuple(out)

@lru_cache(None)
def certify(a,b,lo,hi,n,kind):
    plan=middle_plan(n,kind)
    for d in range(a+b-1):
        if kind==1:
            reduced=d%n
        else:
            reduced=d
            while reduced>=n:reduced-=n-1
        assert all((i==d)==(i==reduced) for i in range(lo,hi))
    # Verify the complete Vandermonde inverse in the selected interval.
    for d in range(n):
        vals=[ar.power(x,d) for x,_ in plan]
        for i in range(lo,hi):
            assert ar.xor_sum(ar.mul(v,w[i]) for v,(_,w) in zip(vals,plan))==int(d==i)

@lru_cache(None)
def blocks(m,parity,limit):
    lo=(m+1-parity)//2;hi=(2*m-parity)//2
    # The final odd coefficient is handled independently.
    if parity:hi=m-1
    if hi<=lo:return ()
    dp={lo:(0,())}
    for end in range(lo+1,hi+1):
        dp[end]=min((dp[start][0]+choice(min(m,end),end,start,end)[0],
                     dp[start][1]+((start,end),))
                    for start in range(max(lo,end-limit),end))
    return tuple(reversed(dp[hi][1]))

class Decoder(Parent):
    chunked=True
    workspace=1574

    def conv_interval(self,A,B,G,lo,hi):
        if not A or not B or hi<=lo:return
        A=A[:hi];B=B[:hi]
        n,kind=choice(len(A),len(B),lo,hi)
        if not kind:return super().conv_interval(A,B,G,lo,hi)
        certify(len(A),len(B),lo,hi,n,kind)
        p=self.p;gf=self.gf
        a,b,z=(p.alloc_qubits(12) for _ in range(3))
        for point,weights in middle_plan(n,kind):
            selected=[(i,weights[i]) for i in range(lo,hi) if weights[i]]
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

    def reciprocal_repaired(self,F,active,regular):
        if not self.chunked:return super().reciprocal_repaired(F,active,regular)
        p=self.p;gf=self.gf;m=len(F)//2
        G=[p.alloc_qubits(12) for _ in range(m)]
        self.low_inverse(F,G,active)
        for w in G:self.pow_inplace(w,2,2048)
        # Handle the last word separately: it is excluded from the shorter
        # repaired reciprocal, and is zero on that branch.
        fac,fi=(p.alloc_qubits(12) for _ in range(2))
        p.cx(G[0],fac);p.x(fac[0]);p.cx(active,fac[0])
        p.init_and(active,F[0],fi);self.pow_inplace(fi,2,2048)
        p.x(fi[0]);p.cx(active,fi[0])
        self.field_scale(F[-1],fac,fi)
        if m>1:
            tmp=p.alloc_qubits(12);mask=p.alloc_bits(12)
            for j in range(1,m):self.product(G[j],F[-1-2*j],tmp)
            p.ccx(regular,tmp,F[-1])
            p.hmr(tmp,mask)
            for j in range(1,m):p.gf2_phase_by_product(G[j],F[-1-2*j],mask=mask,field=gf)
            p.free(tmp);p.free(mask)
        p.cx(active,fi[0]);p.x(fi[0]);self.pow_inplace(fi,2048,2);p.del_and(active,F[0],fi)
        p.cx(active,fac[0]);p.x(fac[0]);p.cx(G[0],fac)
        p.free(fac+fi)

        # Physical input words are always live. Reserve enough space for
        # convolution scratch and the global flags, conservatively 64 bits.
        limit=max(2,(self.workspace-self.base_live-12*m-64)//12)
        masks={}
        for parity in (0,1):
            words=F[parity:len(F)-1:2]
            for lo,hi in blocks(m,parity,limit):
                out=[p.alloc_qubits(12) for _ in range(hi-lo)]
                self.conv_interval(G[:hi],words[:hi],[None]*lo+out,lo,hi)
                for j,w in enumerate(out,lo):
                    p.cswap(active,words[j],w)
                    mask=p.alloc_bits(12);p.hmr(w,mask);p.free(w)
                    masks[2*j+parity]=mask
        for w in G:self.pow_inplace(w,2048,2)
        # HMR phase f_i is expressed using the new high g, the low g
        # (still in G), and the old low f. Inactive branches have no
        # measured data; mask the squared low f to suppress corrections.
        sq=p.alloc_qubits(12)
        for j in range(m):
            relevant=[i for i in masks if i>=2*j]
            if not relevant:continue
            p.init_and(active,F[j],sq);self.pow_inplace(sq,2,2048)
            for i in relevant:
                k=i-2*j
                p.gf2_phase_by_product(G[k] if k<m else F[k],sq,mask=masks[i],field=gf)
            self.pow_inplace(sq,2048,2);p.del_and(active,F[j],sq)
        p.free(sq)
        for mask in masks.values():p.free(mask)
        for f,g in zip(F,G):p.cswap(active,f,g)
        self.erase_low(F,G,active)
        for w in G:p.free(w)

    def build(self,S,E):
        self.base_live=12*len(S)+len(S)+12+4
        super().build(S,E)

def build(m,n,mode,stage="full"):
    import kickmix as km
    p=km.CircuitBuilder()
    S=[p.create_quantum_register(12,name=f"S{i}") for i in range(n)]
    E=[p.create_classical_register(12,name=f"E{i}") for i in range(m)]
    obj=Decoder(p,km.GF2Field(12));obj.chunked=mode==1
    obj.base_live=12*n+n+16
    if stage=="full":obj.build(S,E)
    else:
        flags=p.alloc_qubits(n//2);rep=p.alloc_qubits(n//2)
        obj.fraction_repaired(S,flags,rep)
        if stage=="continuants":
            one=p.alloc_qubits(12);p.x(one[0])
            obj.continuants_repaired(S,flags,rep,one)
            obj.continuants_repaired(S,flags,rep,one,True)
            p.x(one[0]);p.free(one)
        obj.fraction_repaired(S,flags,rep,True)
        p.free(flags+rep)
    return p.finish_circuit()

def selftest():
    rank42();interp_selftest();repaired_selftest()
    for a in range(1,36):
        for b in range(1,a+1):
            lo=a//2;hi=a
            n,k=choice(a,b,lo,hi)
            if k:certify(a,b,lo,hi,n,k)
    for m in range(1,36):
        for parity in (0,1):
            got=[j for l,h in blocks(m,parity,8) for j in range(l,h)]
            assert sorted(got)==list(range((m+1-parity)//2,m-parity))

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--m",type=int,default=4095);p.add_argument("--n",type=int,default=70)
    p.add_argument("--block",type=int,choices=(0,1),default=1);p.add_argument("--slots",type=int,default=2)
    p.add_argument("--output",type=Path);p.add_argument("--algebra-only",action="store_true")
    p.add_argument("--targeted",action="store_true")
    a=p.parse_args()
    if a.algebra_only:selftest();return
    if a.targeted:
        import src.benchmark2_repaired_rotation as test
        test.build=lambda m,n,stage="full":build(m,n,a.block,stage)
        test.targeted();return
    c=build(a.m,a.n,a.block)
    print("Native qubits",c.num_qubits,"operations",len(c),"Toffoli-like",c.operation_statistics().num_toffoli_like,flush=True)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    c.to_file(a.output,format="kmb")

if __name__=="__main__":main()

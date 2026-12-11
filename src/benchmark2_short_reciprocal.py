"""Short-scratch characteristic-two reciprocal.

For n coefficients choose k>=ceil(n/3), k<=ceil(n/2). First compute
g[0:k] for g=f^-1, and overwrite the tail with f*g_low^2. The middle
g[k:ceil(n/2)] is already exact since 2k>=ceil(n/2). Its missing squared
contributions only touch output indices >=2k and read old input indices
<n-2k<=k. Stream these contributions in small chunks, then swap the
first k inverse coefficients and erase the original prefix.
"""
from pathlib import Path
import argparse
from .benchmark2_repaired_rotation import Decoder as SingleParent
from .benchmark2_repaired_projective import Decoder as PairedParent
from .benchmark2_crt_phase import CRT
from .benchmark2_modular_phase import Modular
from .benchmark2_rank42_compact import rank42
from .benchmark2_interpolated_fraction import interp_selftest,repaired_selftest

class Short:
    limit=23
    chunk=2

    def short_reciprocal(self,F,active,guards):
        p=self.p;gf=self.gf;N=len(F);m=(N+1)//2
        k=min(m,max(self.limit,(N+2)//3))
        G=[p.alloc_qubits(12) for _ in range(k)]
        self.low_inverse(F,G,active)
        for w in G:self.pow_inplace(w,2,2048)
        fac,fi=(p.alloc_qubits(12) for _ in range(2))
        p.cx(G[0],fac);p.x(fac[0]);p.cx(active,fac[0])
        p.init_and(active,F[0],fi);self.pow_inplace(fi,2,2048)
        p.x(fi[0]);p.cx(active,fi[0])
        # Last one or two padded words need individually guarded sums.
        cut=N-len(guards)
        if guards:
            tmp=p.alloc_qubits(12);mask=p.alloc_bits(12)
            for i,guard in reversed(list(zip(range(cut,N),guards))):
                self.field_scale(F[i],fac,fi)
                terms=[(G[j],F[i-2*j]) for j in range(1,min(k-1,i//2)+1)]
                for a,b in terms:self.product(a,b,tmp)
                p.ccx(guard,tmp,F[i]);p.hmr(tmp,mask)
                for a,b in terms:p.gf2_phase_by_product(a,b,mask=mask,field=gf)
            p.free(tmp);p.free(mask)
        for parity in (0,1):
            words=F[parity:cut:2];lo=(k+1-parity)//2
            self.triangular_scaled(G,words,lo,len(words),fac,fi)
            if lo<len(words):self.cross(G,words,0,lo,len(words))
        p.cx(active,fi[0]);p.x(fi[0]);self.pow_inplace(fi,2048,2);p.del_and(active,F[0],fi)
        p.cx(active,fac[0]);p.x(fac[0]);p.cx(G[0],fac)
        p.free(fac+fi)
        # F[k:m] now contains g[k:m] on active branches, and all
        # old source coefficients needed for their squares lie below k.
        assert 3*k>=N
        for s in range(k,m,self.chunk):
            e=min(m,s+self.chunk)
            A=[p.alloc_qubits(12) for _ in range(s,e)]
            for j,a in zip(range(s,e),A):
                p.init_and(active,F[j],a);self.pow_inplace(a,2,2048)
            for parity in (0,1):
                targets=F[2*s+parity:cut:2]
                if targets:
                    B=F[parity:parity+2*len(targets):2]
                    assert 2*(len(B)-1)+parity<k
                    self.conv_interval(A,B,targets,0,len(targets))
            if guards:
                tmp=p.alloc_qubits(12);mask=p.alloc_bits(12)
                for i,guard in zip(range(cut,N),guards):
                    terms=[(a,F[i-2*j]) for j,a in zip(range(s,e),A) if i>=2*j]
                    if not terms:continue
                    for a,b in terms:self.product(a,b,tmp)
                    p.ccx(guard,tmp,F[i]);p.hmr(tmp,mask)
                    for a,b in terms:p.gf2_phase_by_product(a,b,mask=mask,field=gf)
                p.free(tmp);p.free(mask)
            for j,a in zip(range(s,e),A):
                self.pow_inplace(a,2048,2);p.del_and(active,F[j],a);p.free(a)
        for w in G:self.pow_inplace(w,2048,2)
        for f,g in zip(F,G):p.cswap(active,f,g)
        self.erase_low(F,G,active)
        for w in G:p.free(w)

    def reciprocal_repaired(self,F,active,regular):
        if (len(F)+1)//2<=self.limit:return super().reciprocal_repaired(F,active,regular)
        self.short_reciprocal(F,active,[regular])

    def guarded_reciprocal2(self,F,active,full,normal):
        if (len(F)+1)//2<=self.limit:return super().guarded_reciprocal2(F,active,full,normal)
        p=self.p;ok=p.alloc_qubits(1)[0];p.cx(full,ok);p.cx(normal,ok)
        self.short_reciprocal(F,active,[ok,full])
        p.cx(normal,ok);p.cx(full,ok);p.free(ok)

class FastCRT(CRT):
    def ring_shift(self,W,s,c,flag,reverse=False):
        import kickmix as km
        from . import benchmark2_rank45 as ar
        p=self.p;L=len(W);q,r=divmod(s,L)
        def rot(rev):
            if not r:return
            for bit in range(12):
                lane=km.array([w[bit] for w in W])
                (p.right_rotate if rev else p.left_rotate)(lane,r,control=flag)
        if reverse:rot(True)
        for i,w in enumerate(W):
            f=ar.power(c,q+int(i+r>=L))
            if reverse:f=ar.power(f,4094)
            self.controlled_scale(w,f,flag)
        if not reverse:rot(False)

class Single(Short,FastCRT,SingleParent):pass
class Paired(Short,FastCRT,PairedParent):pass
class ModSingle(Short,Modular,SingleParent):pass
class ModPaired(Short,Modular,PairedParent):pass

def selftest():
    import random
    from . import benchmark2_rank45 as ar
    rng=random.Random(719)
    for n in range(6,71):
        k=(n+2)//3;m=(n+1)//2
        for _ in range(4):
            f=[rng.randrange(1,4096)]+[rng.randrange(4096) for _ in range(n-1)]
            g=[ar.power(f[0],4094)]
            for i in range(1,n):
                g.append(ar.xor_sum(ar.mul(f[i-2*j],ar.power(g[j],2)) for j in range(i//2+1)))
            out=f[:k]+[ar.xor_sum(ar.mul(f[i-2*j],ar.power(g[j],2)) for j in range(min(k-1,i//2)+1)) for i in range(k,n)]
            assert out[k:m]==g[k:m]
            for i in range(2*k,n):
                out[i]^=ar.xor_sum(ar.mul(out[i-2*j],ar.power(out[j],2)) for j in range(k,min(m-1,i//2)+1))
            assert out[k:]==g[k:]
    print("Short reciprocal identity passed",flush=True)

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
    if a.algebra_only:rank42();interp_selftest();repaired_selftest();selftest();return
    c=build(a.m,a.n,a.block,a.slots)
    print("Native qubits",c.num_qubits,"operations",len(c),"Toffoli-like",c.operation_statistics().num_toffoli_like,flush=True)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    c.to_file(a.output,format="kmb")

if __name__=="__main__":main()

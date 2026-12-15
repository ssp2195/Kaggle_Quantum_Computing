"""Quarter-width reciprocal experiment, based on the verified fused decoder.

Reconstruct the overwritten original middle source coefficients on demand.
The original full and singular-pivot semantics are retained. No verifier changes.
"""
from pathlib import Path
import argparse
from . import benchmark2_fused_conjugates as base
from . import benchmark2_rank45 as ar

class Decoder(base.Decoder):
    def short_reciprocal(self,F,active,guards):
        p=self.p;gf=self.gf;N=len(F);m=(N+1)//2
        k=min(m,max(self.limit,(N+3)//4))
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
        # Missing contributions start at 2*k. With 4*k >= N,
        # g[k:m] is exact and all overwritten old sources h >= k
        # lie in this exact middle region. Reconstruct each old f_h
        # from f = g*f^2 using only the untouched low prefix.
        assert 4*k>=N
        for w in G:self.pow_inplace(w,2048,2)
        for s in range(k,m,self.chunk):
            e=min(m,s+self.chunk)
            A=[p.alloc_qubits(12) for _ in range(s,e)]
            for j,a in zip(range(s,e),A):
                p.init_and(active,F[j],a);self.pow_inplace(a,2,2048)
            for parity in (0,1):
                targets=F[2*s+parity:cut:2]
                B=F[parity:min(k,parity+2*len(targets)):2]
                if targets and B:
                    # Zero-extend the source: the remaining old words
                    # are handled by the reconstructed-source pass.
                    self.conv_interval(A,B,targets,0,min(len(targets),len(A)+len(B)-1))
            if guards:
                tmp=p.alloc_qubits(12);mask=p.alloc_bits(12)
                for i,guard in zip(range(cut,N),guards):
                    terms=[(a,F[i-2*j]) for j,a in zip(range(s,e),A) if 0<=i-2*j<k]
                    if not terms:continue
                    for a,b in terms:self.product(a,b,tmp)
                    p.ccx(guard,tmp,F[i]);p.hmr(tmp,mask)
                    for a,b in terms:p.gf2_phase_by_product(a,b,mask=mask,field=gf)
                p.free(tmp);p.free(mask)
            for j,a in zip(range(s,e),A):
                self.pow_inplace(a,2048,2);p.del_and(active,F[j],a);p.free(a)
        # The remaining source words are reconstructed one at a time.
        # They are never updated by this pass (all destinations >= 2*k).
        if N>3*k:
            old,a=(p.alloc_qubits(12) for _ in range(2))
            mask=p.alloc_bits(12)
            for h in range(k,N-2*k):
                assert h<m and h<2*k
                terms=[(G[h-2*r] if h-2*r<k else F[h-2*r],F[r]) for r in range(h//2+1)]
                for g,f in terms:
                    self.pow_inplace(f,2,2048)
                    self.product(g,f,old)
                    self.pow_inplace(f,2048,2)
                for j in range(k,min(m,(N-h+1)//2)):
                    i=2*j+h
                    assert i<N and i>=2*k and j<m
                    p.init_and(active,F[j],a);self.pow_inplace(a,2,2048)
                    if i<cut:self.product(a,old,F[i])
                    else:self.b.ixor_gf2_mul(a,old,target=F[i],field=gf,control=guards[i-cut])
                    self.pow_inplace(a,2048,2);p.del_and(active,F[j],a)
                p.hmr(old,mask)
                for g,f in terms:
                    self.pow_inplace(f,2,2048)
                    p.gf2_phase_by_product(g,f,mask=mask,field=gf)
                    self.pow_inplace(f,2048,2)
            p.free(old+a);p.free(mask)
        for f,g in zip(F,G):p.cswap(active,f,g)
        self.erase_low(F,G,active)
        for w in G:p.free(w)


def build(m,n,limit,stage="full"):
    # Reuse the verified register layout and staged cleanup harness.
    original=base.Decoder
    try:
        base.Decoder=Decoder
        return base.build(m,n,limit,stage)
    finally:
        base.Decoder=original

def selftest():
    import random
    base.selftest()
    rng=random.Random(20261215)
    for N in range(6,71):
        k=(N+3)//4;m=(N+1)//2
        for _ in range(12):
            f=[rng.randrange(1,4096)]+[rng.randrange(4096) for _ in range(N-1)]
            g=[ar.power(f[0],4094)]
            for i in range(1,N):
                g.append(ar.xor_sum(ar.mul(f[i-2*j],ar.power(g[j],2)) for j in range(i//2+1)))
            z=f[:k]+[ar.xor_sum(ar.mul(f[i-2*j],ar.power(g[j],2)) for j in range(min(k-1,i//2)+1)) for i in range(k,N)]
            assert z[k:m]==g[k:m]
            old=lambda h: ar.xor_sum(ar.mul(g[h-2*r] if h-2*r<k else z[h-2*r],ar.power(z[r],2)) for r in range(h//2+1))
            for h in range(k,N-2*k):
                assert old(h)==f[h]
            for j in range(k,m):
                for h in range(N-2*j):
                    z[2*j+h]^=ar.mul(ar.power(z[j],2),z[h] if h<k else old(h))
            assert z[k:]==g[k:]
    print("Quarter-width reciprocal algebra certified on 780 randomized vectors",flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--m",type=int,default=4095);p.add_argument("--n",type=int,default=70)
    p.add_argument("--slots",type=int,default=18)
    p.add_argument("--stage",choices=("full","fraction","continuants"),default="full")
    p.add_argument("--output",type=Path)
    p.add_argument("--algebra-only",action="store_true");p.add_argument("--targeted",action="store_true")
    a=p.parse_args()
    if a.algebra_only:selftest();return
    if a.targeted:
        from . import benchmark2_repaired_projective as test
        # Force the narrower branch even on small singular tests.
        test.build=lambda m,n,mode,stage="full":build(m,n,min(a.slots,max(1,(n-1+3)//4)),stage)
        test.targeted(1);return
    c=build(a.m,a.n,a.slots,a.stage)
    print("Native qubits",c.num_qubits,"operations",len(c),"Toffoli-like",c.operation_statistics().num_toffoli_like,flush=True)
    if a.output:
        a.output.parent.mkdir(parents=True,exist_ok=True);c.to_file(a.output,format="kmb")
if __name__=="__main__":main()

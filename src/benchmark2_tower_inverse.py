"""Tower-norm inversion experiment for DQI, on top of the rank-45 builder.

For a in GF(16^3), q=a^16*a^256 and n=a*q lie in GF(16) for n.
a^-1=q*n^-1 (including zero under the zero-to-zero convention).
All large products are cleaned using native measurement-assisted deletion.
"""
from __future__ import annotations
import argparse
from functools import lru_cache
from pathlib import Path
from . import benchmark2_rank45 as base

@lru_cache(None)
def subfield_inverse():
    g = next(a for a in range(2,4096)
             if all(base.power(a,4095//p)!=1 for p in (3,5,7,13)))
    u,v=base.power(g,1365),base.power(g,273)
    basis=[1,u,v,base.mul(u,v)]
    full=[base.mul(base.power(g,j),x) for j in range(3) for x in basis]
    coord=base.coordinates(full)
    masks=[sum(((coord[1<<i]>>j)&1)<<i for i in range(12)) for j in range(4)]
    vals=[base.power(base.xor_sum(x for i,x in enumerate(basis) if j&(1<<i)),4094)
          for j in range(16)]
    anf=vals[:]
    for i in range(4):
        for j in range(16):
            if j&(1<<i): anf[j]^=anf[j^(1<<i)]
    terms=tuple((j,w) for j,w in enumerate(anf) if w)
    assert not anf[0]
    for a in range(4096):
        q=base.mul(base.power(a,16),base.power(a,256))
        n=base.mul(a,q)
        assert coord[n]<16
        j=coord[n]
        inv=base.xor_sum(w for m,w in terms if j&m==m)
        assert inv==base.power(n,4094)
        assert base.mul(q,inv)==base.power(a,4094)
    return masks,terms

def frobenius_xor(p, inp, target, exp):
    for i in range(12):
        w=base.power(1<<i,exp)
        for j in range(12):
            if w&(1<<j):p.cx(inp[i],target[j])

class TowerBuilder(base.Rank45Builder):
    def _norm_inverse_xor(self,n,target):
        p=self.builder
        masks,terms=subfield_inverse()
        z=p.alloc_qubits(4)
        for i,m in enumerate(masks):base.parity(p,n,m,z[i])
        for m,w in terms:
            controls=[z[i] for i in range(4) if m&(1<<i)]
            chain=p.alloc_qubits(len(controls)-1) if len(controls)>1 else None
            q=controls[0]
            if chain is not None:
                for i,c in enumerate(controls[1:]):
                    p.init_and(q,c,chain[i]);q=chain[i]
            for i in range(12):
                if w&(1<<i):p.cx(q,target[i])
            if chain is not None:
                for i in reversed(range(len(chain))):
                    p.del_and(controls[0] if i==0 else chain[i-1],controls[i+1],chain[i])
                p.free(chain)
        for i,m in enumerate(masks):base.parity(p,n,m,z[i])
        p.free(z)

    def _conjugates(self,a):
        p=self.builder
        c,d=p.alloc_qubits(12),p.alloc_qubits(12)
        frobenius_xor(p,a,c,16);frobenius_xor(p,a,d,256)
        return c,d

    def _clear_conjugates(self,a,c,d):
        p=self.builder
        frobenius_xor(p,a,d,256);frobenius_xor(p,a,c,16)
        p.free(c+d)

    def init_gf2_inverse_with_scaffold(self,input,*,target="alloc",field=None):
        import kickmix as km
        p=self.builder
        field=field or km.GF2Field(len(input))
        if field.degree!=12:
            return p.init_gf2_inverse_with_scaffold(input,target=target,field=field)
        if isinstance(target,str):target=p.alloc_qubits(12)
        q,n,h=(p.alloc_qubits(12) for _ in range(3))
        c,d=self._conjugates(input)
        self.ixor_gf2_mul(c,d,target=q,field=field)
        self._clear_conjugates(input,c,d)
        self.ixor_gf2_mul(input,q,target=n,field=field)
        self._norm_inverse_xor(n,h)
        self.ixor_gf2_mul(q,h,target=target,field=field)
        return target,q+n+h

    def del_gf2_inverse_with_scaffold(self,input,*,target,scaffold,field=None):
        import kickmix as km
        p=self.builder
        field=field or km.GF2Field(len(input))
        if field.degree!=12:
            return p.del_gf2_inverse_with_scaffold(input,target=target,scaffold=scaffold,field=field)
        q,n,h=scaffold[:12],scaffold[12:24],scaffold[24:36]
        p.del_gf2_mul(q,h,target=target,field=field)
        self._norm_inverse_xor(n,h)
        p.del_gf2_mul(input,q,target=n,field=field)
        c,d=self._conjugates(input)
        p.del_gf2_mul(c,d,target=q,field=field)
        self._clear_conjugates(input,c,d)

    def init_gf2_div_with_scaffold(self,lhs,rhs,*,target="alloc",field=None):
        import kickmix as km
        p=self.builder
        field=field or km.GF2Field(len(lhs))
        if field.degree!=12:
            return p.init_gf2_div_with_scaffold(lhs,rhs,target=target,field=field)
        if isinstance(target,str):target=p.alloc_qubits(12)
        inv,scaffold=self.init_gf2_inverse_with_scaffold(rhs,field=field)
        self.ixor_gf2_mul(lhs,inv,target=target,field=field)
        return target,inv+scaffold

    def del_gf2_div_with_scaffold(self,lhs,rhs,*,target,scaffold,field=None):
        import kickmix as km
        p=self.builder
        field=field or km.GF2Field(len(lhs))
        if field.degree!=12:
            return p.del_gf2_div_with_scaffold(lhs,rhs,target=target,scaffold=scaffold,field=field)
        inv,s=scaffold[:12],scaffold[12:]
        p.del_gf2_mul(lhs,inv,target=target,field=field)
        self.del_gf2_inverse_with_scaffold(rhs,target=inv,scaffold=s,field=field)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--reference",type=Path)
    p.add_argument("--output",type=Path)
    p.add_argument("--m",type=int,default=4095)
    p.add_argument("--n",type=int,default=70)
    p.add_argument("--baseline",action="store_true")
    p.add_argument("--algebra-only",action="store_true")
    a=p.parse_args()
    base.rank_terms()
    masks,terms=subfield_inverse()
    print("All 4096 inverse identities certified; subfield ANF terms:",len(terms),flush=True)
    if a.algebra_only:return
    if a.reference is None or a.output is None:p.error("--reference and --output required")
    base.Rank45Builder=TowerBuilder
    c=base.build(a.reference,a.m,a.n,baseline=a.baseline)
    print("Native qubits:",c.num_qubits,"operations:",len(c),"static Toffoli-like:",c.operation_statistics().num_toffoli_like,flush=True)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    c.to_file(a.output,format="kmb")

if __name__=="__main__":main()

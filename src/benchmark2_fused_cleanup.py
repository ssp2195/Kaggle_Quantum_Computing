"""Low-width paired DQI: in-place interpolation and restricted norm products.

This is a separate experimental candidate; the verified direct-tensor
implementation and its receipt remain unchanged. The packed flag prefix
is exact, with no restriction on the number of repaired pivots.
"""
from functools import lru_cache
from pathlib import Path
import argparse
from . import benchmark2_rank45 as ar
from .benchmark2_direct_tensor import PairedTensor, tensor, selftest as tensor_test
from .benchmark2_compact_transcript import Decoder as Compact
from .benchmark2_rank42_compact import Rank42Tower
from .benchmark2_fast_convolution import karatsuba, bits
from .benchmark2_tower_inverse import subfield_inverse

@lru_cache(None)
def linear_plan(images):
    """Row reduction of an invertible binary map, reversed for synthesis."""
    n=len(images)
    rows=[sum(((v>>i)&1)<<j for j,v in enumerate(images)) for i in range(n)]
    ops=[]
    for i in range(n):
        j=next(j for j in range(i,n) if rows[j]&(1<<i))
        if i!=j:
            rows[i],rows[j]=rows[j],rows[i]
            ops.extend(((i,j),(j,i),(i,j)))
        for j in range(n):
            if i!=j and rows[j]&(1<<i):
                rows[j]^=rows[i];ops.append((i,j))
    assert rows==[1<<i for i in range(n)]
    ops=tuple(reversed(ops))
    for i,image in enumerate(images):
        v=1<<i
        for a,b in ops:
            v^=((v>>a)&1)<<b
        assert v==image
    return ops

@lru_cache(None)
def frobenius_plan(exp):
    assert exp>0 and exp&(exp-1)==0
    return linear_plan(tuple(ar.power(1<<i,exp) for i in range(12)))

@lru_cache(None)
def restricted_tensor():
    """GF(16)-scalar multiplication on three GF(16) coordinates.

    Nine Karatsuba products per coordinate; full basis-pair certificate
    on GF(4096) x GF(16). The right operand must lie in the subfield.
    """
    g=next(a for a in range(2,4096) if all(ar.power(a,4095//p)!=1 for p in (3,5,7,13)))
    v=ar.power(g,273)
    small=[ar.power(v,i) for i in range(4)]
    basis=[ar.mul(ar.power(g,j),x) for j in range(3) for x in small]
    coords=ar.coordinates(basis)
    plan=[]
    for j in range(3):
        for a,b,w in karatsuba(4):
            x=sum((((coords[1<<i]>>(4*j))&a).bit_count()&1)<<i for i in range(12))
            y=sum(((coords[1<<i]&b).bit_count()&1)<<i for i in range(12))
            z=ar.mul(ar.power(g,j),ar.xor_sum(ar.power(v,i) for i in bits(w)))
            assert x and y and z
            plan.append((x,y,z))
    assert len(plan)==27
    for i in range(12):
        for h in small:
            got=ar.xor_sum(w for x,y,w in plan if x&(1<<i) and (y&h).bit_count()%2)
            assert got==ar.mul(1<<i,h)
    return tuple(plan)

class RestrictedTower(Rank42Tower):
    def subfield_product(self,a,b,target):
        import kickmix as km
        p=self.builder;x,y,z=p.alloc_qubits(3)
        for ma,mb,w in restricted_tensor():
            ar.parity(p,a,ma,x);ar.parity(p,b,mb,y)
            p.init_and(x,y,z)
            p.cx(z,km.array([target[i] for i in bits(w)]))
            p.del_and(x,y,z)
            ar.parity(p,b,mb,y);ar.parity(p,a,ma,x)
        p.free([x,y,z])

    def init_gf2_inverse_with_scaffold(self,input,*,target="alloc",field=None):
        import kickmix as km
        p=self.builder;field=field or km.GF2Field(len(input))
        if field.degree!=12:
            return super().init_gf2_inverse_with_scaffold(input,target=target,field=field)
        if isinstance(target,str):target=p.alloc_qubits(12)
        q,n,h=(p.alloc_qubits(12) for _ in range(3))
        c,d=self._conjugates(input)
        self.ixor_gf2_mul(c,d,target=q,field=field)
        self._clear_conjugates(input,c,d)
        self.ixor_gf2_mul(input,q,target=n,field=field)
        self._norm_inverse_xor(n,h)
        # h is the inverse of the GF(16) norm (including zero).
        self.subfield_product(q,h,target)
        return target,q+n+h

class PackedTower(RestrictedTower):
    """Retain only the four independent coordinates of each norm word."""
    def init_gf2_inverse_with_scaffold(self,input,*,target="alloc",field=None):
        import kickmix as km
        p=self.builder;field=field or km.GF2Field(len(input))
        if field.degree!=12:
            return super().init_gf2_inverse_with_scaffold(input,target=target,field=field)
        target,sc=super().init_gf2_inverse_with_scaffold(input,target=target,field=field)
        # Change basis in place; the upper eight coordinates vanish exactly.
        for w in (sc[12:24],sc[24:36]):
            for a,b in packed_plan():p.cx(w[a],w[b])
            p.free(w[4:])
        return target,sc[:12]+sc[12:16]+sc[24:28]

    def del_gf2_inverse_with_scaffold(self,input,*,target,scaffold,field=None):
        import kickmix as km
        p=self.builder;field=field or km.GF2Field(len(input))
        if field.degree!=12:
            return super().del_gf2_inverse_with_scaffold(input,target=target,scaffold=scaffold,field=field)
        q,n,h=scaffold[:12],scaffold[12:16],scaffold[16:20]
        # Expand one word at a time; clear its packed coordinates before
        # releasing the temporary field representation.
        nn=n+p.alloc_qubits(8);hh=h+p.alloc_qubits(8)
        for w in (nn,hh):
            for a,b in reversed(packed_plan()):p.cx(w[a],w[b])
        p.del_gf2_mul(q,hh,target=target,field=field)
        self._norm_inverse_xor(nn,hh)
        p.free(hh[4:])
        p.del_gf2_mul(input,q,target=nn,field=field)
        p.free(nn[4:])
        # Exact XOR erasure of the quadratic conjugate product. Avoid
        # reconstructing two full field words; trade nonlinear gates for width.
        self.conjugate_product(input,q)
        # The caller owns target and scaffold, including q; leave them allocated.

@lru_cache(None)
def packed_plan():
    g=next(a for a in range(2,4096) if all(ar.power(a,4095//p)!=1 for p in (3,5,7,13)))
    v=ar.power(g,273)
    basis=[ar.mul(ar.power(g,j),ar.power(v,i)) for j in range(3) for i in range(4)]
    coord=ar.coordinates(basis)
    for a in range(4096):
        assert coord[ar.power(a,273)]<16
    return linear_plan(tuple(coord[1<<i] for i in range(12)))

@lru_cache(None)
def conjugate_plan():
    from .benchmark2_rank42_compact import rank42
    merged={}
    for m,w in rank42():
        a=sum(((ar.power(1<<i,16)&m).bit_count()%2)<<i for i in range(12))
        b=sum(((ar.power(1<<i,256)&m).bit_count()%2)<<i for i in range(12))
        key=tuple(sorted((a,b)))
        merged[key]=merged.get(key,0)^w
    plan=tuple((a,b,w) for (a,b),w in merged.items() if w)
    for x in range(4096):
        assert ar.xor_sum(w for a,b,w in plan if (a&x).bit_count()%2 and (b&x).bit_count()%2)==ar.mul(ar.power(x,16),ar.power(x,256))
    return plan

class FusedTower(PackedTower):
    def conjugate_product(self,input,q):
        import kickmix as km
        p=self.builder;x,y,z=p.alloc_qubits(3)
        for a,b,w in conjugate_plan():
            ar.parity(p,input,a,x)
            if a==b:
                p.cx(x,km.array([q[i] for i in bits(w)]))
            else:
                ar.parity(p,input,b,y)
                p.init_and(x,y,z)
                p.cx(z,km.array([q[i] for i in bits(w)]))
                p.del_and(x,y,z)
                ar.parity(p,input,b,y)
            ar.parity(p,input,a,x)
        p.free([x,y,z])

    def init_gf2_inverse_with_scaffold(self,input,*,target="alloc",field=None):
        import kickmix as km
        p=self.builder;field=field or km.GF2Field(len(input))
        if field.degree!=12:return super().init_gf2_inverse_with_scaffold(input,target=target,field=field)
        if isinstance(target,str):target=p.alloc_qubits(12)
        q,n,h=(p.alloc_qubits(12) for _ in range(3))
        self.conjugate_product(input,q)
        self.ixor_gf2_mul(input,q,target=n,field=field)
        self._norm_inverse_xor(n,h)
        self.subfield_product(q,h,target)
        for w in (n,h):
            for a,b in packed_plan():p.cx(w[a],w[b])
            p.free(w[4:])
        return target,q+n[:4]+h[:4]

class Decoder(PairedTensor):
    alignment_from_weight=Compact.alignment_from_weight
    def __init__(self,p,field):
        super().__init__(p,field);self.b=FusedTower(p)

    def pow_inplace(self,w,exp,inv_exp):
        for a,b in frobenius_plan(exp):self.p.cx(w[a],w[b])

    def eval_pivot(self,A,terms,reverse=False):
        """Temporarily replace one source word by a weighted linear form."""
        p=self.p;gf=self.gf
        pivot=A[terms[0][0]]
        def scale(w):
            if w!=1:p.gf2_imul(w,target=pivot,field=gf)
        if reverse:
            scale(ar.power(terms[-1][1],4094))
            for k in range(len(terms)-1,0,-1):
                i,w=terms[k];p.cx(A[i],pivot)
                scale(ar.mul(w,ar.power(terms[k-1][1],4094)))
        else:
            for k in range(1,len(terms)):
                i,w=terms[k]
                scale(ar.mul(terms[k-1][1],ar.power(w,4094)))
                p.cx(A[i],pivot)
            scale(terms[-1][1])
        return pivot

    def conv_interval(self,A,B,G,lo,hi):
        if not A or not B or hi<=lo:return
        hi=min(hi,len(A)+len(B)-1)
        if hi<=lo:return
        # Disjointness is necessary for input conjugation. Use the original
        # scratch-based kernel for any aliased operands or destination.
        def wires(words):return {q for w in words if w is not None for q in w}
        aa,bb,gg=wires(A),wires(B),wires(G[lo:hi])
        if aa&bb or aa&gg or bb&gg:
            return super().conv_interval(A,B,G,lo,hi)
        sa=max(0,lo-len(B)+1);sb=max(0,lo-len(A)+1)
        A=A[sa:min(len(A),hi)];B=B[sb:min(len(B),hi)]
        G=G[sa+sb:];lo-=sa+sb;hi-=sa+sb
        for xa,yb,zw in tensor(len(A),len(B),lo,hi):
            a=self.eval_pivot(A,xa);b=self.eval_pivot(B,yb)
            self.weighted_product(a,b,G,zw)
            self.eval_pivot(B,yb,True);self.eval_pivot(A,xa,True)

    def pack_prefix(self,flags):
        p=self.p;wt=p.alloc_qubits((len(flags)+1).bit_length())
        for f in flags:p.iadd(1,target=wt,control=f)
        for i,f in enumerate(flags):
            p.flip_if_less_than(wt,i+1,target=f);p.x(f)
        p.free(flags)
        return wt

    def unpack_prefix(self,t,wt):
        p=self.p;flags=p.alloc_qubits(t)
        for i,f in enumerate(flags):
            p.flip_if_less_than(wt,i+1,target=f);p.x(f)
        for f in reversed(flags):p.isub(1,target=wt,control=f)
        p.free(wt)
        return flags

    def build(self,S,E):
        p=self.p;t=len(S)//2
        one,lam=p.alloc_qubits(12),p.alloc_qubits(12)
        p.x(one[0]);p.x(lam[0])
        flags=p.alloc_qubits(t);rep=p.alloc_qubits(t)
        with p.mark("lowwidth_paired_fraction"):self.projective(S,flags,rep,lam)
        with p.mark("lowwidth_paired_continuants"):C,W=self.continuants_repaired(S,flags,rep,one)
        # Every repair sets alive, and its inherited skip implies previous
        # alive. Therefore alive flags form an exact contiguous prefix.
        wt=self.pack_prefix(flags)
        with p.mark("lowwidth_crt_phase"):self.phase_from_weight(W+[None]*t,C,E,wt)
        flags=self.unpack_prefix(t,wt)
        with p.mark("lowwidth_paired_continuants_reverse"):self.continuants_repaired(S,flags,rep,one,True)
        with p.mark("lowwidth_paired_fraction_reverse"):self.projective(S,flags,rep,lam,True)
        p.x(one[0]);p.x(lam[0]);p.free(one+lam+flags+rep)

    def phase_from_weight(self,S,C,E,wt):
        p=self.p;t=len(S)//2
        A,D,pad,a,b=self.alignment_from_weight(C,wt)
        K=len(D);L=(K+5)//2
        U=[p.alloc_qubits(12) for _ in range(L)]
        V=[p.alloc_qubits(12) for _ in range(L)]
        c=p.alloc_qubits(12);offset=p.alloc_qubits((K+5).bit_length()+1)
        def enter():
            af=p.alloc_qubits(K);sf=p.alloc_qubits(K);used=p.alloc_qubits(1)[0]
            self.align(A,D,a,b)
            rec,F=self.shifted_eea(A,D,af,sf,used)
            return af,sf,used,rec,F
        def leave(af,sf,used,rec,F):
            self.shifted_eea(A,D,af,sf,used,True);self.align(A,D,a,b,True)
            p.free(af+sf);p.free(used)
        p.x(U[0][0])
        st=enter();af,sf,used,rec,F=st
        self.gcd_xor([r[:6] for r in rec],F,c);self.offset_add(af,b,offset)
        self.ring_cofactor(rec,U,V,1);leave(*st)
        self.normalize(S[:t],c)
        self.residue_phase(C,S[:t],U,V,E,wt[0],offset,1,2)
        st=enter();rec=st[3]
        self.ring_cofactor(rec,U,V,1,True)
        self.ring_cofactor(rec,U,V,2);leave(*st)
        self.residue_phase(C,S[:t],U,V,E,wt[0],offset,2,1)
        self.normalize(S[:t],c,True)
        st=enter();af,sf,used,rec,F=st
        self.ring_cofactor(rec,U,V,2,True)
        self.offset_add(af,b,offset,True);self.gcd_xor([r[:6] for r in rec],F,c)
        leave(*st)
        p.x(U[0][0])
        p.free(c+offset)
        for w in U+V+pad:p.free(w)
        p.iadd(1,target=b,control=wt[0]);p.cx(a,b)
        p.iadd(wt[1:],target=a);p.isub(t//2+1,target=a)
        p.free(a+b)

def build(m,n,limit,stage="full"):
    import kickmix as km
    p=km.CircuitBuilder()
    S=[p.create_quantum_register(12,name=f"S{i}") for i in range(n)]
    E=[p.create_classical_register(12,name=f"E{i}") for i in range(m)]
    obj=Decoder(p,km.GF2Field(12));obj.limit=limit
    if stage=="full":obj.build(S,E)
    else:
        t=n//2;lam=p.alloc_qubits(12);p.x(lam[0])
        flags=p.alloc_qubits(t);rep=p.alloc_qubits(t)
        obj.projective(S,flags,rep,lam)
        if stage=="continuants":
            one=p.alloc_qubits(12);p.x(one[0])
            obj.continuants_repaired(S,flags,rep,one)
            wt=obj.pack_prefix(flags);flags=obj.unpack_prefix(t,wt)
            obj.continuants_repaired(S,flags,rep,one,True)
            p.x(one[0]);p.free(one)
        obj.projective(S,flags,rep,lam,True)
        p.x(lam[0]);p.free(lam+flags+rep)
    return p.finish_circuit()

def selftest():
    import random
    tensor_test();subfield_inverse();restricted_tensor();packed_plan();conjugate_plan()
    print('Fused conjugate nonlinear rank',sum(a!=b for a,b,w in conjugate_plan()),flush=True)
    for exp in (2,2048):frobenius_plan(exp)
    rng=random.Random(361)
    for n in range(1,20):
        for _ in range(30):
            a=[rng.randrange(4096) for i in range(n)]
            w=[rng.randrange(1,4096) for i in range(n)]
            p=a[0]
            for k in range(1,n):
                p=ar.mul(p,ar.mul(w[k-1],ar.power(w[k],4094)))^a[k]
            p=ar.mul(p,w[-1])
            assert p==ar.xor_sum(ar.mul(x,y) for x,y in zip(a,w))
            p=ar.mul(p,ar.power(w[-1],4094))
            for k in range(n-1,0,-1):
                p=ar.mul(p^a[k],ar.mul(w[k],ar.power(w[k-1],4094)))
            assert p==a[0]
    print("Rank-27 subfield, in-place Frobenius and interpolation certificates passed",flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--m",type=int,default=4095);p.add_argument("--n",type=int,default=70)
    p.add_argument("--slots",type=int,default=23);p.add_argument("--output",type=Path)
    p.add_argument("--algebra-only",action="store_true");p.add_argument("--targeted",action="store_true")
    a=p.parse_args()
    if a.algebra_only:selftest();return
    if a.targeted:
        from . import benchmark2_repaired_projective as test
        test.build=lambda m,n,mode,stage="full":build(m,n,a.slots,stage)
        test.targeted(1);return
    c=build(a.m,a.n,a.slots)
    print("Native qubits",c.num_qubits,"operations",len(c),"Toffoli-like",c.operation_statistics().num_toffoli_like,flush=True)
    a.output.parent.mkdir(parents=True,exist_ok=True);c.to_file(a.output,format="kmb")

if __name__=="__main__":main()

"""Unified repaired continued-fraction updates with compact phase workspace.

Normal and degree-two quotient updates share one truncated convolution.
Only the top three source coefficients are conditionally aligned for
a single quotient inverse. The reciprocal masks the last coefficient
sum once. Phase padding is allocated only during Chien evaluation.
"""
from pathlib import Path
import argparse
from .benchmark2_interpolated_fraction import Repaired as Parent, interp_selftest, repaired_selftest
from .benchmark2_rank42_compact import rank42

class Decoder(Parent):
    def reciprocal_repaired(self,F,active,regular):
        p=self.p;gf=self.gf;m=len(F)//2
        G=[p.alloc_qubits(12) for _ in range(m)]
        self.low_inverse(F,G,active)
        for w in G:self.pow_inplace(w,2,2048)
        fac,fi=(p.alloc_qubits(12) for _ in range(2))
        p.cx(G[0],fac);p.x(fac[0]);p.cx(active,fac[0])
        p.init_and(active,F[0],fi);self.pow_inplace(fi,2,2048)
        p.x(fi[0]);p.cx(active,fi[0])
        # Last word is zero on the repaired branch; any nonzero scale
        # preserves that zero. Mask the whole convolution sum only once.
        self.field_scale(F[-1],fac,fi)
        if m>1:
            tmp=p.alloc_qubits(12);mask=p.alloc_bits(12)
            for j in range(1,m):self.product(G[j],F[-1-2*j],tmp)
            p.ccx(regular,tmp,F[-1])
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


    def quotient_unified(self,F,G,active,repair,qs,clear=False):
        p=self.p;gf=self.gf;j=len(G)-1
        q0,q1,q2=qs
        shifts=list(range(j,max(0,j-3),-1))
        for k in shifts:p.cswap(repair,G[k],G[k-1])
        inv,sc=self.b.init_gf2_inverse_with_scaffold(G[j],field=gf)
        mi=p.alloc_qubits(12);p.init_and(active,inv,mi)
        num=p.alloc_qubits(12);mask=p.alloc_bits(12)
        def numerator(f,terms,factor,target,erase=False):
            p.cx(f,num)
            for a,b in terms:self.product(a,b,num)
            if erase:p.del_gf2_mul(num,factor,target=target,field=gf)
            else:self.product(num,factor,target)
            p.hmr(num,mask);p.cz(f,mask)
            for a,b in terms:p.gf2_phase_by_product(a,b,mask=mask,field=gf)
        def third():
            if j==0:return
            ri=p.alloc_qubits(12);p.init_and(repair,inv,ri)
            terms=[(q1,G[j-1])]
            if j>=2:terms.append((q2,G[j-2]))
            # q0 may hold a normal-branch coefficient; XOR the repaired
            # contribution rather than measurement-deleting a mixed target.
            numerator(F[j-1],terms,ri,q0)
            p.del_and(repair,inv,ri);p.free(ri)
        terms=[(q1,G[j-1])] if j else []
        if clear:
            third()
            p.cswap(repair,q0,q1);p.cswap(repair,q1,q2)
            numerator(F[j],terms,mi,q0,True)
            p.del_gf2_mul(F[j+1],mi,target=q1,field=gf)
        else:
            self.product(F[j+1],mi,q1)
            numerator(F[j],terms,mi,q0)
            p.cswap(repair,q1,q2);p.cswap(repair,q0,q1)
            third()
        p.free(num);p.free(mask)
        p.del_and(active,inv,mi);p.free(mi)
        self.b.del_gf2_inverse_with_scaffold(G[j],target=inv,scaffold=sc,field=gf)
        p.free(inv+sc)
        for k in reversed(shifts):p.cswap(repair,G[k],G[k-1])

    def continuants_repaired(self,S,flags,repairs,one,reverse=False):
        import kickmix as km
        p=self.p;A=[one];B=[];todo=[]
        for i in range(len(flags)-1,-1,-1):
            B=B+[S[2*i+1],S[2*i]]
            todo.append((A,B,flags[i],repairs[i],False if i==0 else repairs[i-1]))
            A,B=B,A
        for G,F,f,r,skip in (reversed(todo) if reverse else todo):
            j=len(G)-1
            active,reg=p.alloc_qubits(2)
            p.cx(f,active);p.cx(skip,active)
            p.cx(active,reg);p.cx(r,reg)
            qs=[p.alloc_qubits(12) for _ in range(3)]
            q0,q1,q2=qs
            def normal_slots():
                p.cswap(reg,q0,F[j]);p.cswap(reg,q1,F[j+1])
            def repair_slots():
                if j:
                    p.cswap(r,q0,G[j]);p.cswap(r,q1,F[j]);p.cswap(r,q2,F[j+1])
            def repair_swap():
                if j:p.cswap(r,km.array([q for w in G[:j] for q in w]),
                              km.array([q for w in F[:j] for q in w]))
            def shear():
                # q2 is zero on normal branches; G[j] is zero on repaired
                # branches. Thus the omitted top product is always zero.
                self.conv_interval(qs,G,F,0,len(F))
            if reverse:
                self.inactive_permutation(G,F,f,True)
                self.quotient_unified(F,G,active,r,qs)
                shear();repair_swap();repair_slots();normal_slots()
            else:
                normal_slots();repair_slots();repair_swap();shear()
                self.quotient_unified(F,G,active,r,qs,True)
                self.inactive_permutation(G,F,f,False)
            for q in qs:p.free(q)
            p.cx(r,reg);p.cx(active,reg);p.cx(skip,active);p.cx(f,active)
            p.free([active,reg])
        return A[::-1],B[::-1]

    def division(self,F,G,df,dg,flag,reverse=False):
        # Scale the quotient slots in place, then use masked copies
        # only for the lower-coefficient shear. Inverse scaffold is not
        # live simultaneously with both quotient-copy words.
        p=self.p;gf=self.gf
        def lower():
            if not dg:return
            q0,q1=(p.alloc_qubits(12) for _ in range(2))
            p.init_and(flag,F[dg],q0);p.init_and(flag,F[df],q1)
            self.conv_interval([q0,q1],G[:dg],F[:dg],0,dg)
            p.del_and(flag,F[df],q1);p.del_and(flag,F[dg],q0)
            p.free(q0+q1)
        if reverse:lower()
        safe=p.alloc_qubits(12);p.init_and(flag,G[dg],safe)
        p.x(safe[0]);p.cx(flag,safe[0])
        inv,sc=self.b.init_gf2_inverse_with_scaffold(safe,field=gf)
        if reverse:self.field_scale(F[dg],safe,inv)
        else:self.field_scale(F[df],inv,safe)
        if dg:
            q1=p.alloc_qubits(12);p.init_and(flag,F[df],q1)
            self.product(q1,G[dg-1],F[dg])
            p.del_and(flag,F[df],q1);p.free(q1)
        if reverse:self.field_scale(F[df],safe,inv)
        else:self.field_scale(F[dg],inv,safe)
        self.b.del_gf2_inverse_with_scaffold(safe,target=inv,scaffold=sc,field=gf)
        p.free(inv+sc)
        p.cx(flag,safe[0]);p.x(safe[0]);p.del_and(flag,G[dg],safe);p.free(safe)
        if not reverse:lower()

    def polynomial_phase(self,S,C,E,flags,borrow):
        p=self.p;t=len(S)//2
        if borrow:self.eliminate_high(S,C)
        self.evaluator(S,C)
        A,D,pad,wt,a,b=self.alignment(C,flags)
        K=len(D);size=K+2
        pool=S[t:] if borrow else []
        extra=[]
        while len(pool)<2*size:
            w=p.alloc_qubits(12);extra.append(w);pool.append(w)
        U,V=pool[:size],pool[size:2*size]
        c=p.alloc_qubits(12);offset=p.alloc_qubits((K+5).bit_length()+1)
        af=p.alloc_qubits(K);sf=p.alloc_qubits(K);used=p.alloc_qubits(1)[0]
        p.x(U[0][0])
        self.align(A,D,a,b)
        rec,F=self.shifted_eea(A,D,af,sf,used)
        self.gcd_xor([r[:6] for r in rec],F,c)
        self.offset_add(af,b,offset)
        self.shifted_cofactor(rec,U,V)
        self.shifted_eea(A,D,af,sf,used,True)
        self.align(A,D,a,b,True)
        p.free(af+sf);p.free(used)
        self.normalize(S[:t],c)
        up=[p.alloc_qubits(12) for _ in range(2)]
        vp=[p.alloc_qubits(12) for _ in range(2)]
        self.shifted_linear_phase(C,S[:t],U+up,V+vp,E,wt[0],offset)
        for w in up+vp:p.free(w)
        self.normalize(S[:t],c,True)
        af=p.alloc_qubits(K);sf=p.alloc_qubits(K);used=p.alloc_qubits(1)[0]
        self.align(A,D,a,b)
        rec,F=self.shifted_eea(A,D,af,sf,used)
        self.shifted_cofactor(rec,U,V,True)
        self.offset_add(af,b,offset,True)
        self.gcd_xor([r[:6] for r in rec],F,c)
        self.shifted_eea(A,D,af,sf,used,True)
        self.align(A,D,a,b,True)
        p.x(U[0][0])
        p.free(c+af+sf+offset);p.free(used)
        for w in extra+pad:p.free(w)
        p.iadd(1,target=b,control=wt[0]);p.cx(a,b)
        p.iadd(wt[1:],target=a);p.isub(t//2+1,target=a)
        for f in reversed(flags):p.isub(1,target=wt,control=f)
        p.free(wt+a+b)
        self.evaluator(S,C,True)
        if borrow:self.eliminate_high(S,C,True)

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
    if a.algebra_only:rank42();interp_selftest();repaired_selftest();return
    c=build(a.m,a.n)
    print("Native qubits",c.num_qubits,"operations",len(c),"Toffoli-like",c.operation_statistics().num_toffoli_like,flush=True)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    c.to_file(a.output,format="kmb")

if __name__=="__main__":main()

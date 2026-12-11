"""Fully repaired projective pairing with cross-block degree-two pivots.

A nominal two-degree block consumes either two regular quotients, a
degree-two quotient, or a degree-one followed by a degree-two quotient.
The latter sets the next block's inherited skip. On inherited-skip
branches the block consumes just its second nominal quotient. All cases
share a single reciprocal kernel of maximum length n-1.
"""
from pathlib import Path
import argparse
from .benchmark2_projective_pairs import Decoder as Parent
from .benchmark2_crt_phase import CRT
from .benchmark2_rank42_compact import rank42
from .benchmark2_interpolated_fraction import interp_selftest,repaired_selftest
from . import benchmark2_rank45 as ar

class Decoder(Parent):
    def guarded_reciprocal2(self,F,active,full,normal):
        p=self.p;gf=self.gf;m=(len(F)+1)//2
        G=[p.alloc_qubits(12) for _ in range(m)]
        self.low_inverse(F,G,active)
        for w in G:self.pow_inplace(w,2,2048)
        fac,fi=(p.alloc_qubits(12) for _ in range(2))
        p.cx(G[0],fac);p.x(fac[0]);p.cx(active,fac[0])
        p.init_and(active,F[0],fi);self.pow_inplace(fi,2,2048)
        p.x(fi[0]);p.cx(active,fi[0])
        last2=max(m,len(F)-2)
        # Original padding words are zero; never add convolution into them.
        ok=p.alloc_qubits(1)[0];p.cx(full,ok);p.cx(normal,ok)
        if last2<len(F):
            tmp=p.alloc_qubits(12);mask=p.alloc_bits(12)
            for i in range(len(F)-1,last2-1,-1):
                self.field_scale(F[i],fac,fi)
                terms=[(G[j],F[i-2*j]) for j in range(1,i//2+1)]
                for x,y in terms:self.product(x,y,tmp)
                p.ccx(full if i==len(F)-1 else ok,tmp,F[i])
                p.hmr(tmp,mask)
                for x,y in terms:p.gf2_phase_by_product(x,y,mask=mask,field=gf)
            p.free(tmp);p.free(mask)
        p.cx(normal,ok);p.cx(full,ok);p.free(ok)
        for parity in (0,1):
            words=F[parity:last2:2];lo=(m+1-parity)//2
            self.triangular_scaled(G,words,lo,len(words),fac,fi)
            if lo<len(words):self.cross(G,words,0,lo,len(words))
        p.cx(active,fi[0]);p.x(fi[0]);self.pow_inplace(fi,2048,2);p.del_and(active,F[0],fi)
        p.cx(active,fac[0]);p.x(fac[0]);p.cx(G[0],fac)
        p.free(fac+fi)
        for w in G:self.pow_inplace(w,2048,2)
        for f,g in zip(F,G):p.cswap(active,f,g)
        self.erase_low(F,G,active)
        for w in G:p.free(w)

    def second_transform(self,G,a,c,reg1,reg2,sing2,reverse=False):
        p=self.p
        normal,sing,do=p.alloc_qubits(3)
        p.init_and(reg1,reg2,normal)
        p.init_and(reg1,sing2,sing)
        p.cx(normal,do);p.cx(sing,do)
        cc,cn=(p.alloc_qubits(12) for _ in range(2))
        p.init_and(do,c,cc);p.init_and(normal,c,cn)
        def correction():
            if len(G)>2:p.ccx(normal,a,G[2])
            if len(G)>3:p.ccx(sing,a,G[3])
        if not reverse:correction()
        for i in (range(len(G)-2,0,-1) if reverse else range(1,len(G)-1)):
            self.product(cn if i==len(G)-2 else cc,G[i-1],G[i])
        if reverse:correction()
        p.del_and(normal,c,cn);p.del_and(do,c,cc);p.free(cc+cn)
        p.cx(sing,do);p.cx(normal,do)
        p.del_and(reg1,sing2,sing);p.del_and(reg1,reg2,normal)
        p.free([normal,sing,do])

    def pair_kernel(self,F,reg1,skip,f2,sing1,sing2,reg2,lam,reverse=False):
        p=self.p
        shift=p.alloc_qubits(1)[0];p.cx(reg1,shift);p.cx(skip,shift)
        if reverse:
            if len(F)>=6:self.list_left(F[2:6],sing2,True)
            self.list_left(F[:4],sing1,True)
        carry=p.alloc_qubits(12);p.cswap(shift,F[1],carry)
        self.list_left(F[1:],shift)
        self.list_left(F[1:],sing2)
        if not reverse:self.guarded_reciprocal2(F[1:],f2,sing1,reg2)
        # On reg1 branches carry is the unmodified original f1.
        a,ai,c=self.factors([F[0],carry],reg1)
        if reverse:self.update_lambda(lam,a,ai,True)
        self.second_transform(F[1:],a,c,reg1,reg2,sing2,reverse)
        if not reverse:self.update_lambda(lam,a,ai)
        self.factors([F[0],carry],reg1,(a,ai,c))
        if reverse:self.guarded_reciprocal2(F[1:],f2,sing1,reg2)
        self.list_left(F[1:],sing2,True)
        self.list_left(F[1:],shift,True)
        p.cswap(shift,F[1],carry);p.free(carry)
        if not reverse:
            self.list_left(F[:4],sing1)
            if len(F)>=6:self.list_left(F[2:6],sing2)
        p.cx(skip,shift);p.cx(reg1,shift);p.free(shift)

    def projective(self,S,flags,repairs,lam,reverse=False):
        p=self.p;t=len(flags)
        for i in (reversed(range(0,t,2)) if reverse else range(0,t,2)):
            F=S[2*i:];f=flags[i];sing1=repairs[i]
            prev=True if i==0 else flags[i-1]
            skip=False if i==0 else repairs[i-1]
            if len(F)==2:
                if not reverse:self.pivot_flags(F,prev,skip,f,sing1)
                active=p.alloc_qubits(1)[0];p.cx(f,active);p.cx(skip,active)
                if reverse:self.scale_slots(lam,[(F,active,False)],True)
                self.reciprocal(F,active)
                if not reverse:self.scale_slots(lam,[(F,active,False)])
                p.cx(skip,active);p.cx(f,active);p.free(active)
                if reverse:self.pivot_flags(F,prev,skip,f,sing1,True)
                continue
            if not reverse:self.pivot_flags(F,prev,skip,f,sing1)
            reg1=p.alloc_qubits(1)[0];p.cx(f,reg1);p.cx(sing1,reg1);p.cx(skip,reg1)
            f2=flags[i+1];sing2=repairs[i+1]
            if not reverse:
                self.first_shear(F,reg1)
                self.pivot_flags(F[2:],f,sing1,f2,sing2)
            reg2,second,flip,skipact=p.alloc_qubits(4)
            p.cx(f2,reg2);p.cx(sing1,reg2);p.cx(sing2,reg2)
            p.cx(reg2,second);p.cx(sing2,second)
            p.init_and(skip,f2,skipact);p.cx(skipact,flip);p.cx(sing1,flip)
            jobs=[(F[:2],reg1,False),(F[:3],sing1,True),
                  (F[2:4],second,True)]
            if len(F)>=6:jobs.append((F[4:5],sing2,True))
            if reverse:
                self.scale_slots(lam,jobs,True)
                self.conditional_inverse(lam,flip)
            self.pair_kernel(F,reg1,skip,f2,sing1,sing2,reg2,lam,reverse)
            if not reverse:
                self.conditional_inverse(lam,flip)
                self.scale_slots(lam,jobs)
            p.cx(sing1,flip);p.cx(skipact,flip);p.del_and(skip,f2,skipact)
            p.cx(sing2,second);p.cx(reg2,second)
            p.cx(sing2,reg2);p.cx(sing1,reg2);p.cx(f2,reg2)
            p.free([reg2,second,flip,skipact])
            if reverse:
                self.pivot_flags(F[2:],f,sing1,f2,sing2,True)
                self.first_shear(F,reg1,True)
            p.cx(skip,reg1);p.cx(sing1,reg1);p.cx(f,reg1);p.free(reg1)
            if reverse:self.pivot_flags(F,prev,skip,f,sing1,True)

class Compact(CRT,Decoder):pass

def build(m,n,mode,stage="full"):
    import kickmix as km
    p=km.CircuitBuilder()
    S=[p.create_quantum_register(12,name=f"S{i}") for i in range(n)]
    E=[p.create_classical_register(12,name=f"E{i}") for i in range(m)]
    obj=(Compact if mode==2 else Decoder)(p,km.GF2Field(12))
    if stage=="full":obj.build(S,E)
    else:
        t=n//2
        lam=p.alloc_qubits(12);p.x(lam[0])
        flags=p.alloc_qubits(t);rep=p.alloc_qubits(t)
        obj.projective(S,flags,rep,lam)
        if stage=="continuants":
            one=p.alloc_qubits(12);p.x(one[0])
            obj.continuants_repaired(S,flags,rep,one)
            obj.continuants_repaired(S,flags,rep,one,True)
            p.x(one[0]);p.free(one)
        obj.projective(S,flags,rep,lam,True)
        p.x(lam[0]);p.free(lam+flags+rep)
    return p.finish_circuit()

def targeted(mode):
    import numpy as np
    import kickmix as km
    n,m,batch=10,63,256
    gf=km.GF2Field(12);g=gf.primitive_element
    rng=np.random.default_rng(716)
    S=np.zeros((batch,n),dtype=np.int64)
    E=rng.integers(0,4096,size=(batch,m),dtype=np.int64)
    phase=np.zeros(batch,dtype=bool)
    # Deliberately generate singular first and second pivots; the latter
    # has f0*f2=f1^2. Solve the quadratic constraint in the last value.
    for k in range(batch):
        w=int(rng.integers(2 if k%2==0 else 3,n//2+1))
        pos=rng.choice(m,size=w,replace=False)
        xs=[int(gf.pow(g,int(j))) for j in pos]
        for attempt in range(4096):
            vals=[int(x) for x in rng.integers(1,4096,size=w)]
            abc=[ar.xor_sum(ar.mul(v,ar.power(x,i+1)) for v,x in zip(vals[:-1],xs[:-1])) for i in range(3)]
            a,b,c=abc;x=xs[-1]
            if k%2==0:
                v=ar.mul(a,ar.power(x,4094))
            else:
                # quadratic terms cancel: (a+vx)(c+vx^3)+(b+vx^2)^2
                den=ar.mul(a,ar.power(x,3))^ar.mul(c,x)
                if not den:continue
                v=ar.mul(ar.mul(a,c)^ar.power(b,2),ar.power(den,4094))
            if not v:continue
            vals[-1]=v
            s=[ar.xor_sum(ar.mul(v,ar.power(x,i+1)) for x,v in zip(xs,vals)) for i in range(n)]
            if k%2==0 and s[0]==0 and s[1]!=0:break
            if k%2==1 and s[0] and ar.mul(s[0],s[2])==ar.power(s[1],2) and s[3]^ar.mul(s[2],ar.mul(s[1],ar.power(s[0],4094))):break
        else:raise RuntimeError('singular test generator failed')
        S[k]=s
        phase[k]=bool(sum((v&int(E[k,j])).bit_count() for j,v in zip(pos,vals))&1)
    def bits(x):
        return ((x[:,:,None]>>np.arange(12))&1).astype(bool).transpose(1,2,0).reshape(-1,batch)
    for stage in ("fraction","continuants","full"):
        c=build(m,n,mode,stage)
        sr=[q for i in range(n) for q in c.register_data[f"S{i}"]]
        er=[q for i in range(m) for q in c.register_data[f"E{i}"]]
        ss=set(sr);anc=km.array([km.q(k) for k in range(c.num_qubits) if km.q(k) not in ss])
        sim=km.Simulator(batch_size=batch,debug_print=False,counting_operations=True,seed=93)
        sim.use_same_registers_as(c)
        sim.write_across_shots(km.array(sr),bits(S));sim.write_across_shots(km.array(er),bits(E))
        sim.do(c)
        ve=(sim.read_across_shots(km.array(sr))^bits(S)).any(axis=0)
        if len(anc):ve|=sim.read_across_shots(anc).any(axis=0)
        expected=phase if stage=="full" else np.zeros(batch,dtype=bool)
        pe=(sim.read_phase_flipped_across_shots()^expected)&~ve
        print("Forced-singular pair",stage,"value errors",int(ve.sum()),"phase errors",int(pe.sum()),flush=True)
        assert not ve.any(),stage
        assert int(pe.sum())<=(2 if stage=="full" else 0),stage

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--m",type=int,default=4095);p.add_argument("--n",type=int,default=70)
    p.add_argument("--block",type=int,default=1);p.add_argument("--slots",type=int,default=2)
    p.add_argument("--output",type=Path);p.add_argument("--algebra-only",action="store_true")
    p.add_argument("--targeted",action="store_true")
    a=p.parse_args()
    if a.algebra_only:rank42();interp_selftest();repaired_selftest();return
    if a.targeted:targeted(a.block);return
    c=build(a.m,a.n,a.block)
    print("Native qubits",c.num_qubits,"operations",len(c),"Toffoli-like",c.operation_statistics().num_toffoli_like,flush=True)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    c.to_file(a.output,format="kmb")

if __name__=="__main__":main()

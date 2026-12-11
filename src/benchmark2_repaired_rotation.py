"""Corrected coefficient rotations for the unified repaired CF decoder.

Kickmix rotates little-endian integers: left_rotate moves coefficient i
to i+1. The explicit adjacent-word permutation here avoids ambiguity.
The targeted native regression includes forced singular leading pivots.
"""
from pathlib import Path
import argparse
from .benchmark2_unified_fraction import Decoder as Parent
from .benchmark2_interpolated_fraction import interp_selftest,repaired_selftest
from .benchmark2_rank42_compact import rank42
from . import benchmark2_rank45 as ar

class Decoder(Parent):
    def list_left(self,words,flag,reverse=False):
        p=self.p
        order=range(len(words)-2,-1,-1) if reverse else range(len(words)-1)
        for i in order:p.cswap(flag,words[i],words[i+1])

    def fraction_repaired(self,S,flags,repairs,reverse=False):
        p=self.p;t=len(flags)
        for i in (range(t-1,-1,-1) if reverse else range(t)):
            F=S[2*i:];f=flags[i];r=repairs[i]
            prev=True if i==0 else flags[i-1]
            skip=False if i==0 else repairs[i-1]
            if not reverse:self.pivot_flags(F,prev,skip,f,r)
            active,regular=p.alloc_qubits(2)
            p.cx(f,active);p.cx(skip,active)
            p.cx(active,regular);p.cx(r,regular)
            if reverse:
                if len(F)>4:self.list_left(F[3:],r)
                self.reciprocal_repaired(F,active,regular)
                if len(F)>=4:self.list_left(F,r,True)
            else:
                if len(F)>=4:self.list_left(F,r)
                self.reciprocal_repaired(F,active,regular)
                if len(F)>4:self.list_left(F[3:],r,True)
            p.cx(r,regular);p.cx(active,regular)
            p.cx(skip,active);p.cx(f,active)
            p.free([active,regular])
            if reverse:self.pivot_flags(F,prev,skip,f,r,True)

    def inactive_permutation(self,A,B,flag,reverse):
        import kickmix as km
        p=self.p;p.x(flag)
        def swap():
            p.cswap(flag,km.array([q for w in A for q in w]),km.array([q for w in B[1:] for q in w]))
        def rotate(rev):
            for _ in range(2):self.list_left(B,flag,not rev)
        if reverse:swap();rotate(True)
        else:rotate(False);swap()
        p.x(flag)

def build(m,n,stage="full"):
    import kickmix as km
    p=km.CircuitBuilder()
    S=[p.create_quantum_register(12,name=f"S{i}") for i in range(n)]
    E=[p.create_classical_register(12,name=f"E{i}") for i in range(m)]
    obj=Decoder(p,km.GF2Field(12))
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

def targeted():
    import numpy as np
    import kickmix as km
    n,m,batch=8,63,256
    gf=km.GF2Field(12);g=gf.primitive_element
    rng=np.random.default_rng(771)
    S=np.zeros((batch,n),dtype=np.int64)
    E=rng.integers(0,4096,size=(batch,m),dtype=np.int64)
    phase=np.zeros(batch,dtype=bool)
    for k in range(batch):
        w=int(rng.integers(2,n//2+1))
        pos=rng.choice(m,size=w,replace=False)
        while True:
            vals=[int(x) for x in rng.integers(1,4096,size=w)]
            s=ar.xor_sum(ar.mul(v,int(gf.pow(g,int(j)))) for j,v in zip(pos[:-1],vals[:-1]))
            if s:break
        vals[-1]=ar.mul(s,ar.power(int(gf.pow(g,int(pos[-1]))),4094))
        S[k]=[ar.xor_sum(ar.mul(v,int(gf.pow(g,(int(j)*(i+1))%4095))) for j,v in zip(pos,vals)) for i in range(n)]
        assert S[k,0]==0
        phase[k]=bool(sum((v&int(E[k,j])).bit_count() for j,v in zip(pos,vals))&1)
    def bits(x):
        return ((x[:,:,None]>>np.arange(12))&1).astype(bool).transpose(1,2,0).reshape(-1,batch)
    for stage in ("fraction","continuants","full"):
        c=build(m,n,stage)
        sr=[q for i in range(n) for q in c.register_data[f"S{i}"]]
        er=[q for i in range(m) for q in c.register_data[f"E{i}"]]
        ss=set(sr)
        anc=km.array([km.q(k) for k in range(c.num_qubits) if km.q(k) not in ss])
        sim=km.Simulator(batch_size=batch,debug_print=False,counting_operations=True,seed=93)
        sim.use_same_registers_as(c)
        sim.write_across_shots(km.array(sr),bits(S));sim.write_across_shots(km.array(er),bits(E))
        sim.do(c)
        ve=(sim.read_across_shots(km.array(sr))^bits(S)).any(axis=0)
        if len(anc):ve|=sim.read_across_shots(anc).any(axis=0)
        expected=phase if stage=="full" else np.zeros(batch,dtype=bool)
        pe=(sim.read_phase_flipped_across_shots()^expected)&~ve
        print("Forced-singular",stage,"value errors",int(ve.sum()),"phase errors",int(pe.sum()),flush=True)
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
    if a.targeted:targeted();return
    c=build(a.m,a.n)
    print("Native qubits",c.num_qubits,"operations",len(c),"Toffoli-like",c.operation_statistics().num_toffoli_like,flush=True)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    c.to_file(a.output,format="kmb")

if __name__=="__main__":main()

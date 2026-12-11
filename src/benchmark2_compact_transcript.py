"""Compress the pivot transcript across the high-workspace phase stage.

The regular-prefix flags are represented by their exact weight. At most
two repaired pivots are accepted; the full reversible transcript is
compressed into two tagged positions and a count. A third repair halts
the decoder before any irreversible state change. All flags are restored
before reversing the continued fraction.
"""
from pathlib import Path
import argparse
from .benchmark2_middle_blocks import Decoder as Parent,selftest

class Decoder(Parent):
    cap=2
    workspace=1524

    def pivot_flags(self,F,prev,skip,alive,repair,count,reverse=False):
        p=self.p
        zero,nz1,noskip,can,reg,a=p.alloc_qubits(6)
        p.flip_if_equal(F[0],0,target=zero)
        p.x(noskip);p.cx(skip,noskip)
        p.init_and(prev,noskip,can)
        p.x(zero);p.init_and(can,zero,reg);p.x(zero)
        if len(F)>=4:
            p.flip_if_equal(F[1],0,target=nz1);p.x(nz1)
            p.init_and(can,zero,a)
            room,guard=p.alloc_qubits(2)
            p.flip_if_less_than(count,self.cap,target=room)
            p.init_and(a,room,guard)
        if reverse:
            p.cx(skip,alive);p.cx(reg,alive);p.cx(repair,alive)
            if len(F)>=4:p.del_and(guard,nz1,repair)
        else:
            if len(F)>=4:p.init_and(guard,nz1,repair)
            p.cx(skip,alive);p.cx(reg,alive);p.cx(repair,alive)
        if len(F)>=4:
            p.del_and(a,room,guard)
            p.flip_if_less_than(count,self.cap,target=room)
            p.free([room,guard])
            p.del_and(can,zero,a)
            p.x(nz1);p.flip_if_equal(F[1],0,target=nz1)
        p.x(zero);p.del_and(can,zero,reg);p.x(zero)
        p.del_and(prev,noskip,can)
        p.cx(skip,noskip);p.x(noskip)
        p.flip_if_equal(F[0],0,target=zero)
        p.free([zero,nz1,noskip,can,reg,a])

    def fraction_repaired(self,S,flags,repairs,reverse=False):
        p=self.p;t=len(flags)
        count=p.alloc_qubits(self.cap.bit_length())
        if reverse:
            for r in repairs:p.iadd(1,target=count,control=r)
        for i in (range(t-1,-1,-1) if reverse else range(t)):
            F=S[2*i:];f=flags[i];r=repairs[i]
            prev=True if i==0 else flags[i-1]
            skip=False if i==0 else repairs[i-1]
            if reverse:p.isub(1,target=count,control=r)
            else:self.pivot_flags(F,prev,skip,f,r,count)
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
            if reverse:self.pivot_flags(F,prev,skip,f,r,count,True)
            else:p.iadd(1,target=count,control=r)
        if not reverse:
            for r in reversed(repairs):p.isub(1,target=count,control=r)
        p.free(count)

    def tag_update(self,ptr,r,tags,i):
        p=self.p;sel=p.alloc_qubits(1)[0]
        for j,tag in enumerate(tags):
            p.flip_if_equal(ptr,j,target=sel,control=r)
            for b,q in enumerate(tag):
                if (i+1)&(1<<b):p.cx(sel,q)
            p.flip_if_equal(ptr,j,target=sel,control=r)
        p.free(sel)

    def xor_flags(self,flags,repairs,wt,tags):
        p=self.p
        for i,(f,r) in enumerate(zip(flags,repairs)):
            p.flip_if_less_than(wt,i+1,target=f);p.x(f)
            for tag in tags:p.flip_if_equal(tag,i+1,target=r)

    def pack(self,flags,repairs):
        p=self.p;t=len(flags)
        wt=p.alloc_qubits((t+1).bit_length())
        ptr=p.alloc_qubits(self.cap.bit_length())
        tags=[p.alloc_qubits(len(wt)) for _ in range(self.cap)]
        for i,(f,r) in enumerate(zip(flags,repairs)):
            p.iadd(1,target=wt,control=f)
            self.tag_update(ptr,r,tags,i)
            p.iadd(1,target=ptr,control=r)
        self.xor_flags(flags,repairs,wt,tags)
        p.free(flags+repairs)
        return wt,ptr,tags

    def unpack(self,t,wt,ptr,tags):
        p=self.p;flags=p.alloc_qubits(t);repairs=p.alloc_qubits(t)
        self.xor_flags(flags,repairs,wt,tags)
        for i in range(t-1,-1,-1):
            p.isub(1,target=ptr,control=repairs[i])
            self.tag_update(ptr,repairs[i],tags,i)
            p.isub(1,target=wt,control=flags[i])
        for tag in tags:p.free(tag)
        p.free(wt+ptr)
        return flags,repairs

    def alignment_from_weight(self,C,wt):
        p=self.p;h=(len(C)-1)//2
        A=C[::2];D=C[1::2];pad=[]
        while len(A)<h+2:
            w=p.alloc_qubits(12);pad.append(w);A.append(w)
        while len(D)<h+1:
            w=p.alloc_qubits(12);pad.append(w);D.append(w)
        a=p.alloc_qubits(len(wt));b=p.alloc_qubits(len(wt))
        p.iadd(h+1,target=a);p.isub(wt[1:],target=a)
        p.cx(a,b);p.isub(1,target=b,control=wt[0])
        return A,D,pad,a,b

    def polynomial_phase(self,S,C,E,wt,borrow):
        p=self.p;t=len(S)//2
        if borrow:self.eliminate_high(S,C)
        self.evaluator(S,C)
        A,D,pad,a,b=self.alignment_from_weight(C,wt)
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
        p.free(a+b)
        self.evaluator(S,C,True)
        if borrow:self.eliminate_high(S,C,True)

    def build(self,S,E):
        p=self.p;t=len(S)//2
        self.base_live=12*len(S)+len(S)+12+4+self.cap.bit_length()
        one=p.alloc_qubits(12);p.x(one[0])
        flags=p.alloc_qubits(t);repairs=p.alloc_qubits(t)
        with p.mark("compact_fraction"):self.fraction_repaired(S,flags,repairs)
        with p.mark("compact_continuants"):C,W=self.continuants_repaired(S,flags,repairs,one)
        wt,ptr,tags=self.pack(flags,repairs)
        with p.mark("compact_polynomial_phase"):self.polynomial_phase(W+[None]*t,C,E,wt,False)
        flags,repairs=self.unpack(t,wt,ptr,tags)
        with p.mark("compact_continuants_reverse"):self.continuants_repaired(S,flags,repairs,one,True)
        with p.mark("compact_fraction_reverse"):self.fraction_repaired(S,flags,repairs,True)
        p.x(one[0]);p.free(one+flags+repairs)

def build(m,n,mode,stage="full"):
    import kickmix as km
    p=km.CircuitBuilder()
    S=[p.create_quantum_register(12,name=f"S{i}") for i in range(n)]
    E=[p.create_classical_register(12,name=f"E{i}") for i in range(m)]
    obj=Decoder(p,km.GF2Field(12));obj.chunked=bool(mode)
    obj.base_live=13*n+18
    if stage=="full":obj.build(S,E)
    else:
        t=n//2;flags=p.alloc_qubits(t);rep=p.alloc_qubits(t)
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

"""Low-workspace truncated Karatsuba and triangular convolution.

A symbolic GF(2) tensor is pruned to the requested coefficient interval.
All leaf field products share three temporary words and are erased by
measurement-assisted product deletion. The in-place triangular transform
preserves its source dependencies by recursive high-before-low ordering.
"""
from functools import lru_cache

def bits(x):
    while x:
        v=x&-x
        yield v.bit_length()-1
        x^=v

@lru_cache(None)
def karatsuba(n):
    if n==1:return ((1,1,1),)
    h=n//2
    out=[]
    for a,b,w in karatsuba(h):
        out.extend(((a,b,w^(w<<h)),
                    (a<<h,b<<h,(w<<h)^(w<<(2*h))),
                    (a^(a<<h),b^(b<<h),w<<h)))
    return tuple(out)

@lru_cache(None)
def cross_plan(src,dst,degree):
    size=src+dst
    maxc=min(degree+1,size)
    n=1<<(max(src,maxc)-1).bit_length()
    am=((1<<maxc)-1)^1
    bm=(1<<src)-1
    wm=((1<<size)-1)^((1<<src)-1)
    merged={}
    for a,b,w in karatsuba(n):
        a&=am;b&=bm;w&=wm
        if a and b and w:merged[a,b]=merged.get((a,b),0)^w
    plan=tuple((a,b,w) for (a,b),w in merged.items() if w)
    direct=tuple((1<<(i-j),1<<j,1<<i)
                 for i in range(src,size) for j in range(src)
                 if i-j<=degree)
    if len(direct)<=len(plan):plan=direct
    # A complete binary-basis tensor certificate for this interval.
    for i in range(1,maxc):
        for j in range(src):
            w=0
            for a,b,z in plan:
                if a&(1<<i) and b&(1<<j):w^=z
            expected=(1<<(i+j))&wm
            assert w==expected
    return plan

class FastConvolution:
    def cross(self,C,S,lo,mid,hi):
        p=self.p;gf=self.gf
        plan=cross_plan(mid-lo,hi-mid,len(C)-1)
        x,y,z=(p.alloc_qubits(12) for _ in range(3))
        for a,b,w in plan:
            ia=tuple(bits(a));ib=tuple(bits(b));iw=tuple(bits(w))
            if len(ia)==len(ib)==len(iw)==1:
                self.product(C[ia[0]],S[lo+ib[0]],S[lo+iw[0]])
                continue
            for i in ia:p.cx(C[i],x)
            for i in ib:p.cx(S[lo+i],y)
            if len(iw)==1:self.product(x,y,S[lo+iw[0]])
            else:
                self.product(x,y,z)
                for i in iw:p.cx(z,S[lo+i])
                p.del_gf2_mul(x,y,target=z,field=gf)
            for i in ib:p.cx(S[lo+i],y)
            for i in ia:p.cx(C[i],x)
        p.free(x+y+z)

    def triangular(self,C,S,lo,hi,reverse=False):
        if hi-lo<=1:return
        mid=(lo+hi)//2
        if reverse:
            self.triangular(C,S,lo,mid,True)
            self.cross(C,S,lo,mid,hi)
            self.triangular(C,S,mid,hi,True)
        else:
            self.triangular(C,S,mid,hi)
            self.cross(C,S,lo,mid,hi)
            self.triangular(C,S,lo,mid)

    def evaluator(self,S,C,reverse=False):
        self.triangular(C,S,0,len(S)//2,reverse)

    def eliminate_high(self,S,C,reverse=False):
        t=len(S)//2
        if reverse:
            self.cross(C,S,0,t,len(S))
            self.triangular(C,S,t,len(S),True)
        else:
            self.triangular(C,S,t,len(S))
            self.cross(C,S,0,t,len(S))

    def erase_high(self,S,C):
        # Optional approximate MBUC: valid exactly when C is a locator
        # for the syndrome input. Incorrect locators may cause value
        # errors; the native verifier must count these, not discard them.
        p=self.p;t=len(S)//2
        mask=p.alloc_bits(12)
        for i in range(len(S)-1,t-1,-1):
            p.hmr(S[i],mask)
            for j in range(1,t+1):
                p.gf2_phase_by_product(C[j],S[i-j],mask=mask,field=self.gf)
        p.free(mask)

    def restore_high(self,S,C):
        # Generate high coefficients from the low syndrome and recurrence.
        # Each high word starts at zero. Do not apply triangular inverse
        # before cross: this is exactly the inverse of elimination.
        self.eliminate_high(S,C,True)

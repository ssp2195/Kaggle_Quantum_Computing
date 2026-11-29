"""Experimental Benchmark I: relative intervals + folded curvature correction.

Original research candidate for ssp2195/Kaggle_Quantum_Computing, benchmark-1.
Place in src/benchmark1_relative_folded.py to use the existing pinned native
Kickmix compiler. Numerical screening works independently of Kickmix.
No native verification or competition score is asserted by this module.
"""
from __future__ import annotations
import argparse
from dataclasses import dataclass, asdict
from functools import lru_cache
from itertools import product as cartesian
import json
from pathlib import Path
import numpy as np

Q=26
TOL=2.0**-24
MAX_X=3_133_452
REFERENCE=2_076_880.0
INCUMBENT=237_684.49222389946
GOAL=REFERENCE/20

@dataclass(frozen=True)
class Config:
    relative: bool=True
    p: int=7
    h: int=10
    sd: int=8
    bz: int=2
    cz: int=2
    dl: int=9
    dq: int=6
    span: int=1
    # A nonnegative hump is zero at both ends of the interval.
    hump: bool=True
    q: int=26
    @property
    def lo(self):return (21 if self.relative else 20)-self.p
    @property
    def frac(self):return 2*self.h-self.sd
    @property
    def entries(self):return (2 if self.relative else 3)*(1<<self.p)
    @property
    def sqwidth(self):return 2*(self.h-1)-self.sd
    def validate(self):
        if not (2<=self.h<=self.lo and 0<=self.sd<2*(self.h-1)):
            raise ValueError('Invalid square geometry')
        if min(self.bz,self.cz,self.dl,self.dq,self.span)<0:
            raise ValueError('Negative parameter')
        if self.p<1 or self.lo<2:raise ValueError('Invalid interval geometry')

def cut_product(a,b,drop):
    """Discard partial products BELOW drop before summation, not after."""
    a=np.asarray(a,dtype=np.int64);b=np.asarray(b,dtype=np.int64)
    ans=a*b
    for j in range(drop):
        ans-=((b>>j)&1)*(a&((1<<(drop-j))-1))*(1<<j)
    return ans>>drop

def folded(r,c):
    hi=np.asarray(r,dtype=np.int64)>>(c.lo-c.h)
    return np.maximum(hi,(1<<c.h)-1-hi)-(1<<(c.h-1))

def curvature_word(r,c):
    w=folded(r,c)
    sq=cut_product(w,w,c.sd)
    top=(1<<(c.h-1))-1
    return int(cut_product(top,top,c.sd))-sq if c.hump else sq

def row_z(index,r,c):
    r=np.asarray(r,dtype=np.float64)/(1<<c.lo)
    if c.relative:
        j=(1<<c.p)+(index%(1<<c.p)); factor=1<<(index>>c.p)
    else:j=(1<<c.p)+index;factor=1
    return factor*(j+r)/(1<<c.p)

def words(b,g,r,c):
    return cut_product(b,r,c.dl),cut_product(g,curvature_word(r,c),c.dq)

def phase_from_words(a,l,k,c):
    return (a/2.**c.q-l/2.**(c.q+c.lo-c.bz-c.dl)
            +(-1 if c.hump else 1)*k/2.**(c.q+c.frac-c.cz-c.dq))

@lru_cache(maxsize=32)
def fit(c):
    c.validate()
    H=1<<c.lo;r=np.arange(H,dtype=np.int64);sq=curvature_word(r,c)
    out=np.zeros((c.entries,3),dtype=np.int64)
    worst=0.;peak=None;failures=0
    nodes=.5+.5*np.cos(np.pi*(np.arange(3)+.5)/3)
    matrix=np.column_stack([np.ones(3),-nodes,(nodes-.5)**2])
    sign=-1 if c.hump else 1
    for ind in range(c.entries):
        z=row_z(ind,r,c); desired=(1<<c.q)/np.sqrt(z);weight=np.sqrt(z)/2.**(c.q-24)
        v=np.linalg.solve(matrix,(1<<c.q)/np.sqrt(row_z(ind,nodes*H,c)))
        b0=round(float(v[1])/(1<<c.bz));g0=round(float(v[2])/(1<<c.cz))
        best=(float('inf'),None,None,None,None)
        for db in range(-c.span,c.span+1):
            b=b0+db
            if b<0:continue
            lin=cut_product(b,r,c.dl)/2.**(c.lo-c.bz-c.dl)
            for dg in range(-c.span,c.span+1):
                g=g0+dg
                if g<0:continue
                quad=cut_product(g,sq,c.dq)/2.**(c.frac-c.cz-c.dq)
                wanted=desired+lin-sign*quad
                mid=(wanted.max()+wanted.min())/2
                for a in (int(np.floor(mid)),int(np.ceil(mid))):
                    if a<0:continue
                    e=np.abs((a-wanted)*weight)
                    loss=float(e.max())
                    if loss<best[0]:best=(loss,a,b,g,int(np.argmax(e)))
        err,a,b,g,arg=best
        if a is None:raise RuntimeError('No nonnegative fit')
        out[ind]=[a,b,g];failures+=int(err>1)
        if err>worst:worst=err;peak=(ind,arg)
    out.setflags(write=False)
    return out,dict(normalized_points=c.entries*H,failed_rows=failures,
                    max_error_ratio=worst,worst_address_and_residual=peak,
                    coefficient_widths=[int(out[:,i].max()).bit_length() for i in range(3)])

def legal_certificate(c):
    """Independent full legal domain and exact cyclic-rotation pad proof."""
    table,screen=fit(c)
    wa,wb,wg=screen['coefficient_widths']
    widths=(wa,wb+c.lo-c.dl,wg+c.sqwidth-c.dq)
    if min(widths)<1:raise ValueError('Invalid multiplier output width')
    fracs=(c.q,c.q+c.lo-c.bz-c.dl,c.q+c.frac-c.cz-c.dq)
    pads=[0,0,0];failures=0;worst=0.;worst_x=0
    checked=0
    for begin in range(1,MAX_X+1,131072):
        x=np.arange(begin,min(begin+131072,MAX_X+1),dtype=np.int64)
        # frexp is exact for these integer arguments: e is bit_length.
        e=np.frexp(x.astype(float))[1].astype(np.int64)
        s=(22-e)//2;m=x<<(2*s)
        if c.relative:
            parity=(m>>21)&1;y=m<<(1-parity)
            idx=((y>>c.lo)&((1<<c.p)-1))+(parity<<c.p)
            r=y&((1<<c.lo)-1)
        else:
            idx=(m>>c.lo)-(1<<c.p);r=m&((1<<c.lo)-1)
        a,b,g=table[idx].T;l,k=words(b,g,r,c)
        for i,(word,width) in enumerate(zip((a,l,k),widths)):
            if np.any(word<0) or np.any(word>=(1<<width)):
                raise RuntimeError('Word overflow')
            shifted=word<<s
            pads[i]=max(pads[i],int(shifted.max()).bit_length()-width)
        phase=np.ldexp(phase_from_words(a,l,k,c),s.astype(np.int32)-10)
        target=1/np.sqrt(x.astype(float));err=np.abs(phase-target)/(TOL*target)
        failures+=int(np.count_nonzero(err>1));checked+=len(x)
        if float(err.max())>worst:worst=float(err.max());worst_x=int(x[np.argmax(err)])
    return dict(legal_inputs_checked=checked,failures=failures,max_error_ratio=worst,
                worst_x=worst_x,word_widths=list(widths),word_fraction_bits=list(fracs),
                safe_pads=pads,normalized=screen,passes=failures==0)

def partial_products(na,nb,d):
    return sum(max(0,na-max(0,d-j)) for j in range(nb))

def proxy(c,cert):
    """Structural counts, NOT native Toffoli count or score."""
    wa,wb,wg=cert['normalized']['coefficient_widths'];p0,p1,p2=cert['safe_pads']
    aw,lw,qw=cert['word_widths'];base=26+int(c.relative)
    linear=partial_products(wb,c.lo,c.dl)
    square_pairs=sum(i+j>=c.sd for i in range(c.h-1) for j in range(i+1,c.h-1))
    square_diag=sum(2*i>=c.sd for i in range(c.h-1))
    quadratic=partial_products(c.sqwidth,wg,c.dq)
    # Live data only, excludes builder internals/AND/adder/ROM scratch.
    return dict(linear_partial_products=linear,square_cross_terms=square_pairs,
        square_diagonal_terms=square_diag,quadratic_partial_products=quadratic,
        combined_source_terms=linear+square_pairs+square_diag+quadratic,
        all_coefficient_live_data_peak=max(base+wa+wb+wg+p0,base+wb+wg+lw+p1,base+wb+wg+c.sqwidth+qw+p2),
        staged_coefficient_live_data_peak=max(base+wa+p0,base+wb+lw+p1,base+wg+c.sqwidth+qw+p2),
        separate_phase_word_bits=sum(cert['word_widths'])+sum(cert['safe_pads']))

def exhaustive_small_tests():
    # Independent definition tests, not only comparisons to the same formula.
    for na in range(1,7):
        for nb in range(1,6):
            a=np.arange(1<<na,dtype=np.int64)[:,None];b=np.arange(1<<nb,dtype=np.int64)[None,:]
            for d in range(na+nb):
                ref=np.zeros((len(a),b.shape[1]),dtype=np.int64)
                for i in range(na):
                    for j in range(nb):
                        if i+j>=d:ref+=(((a>>i)&1)*((b>>j)&1))<<(i+j-d)
                if not np.array_equal(cut_product(a,b,d),ref):raise AssertionError((na,nb,d))
    for n in range(2,13):
        w=np.arange(1<<n,dtype=np.int64)
        for d in range(2*n):
            rows=[]
            for i in range(n):
                terms=[]
                if 2*i>=d:terms.append((2*i-d,None))
                for j in range(i+1,n):
                    if i+j>=d:terms.append((i+j+1-d,j))
                if terms:
                    start=min(p for p,j in terms);end=max(p for p,j in terms)
                    row=np.zeros_like(w)
                    for pos,j in terms:
                        term=(w>>i)&1 if j is None else ((w>>i)&1)&((w>>j)&1)
                        row+=term<<(pos-start)
                    rows.append((start,end-start+2,row))
            acc=np.zeros_like(w)
            def update(acc,start,length,row,inv=False):
                mask=(1<<length)-1
                new=((acc>>start)&mask)
                new=(new-row if inv else new+row)&mask
                return (acc&~(mask<<start))|(new<<start)
            for start,length,row in rows:acc=update(acc,start,length,row)
            if np.any(acc!=cut_product(w,w,d)):raise AssertionError(('square rows',n,d))
            for start,length,row in reversed(rows):acc=update(acc,start,length,row,True)
            if np.any(acc):raise AssertionError(('square inverse',n,d))
    return True

def native_build(c,*,schedule='staged',rom_mode='qrom',row_mode='controlled', orientation=0, row_budget=6, row_policy=0):
    """Uses the *real* native Kickmix package and existing v9 primitives.

    This entry point requires native testing before promotion. All arithmetic
    uses the same numerical cuts and full legal-domain proven phase padding.
    Staged mode removes A and B before loading the next coefficient.
    """
    import kickmix as km
    from .benchmark1_binary_block_normalizer import normalize_binary_block,denormalize_binary_block
    from .benchmark1_first_row_specialization import mul_first_row,square_first_row
    from .benchmark1_zero_residual_pad import phase_with_pad
    from .benchmark1_pruned_anf_rom import binary_pruned_rom
    from .hybrid_kickmix import resource_counts
    if schedule not in ('joint','staged','ab','bc'):raise ValueError('Unknown schedule')
    if rom_mode not in ('qrom','anf'):raise ValueError('Unknown ROM mode')
    if row_mode not in ('controlled','and_row'):raise ValueError('Unknown row mode')
    cert=legal_certificate(c)
    if not cert['passes']:raise ValueError(str(cert))
    table,_=fit(c);wa,wb,wg=cert['normalized']['coefficient_widths'];pads=cert['safe_pads'];fracs=cert['word_fraction_bits']
    widths=(wa,wb,wg);cols=[list(map(int,table[:,i])) for i in range(3)]
    if not c.relative:cols=[[0]*(1<<c.p)+v for v in cols]
    b=km.CircuitBuilder();x=b.create_quantum_register(22,name='x')
    flags,s=normalize_binary_block(b,x)
    parity=None
    if c.relative:
        parity_reg=b.alloc_qubits(1);b.reset(parity_reg);parity=parity_reg[0];b.cx(x[21],parity)
        b.x(parity);b.left_rotate(x,1,control=parity);b.x(parity)
        addr=km.array(list(x[c.lo:21])+[parity])
    else:addr=x[c.lo:]
    r=x[:c.lo]
    def lookup(tgt,values,erase=False):
        if erase:b.del_lookup(table=values,address=addr,target=tgt)
        elif rom_mode=='qrom':b.init_lookup(table=values,address=addr,target=tgt)
        else:binary_pruned_rom(b,addr,tgt,values)
    def allocate(i):
        word=b.alloc_qubits(widths[i]);lookup(word,cols[i]);return word
    def release(word,i):lookup(word,cols[i],True);b.free(word)
    def multiply(a,z,dest,d,inv=False,swap=False,stage=0):
        if swap:a,z=z,a
        if row_mode=='controlled':return mul_first_row(b,a,z,dest,d,inv)
        rows=[j for j in range(len(z)) if max(0,d-j)<len(a)]
        if not rows:return
        first=rows[0]
        for j in (reversed(rows) if inv else rows):
            start=max(0,d-j);offset=j+start-d;source=a[start:]
            if j==first:
                for i,q in enumerate(source):b.ccx(q,z[j],dest[offset+i])
                continue
            # Use measured AND rows only when their temporary allocation fits the budget.
            if len(source)+1>row_budget or (row_policy==1 and stage==1) or (row_policy==2 and stage==0):
                if inv:b.isub(source,target=dest[offset:offset+len(source)+1],control=z[j])
                else:b.iadd(source,target=dest[offset:offset+len(source)+1],control=z[j])
                continue
            row=b.alloc_qubits(len(source)+1);b.reset(row)
            for i,q in enumerate(source):b.init_and(q,z[j],row[i])
            if inv:b.isub(row,target=dest[offset:offset+len(row)])
            else:b.iadd(row,target=dest[offset:offset+len(row)])
            for i in reversed(range(len(source))):b.del_and(source[i],z[j],row[i])
            b.free(row)
    if schedule=='joint':
        joined=[a|(v<<wa)|(g<<(wa+wb)) for a,v,g in zip(*cols)]
        whole=b.alloc_qubits(wa+wb+wg);lookup(whole,joined)
        a,beta,gamma=whole[:wa],whole[wa:wa+wb],whole[wa+wb:]
    elif schedule=='ab':
        joined=[a|(v<<wa) for a,v in zip(cols[0],cols[1])]
        whole=b.alloc_qubits(wa+wb);lookup(whole,joined)
        a,beta=whole[:wa],whole[wa:]
    else:a=allocate(0)
    phase_with_pad(b,a,s,fracs[0],+1,pads[0]);release(a,0)
    if schedule=='staged':beta=allocate(1)
    elif schedule=='bc':
        joined=[v|(g<<wb) for v,g in zip(cols[1],cols[2])]
        whole=b.alloc_qubits(wb+wg);lookup(whole,joined)
        beta,gamma=whole[:wb],whole[wb:]
    lin=b.alloc_qubits(cert['word_widths'][1]);b.reset(lin)
    multiply(beta,r,lin,c.dl,swap=bool(orientation&1));phase_with_pad(b,lin,s,fracs[1],-1,pads[1]);multiply(beta,r,lin,c.dl,True,swap=bool(orientation&1));b.free(lin)
    if schedule in ('staged','ab'):release(beta,1);gamma=allocate(2)
    elif schedule=='bc':release(beta,1)
    # Fold toward the central bin using a negative control on the top bit.
    hi=r[c.lo-c.h:];fold=hi[:-1];sgn=hi[-1]
    def toggle_fold():
        b.x(sgn)
        for q in fold:b.cx(sgn,q)
        b.x(sgn)
    toggle_fold()
    sq=b.alloc_qubits(c.sqwidth);b.reset(sq)
    square_first_row(b,fold,sq,c.sd)
    if c.hump:
        top=(1<<(c.h-1))-1;constant=(int(cut_product(top,top,c.sd))+1)%(1<<c.sqwidth)
        b.x(sq)
        if constant:b.iadd(constant,target=sq)
    quad=b.alloc_qubits(cert['word_widths'][2]);b.reset(quad)
    multiply(sq,gamma,quad,c.dq,swap=bool(orientation&2),stage=1)
    phase_with_pad(b,quad,s,fracs[2],-1 if c.hump else +1,pads[2])
    multiply(sq,gamma,quad,c.dq,True,swap=bool(orientation&2),stage=1);b.free(quad)
    if c.hump:
        if constant:b.isub(constant,target=sq)
        b.x(sq)
    square_first_row(b,fold,sq,c.sd,True);b.free(sq);toggle_fold()
    if schedule=='joint':
        values=[v|(g<<wb) for v,g in zip(cols[1],cols[2])]
        bc=whole[wa:];lookup(bc,values,True);b.free(bc)
    else:release(gamma,2)
    if c.relative:
        b.x(parity);b.right_rotate(x,1,control=parity);b.x(parity)
        b.cx(x[21],parity);b.free(parity)
    denormalize_binary_block(b,x,flags,s)
    circuit=b.finish_circuit()
    return circuit,resource_counts(circuit)

def common_certificate(c):
    """Certify common integer phase lattice and carry-isolated A split.

    The correction terms are nonnegative integers on the SAME phase lattice.
    Low A is encoded with a redundant leading 1, eliminating any borrow
    into the delayed high A word during both subtractions.
    """
    if not c.hump or c.lo-c.bz-c.dl or c.frac-c.cz-c.dq:
        raise ValueError('Common accumulator requires equal integer scales and negative correction terms')
    table,screen=fit(c);r=np.arange(1<<c.lo,dtype=np.int64)
    max_corr=0
    for a,b,g in table:
        l,k=words(int(b),int(g),r,c)
        max_corr=max(max_corr,int((l+k).max()))
    m=max(1,max_corr.bit_length());wa=screen['coefficient_widths'][0]
    if m>=wa or np.any((table[:,0]>>m)<1):raise ValueError('Cannot use carry-isolated intercept split')
    mask=(1<<m)-1;peak=0.;bad=0;exact_bad=0;checked=0;pad=0;worst_x=0
    tol_scale=1<<24
    lower=(tol_scale-1)**2 << (2*(c.q+10-24))
    upper=(tol_scale+1)**2 << (2*(c.q+10-24))
    for begin in range(1,MAX_X+1,131072):
        x=np.arange(begin,min(begin+131072,MAX_X+1),dtype=np.int64)
        s=(22-np.frexp(x.astype(float))[1].astype(np.int64))//2
        norm=x<<(2*s)
        if c.relative:
            par=(norm>>21)&1;y=norm<<(1-par)
            idx=((y>>c.lo)&((1<<c.p)-1))+(par<<c.p);r=y&((1<<c.lo)-1)
        else:idx=(norm>>c.lo)-(1<<c.p);r=norm&((1<<c.lo)-1)
        a,b,g=table[idx].T;l,k=words(b,g,r,c)
        # Independent row-by-row model of the native full-tail subtractors.
        initial=(a&mask)+(1<<m)
        low=initial.copy();mod=(1<<(m+1))-1
        sq=curvature_word(r,c)
        def apply_rows(acc,src,ctl,n,drop,inv=False):
            for j in (range(n-1,-1,-1) if inv else range(n)):
                first=max(0,drop-j);offset=j+first-drop
                term=((src>>first)*((ctl>>j)&1))<<offset
                acc=(acc+term if inv else acc-term)&mod
            return acc
        wb,wg=screen['coefficient_widths'][1:]
        low=apply_rows(low,b,r,c.lo,c.dl)
        low=apply_rows(low,sq,g,wg,c.dq)
        if np.any(low!=initial-l-k):raise AssertionError('Direct accumulator row mismatch')
        undo=apply_rows(low,sq,g,wg,c.dq,True)
        undo=apply_rows(undo,b,r,c.lo,c.dl,True)
        if np.any(undo!=initial):raise AssertionError('Inverse accumulator row mismatch')
        high=(a>>m)-1+(low>>m)
        if np.any(low<0) or np.any(low>=(1<<(m+1))):raise AssertionError('Low accumulator overflow')
        word=(high<<m)|(low&mask)
        if np.any(word!=a-l-k) or np.any(word<0) or np.any(word>=(1<<wa)):
            raise AssertionError('Concatenation mismatch')
        pad=max(pad,int((word<<s).max()).bit_length()-wa)
        # Integer inequality equivalent to the relative phase tolerance.
        # Python arbitrary precision prevents overflow and eliminates floating ambiguity.
        for xx,ww in zip(x.tolist(),(word<<s).tolist()):
            exact=xx*ww*ww
            exact_bad+=not (lower<=exact<=upper)
        phase=np.ldexp(word.astype(float),s.astype(np.int32)-10-c.q)
        ref=1/np.sqrt(x.astype(float));e=np.abs(phase-ref)/(ref*TOL)
        bad+=int(np.count_nonzero(e>1));checked+=len(x)
        if float(e.max())>peak:peak=float(e.max());worst_x=int(x[np.argmax(e)])
    wb,wg=screen['coefficient_widths'][1:]
    base=26+int(c.relative)
    # Excludes temporary space inside native arithmetic / lookup primitives.
    live_peak=max(base+m+1+wb,base+m+1+wg+c.sqwidth,base+wa+1+pad)
    return dict(passes=bad==0 and exact_bad==0,legal_inputs_checked=checked,failures=bad,
        exact_integer_inequality_failures=exact_bad,full_domain_forward_inverse_row_test='PASS',max_error_ratio=peak,
        worst_x=worst_x,low_payload_bits=m,low_physical_bits=m+1,high_bits=wa-m,
        max_combined_correction=max_corr,phase_word_bits=wa,safe_pad=pad,
        combined_phase_bits=wa+pad,explicit_fine_rotation_calls=max(0,min(wa+pad,c.q+7)),staged_live_data_peak=live_peak,
        fused_gamma_retained_live_data_peak=max(base+m+1+wb,base+m+1+wg+c.sqwidth+(wa-m),base+wa+1+pad+wg))


def common_native_build(c,*,retain_gamma=False,fused=False,rom_mode='qrom'):
    """Experimental single phase-tap builder; requires native verification.

    Load only the low intercept before arithmetic. Delay the high intercept
    until the correction is assembled. Subtract rows into the FULL remaining
    low target, since arbitrary initial values can propagate borrows beyond
    the row-local slices that are safe for a zero-starting product.
    """
    import kickmix as km
    from .benchmark1_binary_block_normalizer import normalize_binary_block,denormalize_binary_block
    from .benchmark1_first_row_specialization import square_first_row
    from .benchmark1_zero_residual_pad import phase_with_pad
    from .benchmark1_pruned_anf_rom import binary_pruned_rom
    from .hybrid_kickmix import resource_counts
    cert=common_certificate(c)
    if not cert['passes']:raise ValueError(str(cert))
    table,screen=fit(c);wa,wb,wg=screen['coefficient_widths'];m=cert['low_payload_bits']
    a,bb,gg=table.T
    lo_vals=list(map(int,(a&((1<<m)-1))+(1<<m)))
    hi_vals=list(map(int,(a>>m)-1));bvals=list(map(int,bb));gvals=list(map(int,gg))
    if not c.relative:
        lo_vals,hi_vals,bvals,gvals=([0]*(1<<c.p)+v for v in (lo_vals,hi_vals,bvals,gvals))
    b=km.CircuitBuilder();x=b.create_quantum_register(22,name='x');flags,s=normalize_binary_block(b,x)
    if c.relative:
        par_reg=b.alloc_qubits(1);b.reset(par_reg);par=par_reg[0];b.cx(x[21],par)
        b.x(par);b.left_rotate(x,1,control=par);b.x(par)
        addr=km.array(list(x[c.lo:21])+[par])
    else:addr=x[c.lo:]
    r=x[:c.lo]
    def load(values,n):
        out=b.alloc_qubits(n)
        if rom_mode=='qrom':b.init_lookup(table=values,address=addr,target=out)
        elif rom_mode=='anf':binary_pruned_rom(b,addr,out,values)
        else:raise ValueError('Unknown ROM mode')
        return out
    def erase(word,values):b.del_lookup(table=values,address=addr,target=word);b.free(word)
    if fused:
        joint=[a|(v<<(m+1)) for a,v in zip(lo_vals,bvals)]
        initial=load(joint,m+1+wb);low=initial[:m+1];first_beta=initial[m+1:]
    else:low=load(lo_vals,m+1);first_beta=None
    def apply_rows(a,z,drop,inverse=False):
        rows=range(len(z)-1,-1,-1) if inverse else range(len(z))
        for j in rows:
            start=max(0,drop-j)
            if start>=len(a):continue
            off=j+start-drop
            if off>=len(low):raise RuntimeError('Nonzero row outside certified accumulator')
            src=a[start:];tgt=low[off:]
            if len(src)>len(tgt):raise RuntimeError('Row exceeds certified accumulator')
            if inverse:b.iadd(src,target=tgt,control=z[j])
            else:b.isub(src,target=tgt,control=z[j])
    def linear(inverse=False,beta=None):
        if beta is None:beta=load(bvals,wb)
        apply_rows(beta,r,c.dl,inverse);erase(beta,bvals)
    hi=r[c.lo-c.h:];fold=hi[:-1];sgn=hi[-1]
    def toggle_fold():
        b.x(sgn)
        for q in fold:b.cx(sgn,q)
        b.x(sgn)
    top=(1<<(c.h-1))-1;constant=(int(cut_product(top,top,c.sd))+1)%(1<<c.sqwidth)
    def quadratic(inverse=False,gamma=None):
        own=gamma is None
        if own:gamma=load(gvals,wg)
        toggle_fold();sq=b.alloc_qubits(c.sqwidth);b.reset(sq)
        square_first_row(b,fold,sq,c.sd);b.x(sq)
        if constant:b.iadd(constant,target=sq)
        apply_rows(sq,gamma,c.dq,inverse)
        if constant:b.isub(constant,target=sq)
        b.x(sq);square_first_row(b,fold,sq,c.sd,True);b.free(sq);toggle_fold()
        if own:erase(gamma,gvals)
    linear(beta=first_beta)
    if fused:
        # Three forward ROM decodes instead of six: low A+B, high A+C, B.
        joined=[a|(g<<(wa-m)) for a,g in zip(hi_vals,gvals)]
        second=load(joined,wa-m+wg);high=second[:wa-m];gamma=second[wa-m:]
        quadratic(gamma=gamma)
    else:
        gamma=load(gvals,wg) if retain_gamma else None
        quadratic(gamma=gamma)
        high=load(hi_vals,wa-m)
    b.iadd(1,target=high,control=low[-1])
    phase_word=km.array(list(low[:-1])+list(high))
    phase_with_pad(b,phase_word,s,c.q,+1,cert['safe_pad'])
    b.isub(1,target=high,control=low[-1]);erase(high,hi_vals)
    quadratic(True,gamma=gamma)
    if retain_gamma or fused:erase(gamma,gvals)
    linear(True);erase(low,lo_vals)
    if c.relative:
        b.x(par);b.right_rotate(x,1,control=par);b.x(par);b.cx(x[21],par);b.free(par)
    denormalize_binary_block(b,x,flags,s)
    circuit=b.finish_circuit();return circuit,resource_counts(circuit)


# Candidate families are deliberately explicit and reproducible.
CANDIDATES=(
    Config(True,7,10,8,2,2,9,6,1,False),
    Config(True,7,10,8,2,2,9,6,1,True),
    Config(True,7,10,7,2,3,9,7,2,True),
    Config(True,7,9,5,2,3,9,7,2,True),
    Config(True,7,10,8,2,4,9,5,2,True),
    Config(False,7,10,8,2,2,8,6,1,True),
    Config(False,7,10,8,2,3,8,5,2,True),
    Config(False,8,7,4,2,2,7,3,1,True),
    Config(True,8,7,4,2,2,8,3,1,True),
    Config(True,8,8,6,2,3,8,3,2,True),
    Config(True,6,12,8,1,2,10,9,1,True),
    Config(True,7,9,5,4,5,10,8,1,True,28),
    Config(True,7,10,8,5,6,9,6,1,True,29),
    Config(True,7,9,5,5,6,9,7,1,True,29),
    Config(True,6,13,9,4,5,11,12,1,True,29),
    Config(True,6,13,9,5,6,10,11,1,True,30),
)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=Path('relative_folded_report.json'))
    p.add_argument('--native',action='store_true');p.add_argument('--candidate',type=int)
    p.add_argument('--common',action='store_true',help='Build common-lattice candidate instead of separate phase taps')
    p.add_argument('--retain-gamma',action='store_true')
    p.add_argument('--fused',action='store_true',help='Fuse low A+B and high A+C ROM loads for common accumulator')
    p.add_argument('--schedule',choices=['joint','staged'],default='staged')
    p.add_argument('--rom',choices=['qrom','anf'],default='qrom')
    p.add_argument('--row',choices=['controlled','and_row'],default='controlled')
    p.add_argument('--kmb',type=Path,default=Path('relative_folded.kmb'))
    p.add_argument('--sample',type=int,default=256)
    args=p.parse_args();exhaustive_small_tests()
    results=[];selected=range(len(CANDIDATES)) if args.candidate is None else [args.candidate]
    for i in selected:
        c=CANDIDATES[i];cert=legal_certificate(c);record=dict(id=i,config=asdict(c),math=cert,structural=proxy(c,cert))
        if c.hump and c.lo-c.bz-c.dl==0 and c.frac-c.cz-c.dq==0 and cert['passes']:
            record['common_accumulator']=common_certificate(c)
        if args.native and cert['passes']:
            if args.common:circuit,stats=common_native_build(c,retain_gamma=args.retain_gamma,fused=args.fused,rom_mode=args.rom)
            else:circuit,stats=native_build(c,schedule=args.schedule,rom_mode=args.rom,row_mode=args.row)
            record['native']=stats
            if args.sample:
                from .hybrid_verify import verify_samples,boundary_inputs
                record['coherent_sample']=verify_samples(circuit,boundary_inputs(random_count=args.sample))
                if record['coherent_sample']['failures']:raise RuntimeError(str(record))
            args.kmb.parent.mkdir(parents=True,exist_ok=True);circuit.to_file(args.kmb,format='kmb')
            record['kmb']=str(args.kmb)
        results.append(record);print(json.dumps(record),flush=True)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps({'status':'MATHEMATICAL_SCREEN_NOT_NATIVE_SCORE','small_integer_tests':'PASS','results':results},indent=2)+'\n')

if __name__=='__main__':main()

"""Native tests that force structured branches even when not the cheapest plan."""
import argparse
from pathlib import Path
import sys
import numpy as np
from src.benchmark3_rank_rom import deltas
from src.benchmark3_sparse_pairs import packed_rows,trie_plan,trie_cost
from src.benchmark3_shared_codebook import select_template,add_cost,compile_batch as shared_compile
from src.benchmark3_mixed_grid import compile_batch as mixed_compile

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--verifiers",type=Path,required=True)
    a=p.parse_args()
    sys.path.insert(0,str(a.verifiers))
    from dfthcsos.scoreinfra.circuits import recover_words_from_circuits
    rng=np.random.default_rng(17)
    A=332;n=(A-1).bit_length();offset=76;brot=6;j=2
    w=rng.integers(0,64,(64,7),dtype=np.int64)[(np.arange(A)-offset)%64].copy()
    w[:offset]=rng.integers(0,64,(offset,7),dtype=np.int64)
    w[offset+2,2]^=7
    cs=[];T=0
    for d in deltas(w,j):
        rows=packed_rows(d,brot)
        kept,proto,res=select_template(rows,n,offset,6,2,j*brot,"mode")
        t=trie_cost(proto)+trie_cost(res)+add_cost(n,offset)+add_cost(n,(-offset)%(1<<n))
        cs.append(shared_compile(d,brot,(t,"shared",kept,proto,res),offset))
        T+=t
    got,_,cost=recover_words_from_circuits(cs,num_vectors=A,num_angles=7,shots_per_address=64,seed=43)
    np.testing.assert_array_equal(got,w);assert cost==2*T
    print("Forced shared prototype + modular offset + residual native PASS")
    for low in (1,2,3):
        A=277;n=(A-1).bit_length();brot=5;j=1;K=1<<low
        w=rng.integers(0,1<<brot,(A,5),dtype=np.int64)
        cs=[];T=0
        for d in deltas(w,j):
            rows=packed_rows(d,brot)
            # Force SELECT-SWAP on the coarse and fine planes separately.
            plans=[]
            for pos in ((0,1),(2,3,4)):
                width=len(pos)
                comp=[sum(((v>>b)&1)<<k for k,b in enumerate(pos)) for v in rows]
                pack=[sum(v<<(width*k) for k,v in enumerate(comp[i:i+K])) for i in range(0,len(comp),K)]
                node=trie_plan(pack,n-low)
                t=2*trie_cost(node)+2*(K-1)*width
                plans.append((t,low,pos,node));T+=t
            cs.append(mixed_compile(d,brot,plans))
        got,_,cost=recover_words_from_circuits(cs,num_vectors=A,num_angles=5,shots_per_address=64,seed=44+low)
        np.testing.assert_array_equal(got,w);assert cost==2*T
        print(f"Forced split-plane SELECT-SWAP K={K} native PASS")
if __name__=="__main__":main()

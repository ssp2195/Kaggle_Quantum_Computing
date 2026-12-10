"""Original GF(4096) rank-45 multiplication experiment for DQI.

The official Google reference decoder is loaded from an external, pinned file.
Only its controlled multiply/XOR operation is replaced. This is an experiment,
not a verified full decoder or a 30x claim.
"""
from __future__ import annotations
import argparse
import importlib.util
from functools import lru_cache
from pathlib import Path

MOD = (1 << 12) | (1 << 6) | (1 << 4) | (1 << 1) | 1

def mul(a, b):
    v = 0
    while b:
        if b & 1:
            v ^= a
        b >>= 1
        a <<= 1
        if a & 4096:
            a ^= MOD
    return v

def power(a, n):
    r = 1
    while n:
        if n & 1:
            r = mul(r, a)
        a = mul(a, a)
        n >>= 1
    return r

def xor_sum(seq):
    r = 0
    for x in seq:
        r ^= x
    return r

def coordinates(basis):
    table = {0: 0}
    for i, b in enumerate(basis):
        table.update({k ^ b: v | (1 << i) for k, v in list(table.items())})
    if len(table) != 1 << len(basis):
        raise ValueError("dependent basis")
    return table

def interpolation(points, generator):
    # Four finite evaluations of a degree-four polynomial, plus its
    # leading coefficient at infinity. Evaluate interpolant at generator.
    weights = []
    for i, x in enumerate(points):
        w = 1
        for j, y in enumerate(points):
            if i != j:
                w = mul(w, mul(generator ^ y, power(x ^ y, 4094)))
        weights.append(w)
    infinity = power(generator, 4) ^ xor_sum(
        mul(w, power(x, 4)) for w, x in zip(weights, points))
    return weights + [infinity]

@lru_cache(None)
def rank_terms():
    # GF(4) < GF(16) < GF(4096), with degrees 2, 2, 3.
    g = next(a for a in range(2, 4096)
             if all(power(a, 4095 // p) != 1 for p in (3, 5, 7, 13)))
    u, v = power(g, 1365), power(g, 273)
    small_basis = [1, u]
    middle_basis = [1, u, v, mul(u, v)]
    big_basis = [mul(power(g, j), x) for j in range(3) for x in middle_basis]
    c4, c16, c12 = map(coordinates, (small_basis, middle_basis, big_basis))
    points = [0, 1, v, mul(v, v)]
    big_weights = interpolation(points, g)
    mid_weights = [1 ^ v, v, mul(v, v) ^ v]  # evaluations at 0, 1, infinity
    small_weights = [1 ^ u, u, mul(u, u) ^ u]

    def evaluate(a, outer, inner, leaf):
        c = c12[a]
        coeffs = [xor_sum(x for i, x in enumerate(middle_basis)
                          if c & (1 << (4*j+i))) for j in range(3)]
        z = (coeffs[2] if outer == 4 else xor_sum(
             mul(a, power(points[outer], j)) for j, a in enumerate(coeffs)))
        d = c16[z]
        lo = xor_sum(x for i, x in enumerate(small_basis) if d & (1 << i))
        hi = xor_sum(x for i, x in enumerate(small_basis) if d & (1 << (i+2)))
        t = c4[(lo, lo ^ hi, hi)[inner]]
        return (t & 1, (t & 1) ^ (t >> 1), t >> 1)[leaf]

    terms = []
    for i in range(5):
        for j in range(3):
            for k in range(3):
                mask = sum(evaluate(1 << b, i, j, k) << b for b in range(12))
                word = mul(big_weights[i], mul(mid_weights[j], small_weights[k]))
                if mask and word:
                    terms.append((mask, word))
    assert len(terms) == 45
    # Basis-pair identities certify every pair of field elements by bilinearity.
    for i in range(12):
        for j in range(12):
            assert xor_sum(w for m, w in terms if m & (1 << i) and m & (1 << j)) == mul(1 << i, 1 << j)
    return tuple(terms)

def parity(builder, word, mask, scratch):
    for i in range(12):
        if mask & (1 << i):
            builder.cx(word[i], scratch)

class Rank45Builder:
    """Delegate all operations except controlled GF(4096) multiply-XOR."""
    def __init__(self, builder):
        self.builder = builder

    def __getattr__(self, name):
        return getattr(self.builder, name)

    def ixor_gf2_mul(self, a, b, *, target, field, control=True):
        km = __import__("kickmix")
        if field.degree != 12:
            return self.builder.ixor_gf2_mul(a, b, target=target, field=field, control=control)
        if control is False:
            return
        p = self.builder
        # Control the entire operand once instead of every rank-one product.
        masked = None
        if control is not True and control is not None:
            masked = p.alloc_qubits(12)
            p.init_and(control, a, masked)
        left = a if masked is None else masked
        temp = p.alloc_qubits(3)
        x, y, z = temp
        for mask, word in rank_terms():
            parity(p, left, mask, x)
            parity(p, b, mask, y)
            p.init_and(x, y, z)
            p.cx(z, km.array([target[i] for i in range(12) if word & (1 << i)]))
            p.del_and(x, y, z)
            parity(p, b, mask, y)
            parity(p, left, mask, x)
        p.free(temp)
        if masked is not None:
            p.del_and(control, a, masked)
            p.free(masked)

def build(reference, m, n, *, baseline=False):
    import kickmix as km
    spec = importlib.util.spec_from_file_location("google_dqi_reference", reference)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if baseline:
        return mod.build_reference_circuit(m, n, 12)
    rank_terms()
    builder = km.CircuitBuilder()
    syndromes = [builder.create_quantum_register(12, name=f"S{i}") for i in range(n)]
    records = [builder.create_classical_register(12, name=f"E{i}") for i in range(m)]
    mod.ProosAndZalkaDecoder(n, km.GF2Field(12)).build_syndrome_decoding_mbuc(
        Rank45Builder(builder), syndromes=syndromes, error_mbuc=records,
        n_iters=mod.default_n_iters(n))
    return builder.finish_circuit()

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--reference", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--m", type=int, default=4095)
    p.add_argument("--n", type=int, default=70)
    p.add_argument("--baseline", action="store_true")
    p.add_argument("--algebra-only", action="store_true")
    a = p.parse_args()
    print("Certified bilinear rank:", len(rank_terms()), flush=True)
    if a.algebra_only:
        return
    if a.reference is None or a.output is None:
        p.error("--reference and --output required")
    c = build(a.reference, a.m, a.n, baseline=a.baseline)
    print("Native qubits:", c.num_qubits, "operations:", len(c),
          "static Toffoli-like:", c.operation_statistics().num_toffoli_like, flush=True)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    c.to_file(a.output, format="kmb")

if __name__ == "__main__":
    main()

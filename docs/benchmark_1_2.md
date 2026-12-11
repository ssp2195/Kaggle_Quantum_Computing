# Current verified incumbent: direct tensor paired short reciprocal

Full native PASS (102400 shots): **10.468399614796487x**, score 2334594062413.24, 1370 qubits, 1039378 Toffolis, zero value errors, one phase error. Target 15x remains unmet.

```sh
python -m src.benchmark2_direct_tensor --block 3 --slots 23 --output out/dqi.kmb
python -m src.score_benchmark_1_2 --b2-binary out/dqi.kmb
```
SHA-256: `50df26820f84b87883788eb8460f87986d22108df26c493972a2567b72ee6119`.

[Receipt](../results/benchmark2_verified_direct_tensor_paired_short.json) · [Native run](https://github.com/ssp2195/Kaggle_Quantum_Computing/actions/runs/48768908727).

---

# Historical verified incumbent: compact transcript with blockwise reciprocal

Full pinned native verification (102400 shots): **10.014023912343838x**, score 2440523789198.0166, 1518 qubits, 884999 mean Toffolis, zero value errors and 1 phase error, repetition factor 1.1967314991687559. The 10x milestone is met; new target is 15x (score <= 1629297572244.862).

Rebuild with pinned Kickmix:
```sh
python -m src.benchmark2_compact_transcript --block 1 --slots 2 --output out/dqi.kmb
python -m src.score_benchmark_1_2 --b2-binary out/dqi.kmb
```
Expected SHA-256: `315cb8698c98d36fa6ab6abe3cc41773356db26e8ca6196186b614ced96f710b`.

[Receipt](../results/benchmark2_verified_compact_transcript_blocks.json) · [Native verification](https://github.com/ssp2195/Kaggle_Quantum_Computing/actions/runs/48757696942).

Benchmark I v11 and Benchmark III remain unchanged. No Kaggle submission.

---

# Historical verified incumbent: CRT phase, repaired continued fractions

Full pinned native verification (102400 shots): **8.172736063585882x**, score 2990364963890.665, 1419 qubits, 1240974 mean Toffolis, 0 value errors, 1 phase error, repetition factor 1.1967314991687559. Estimated combined score 4.218696122698757.

Rebuild:
```sh
python -m src.benchmark2_crt_phase --block 1 --output out/dqi.kmb
python -m src.score_benchmark_1_2 --b2-binary out/dqi.kmb
```
Expected SHA-256: `510421b378e5407515aeec4dc829733e195d92e7fa83a8cc041beab0fbe64314`.

[Receipt](../results/benchmark2_verified_crt_phase_repaired.json) · [Native verification](https://github.com/ssp2195/Kaggle_Quantum_Computing/actions/runs/48757522874).

10x remains unmet; prior results are historical. Benchmark I v11 and Benchmark III remain unchanged.

---

# Historical verified incumbent: repaired-rotation unified continued fractions

Full pinned native verification (102400 shots): **7.766683085889217x**, score 3146705397066.53, 1574 qubits, 1066203 mean Toffolis, zero observed value and phase errors, repetition factor 1.1912604648115832. Estimated combined score 4.147638979978044.

Rebuild:
```sh
python -m src.benchmark2_repaired_rotation --output out/dqi.kmb
python -m src.score_benchmark_1_2 --b2-binary out/dqi.kmb
```
Expected SHA-256: `3a91142fe0429512fc65fe3a39bda3e71c7a5c02ff52242d34129da6025c6267`.

[Receipt](../results/benchmark2_verified_repaired_rotation_unified.json) · [Native verification](https://github.com/ssp2195/Kaggle_Quantum_Computing/actions/runs/48754753992).

10x remains unmet. Prior results below are historical. Benchmark I v11 and Benchmark III remain unchanged.

---

# Historical verified incumbent: rank-42 compact dynamic MBUC

Full pinned native verification (102400 shots): **5.8208310401066425x** over DQI reference, score 4198621024262.745, 2148 qubits, 763891 mean Toffolis, zero observed value and phase errors, repetition factor 1.1912604648115832. Estimated combined score 3.7674782201484955. The corresponding regular variant is 5.694718183058773x. Both receipts are preserved.

Build the incumbent with pinned Kickmix:
```sh
python -m src.benchmark2_rank42_compact --block 3 --slots 2 --output out/dqi.kmb
python -m src.score_benchmark_1_2 --b2-binary out/dqi.kmb
```
Expected SHA-256: `0f8094bf890bc3511a5591b4b08982bca75dfcfc99093e28e6f727b428981d08`.

[Dynamic receipt](../results/benchmark2_verified_rank42_compact_dynamic_mbuc.json) · [Regular receipt](../results/benchmark2_verified_rank42_compact_regular_reversible.json) · [Native run](https://github.com/ssp2195/Kaggle_Quantum_Computing/actions/runs/48750382199).

10x milestone remains unmet; earlier results below are historical. Benchmark I v11 and Benchmark III reference remain unchanged.

---

# Historical verified incumbent: shared-inverse regular reversible

Full pinned native verification (102400 shots): **5.3498265658443085x** over the DQI reference, score 4568272126746.206, 2032 qubits, 654302 mean Toffolis, zero value errors, 374 phase errors, repetition factor 1.6909326556507296. Estimated combined score 3.6629893297027567. The dynamic MBUC variant has zero observed value/phase errors and 5.272765554809618x improvement. Both verified receipts are preserved.

Build the incumbent with pinned Kickmix:
```sh
python -m src.benchmark2_shared_inverse --block 0 --slots 2 --output out/dqi.kmb
python -m src.score_benchmark_1_2 --b2-binary out/dqi.kmb
```
Expected SHA-256: `6327cfd17228f245e59bbc1de93b5ce73b05c4501c6fd6c805c0dca13930e42b`.

[Regular receipt](../results/benchmark2_verified_shared_inverse_regular_reversible.json) · [Dynamic receipt](../results/benchmark2_verified_shared_inverse_dynamic_mbuc.json) · [Native run](https://github.com/ssp2195/Kaggle_Quantum_Computing/actions/runs/48749352362).

10x milestone remains unmet; the earlier results below are historical. Benchmark I v11 and Benchmark III reference remain unchanged.

---

# Combined Benchmark I and II: architecture optimization

The best completed full native run as of this update is **5.107163x** (regular repaired polynomial inverse, Karatsuba convolution). It has 2,032 qubits, 688,610 mean Toffolis, 366 phase failures and zero value failures over 102,400 shots. Its certified cost is 4,785,330,412,721.19; repetition factor 1.683027. The dynamic measurement variant is a zero-observed-error alternative at 5.056197x (2,204 qubits, 835,291 Toffolis). Neither the 10x milestone nor the 30x stretch target is met. Benchmark I v11 is unchanged. The combined estimated score is 3.606747; no official submission has been performed.

| Architecture | Improvement | Full native receipt |
|---|---:|---|
| Tower norm | 1.296x | [JSON](../results/benchmark2_verified_tower.json) |
| Fixed-pair BM | 2.477x | [JSON](../results/benchmark2_verified_fixed_pair_exact.json) |
| History-free BM | 3.681x | [JSON](../results/benchmark2_verified_history_free_exact.json) |
| Polynomial inverse, borrowed workspace | 4.860x | [JSON](../results/benchmark2_verified_polynomial_inverse_borrow.json) |
| Repaired polynomial inverse, regular reversible | 5.107x | [JSON](../results/benchmark2_verified_shifted_regular_reversible.json) |
| Repaired polynomial inverse, dynamic measurement | 5.056x | [JSON](../results/benchmark2_verified_shifted_dynamic_mbuc.json) |

The primary changes are normalized fixed-pair BM, algebraic recovery of odd discrepancies instead of a 420-qubit history, batched polynomial derivative inversion instead of 4,095 pointwise inversions, high-syndrome workspace recycling, truncated Karatsuba convolution, and a repaired pivot schedule. Regular profiles can fail on irregular inputs; the full verifier counts those failures and applies repetition overhead. Zero observed errors do not prove universal correctness.

The packed Euclidean redesign is an additional experiment, not a verified winner until its full receipt is available: [native run](https://github.com/ssp2195/Kaggle_Quantum_Computing/actions/runs/48621845791).

Rebuild the regular repaired candidate with pinned Kickmix:
```sh
python -m src.benchmark2_shifted_inverse --block 0 --slots 2 --output out/dqi.kmb
python -m src.score_benchmark_1_2 --b2-binary out/dqi.kmb
```

Expected SHA-256: `b8a3e499b157d5eab4ba7d60ceb740de6ff801a89ce5dc1fec61ef3a98d82ff4`. The scorer automatically selects the lowest eligible full native receipt unless an explicit receipt or matching binary is provided. It reports the 10x intermediate milestone and the 30x stretch target. Packaging still fails closed below 30x unless explicitly overridden.

---

# Historical arithmetic-only results

Both full-size DQI experiments passed the pinned native verifier on 102,400 shots, with zero value and phase failures. Historical best: tower-norm inversion.

| Candidate | Qubits | Mean Toffolis | Verified cost | Reference improvement | Estimated portfolio score |
|---|---:|---:|---:|---:|---:|
| Rank-45 | 1893 | 5141765.478984375 | 21949277077812.45 | 1.1134518689172546 | 2.170765456863353 |
| Tower-norm | 1908 | 4348589.666748047 | 18858706390141.582 | 1.295924708624166 | 2.2834018190155305 |

Receipts: [rank-45](../results/benchmark2_verified_rank45.json), [tower-norm](../results/benchmark2_verified_tower.json).
Native runs: [rank-45](https://github.com/ssp2195/Kaggle_Quantum_Computing/actions/runs/48604535161/job/149359655661), [tower](https://github.com/ssp2195/Kaggle_Quantum_Computing/actions/runs/48605148071/job/149361880447).

30x target remains unmet. Reference cost is 24439463583672.93 (same value used in the native experiments); Benchmark III is assumed unchanged at 1x. No official Kaggle submission has been performed.

Compute the scores from the committed receipts:
```sh
python -m src.score_benchmark_1_2 --output runs/combined-score.json
python -m unittest discover -s tests -p test_score_benchmark_1_2.py -v
```
Use --b2-receipt to select another full verification receipt; use --b1-binary and --b2-binary to check actual KMB hashes. Both native workflows now emit combined-score.json automatically. The separate score-regression workflow recomputes the reported numbers without simulating the circuits again.

Rebuild the historical tower-norm candidate using the pinned reference:
```sh
python -m src.benchmark2_tower_inverse --reference official/verifiers/dqi/dqi_reference_circuit.py --output out/dqi.kmb
python -m src.score_benchmark_1_2 --b2-binary out/dqi.kmb
```
The verified DQI SHA-256 is 0297d30bd3966e6b75941a2858ce402a75658505711c13eab367b0cc5979d2a2.
To package this verified intermediate candidate before the target is met, explicitly use --allow-below-target. The default packaging gate still requires 30x.

---

# Combined Benchmark I and II development

This branch starts from benchmark-1 v11. Its original source and verified
receipt remain unchanged. Benchmark II is experimental until the full
independent verifier reports a score at most 814648786122.431.

## Native validation

The workflow [benchmark2-native](../.github/workflows/benchmark2-native.yml)
uses the same pinned Qualtran/Kickmix revision, pinned independent verifier
mirror, hash-derived sampling, and local salt as the Benchmark I work. DQI
has its own verification contract: 102400 shots, 256-shot batches, GF(4096),
70 syndrome words and 4095 classical measurement words. A PASS can have
nonzero errors; the certified repetition overhead is included in its cost.

First experimental candidate: src/benchmark2_rank45.py. It independently
constructs a symmetric rank-45 bilinear multiplication tensor by nested
GF(4), GF(16), GF(4096) evaluation and interpolation. All 144 binary-basis
products are checked algebraically. The existing Google reference EEA
architecture is retained, but controlled multiplication uses one masked
operand and measurement-cleaned rank-one products. The native full result
is not implied by the algebra certificate. The reference circuit source
is loaded externally, not copied from another competitor's solution.

The current approach targets arithmetic cost rather than claiming a
30x architectural improvement. Further work must lower the workspace of
the key-equation solver and avoid per-position field inversion.

## Submission

The competition requires all three benchmarks in one ZIP. Keep the
original Benchmark III reference files, replace only invsqrt.kmb and
dqi.kmb. Download official competition files yourself after accepting
the rules. Keep them outside git.

With the pinned native Kickmix installed, build Benchmark I:
```sh
python -m src.benchmark1_best_verified_v11 --output out/invsqrt.kmb
```

Build the experimental Benchmark II candidate and run the original
competition verifier (paths below are illustrative for the extracted
Kaggle download):
```sh
python -m src.benchmark2_rank45 --reference official/verifiers/dqi/dqi_reference_circuit.py --output out/dqi.kmb
mkdir -p runs
python -I official/verifiers/dqi/verify_submission_dqi.py out/dqi.kmb --m 4095 --n 70 --degree 12 --r 2016 --num-shots 102400 --batch-size 256 --max-workers 2 --log2-delta -128 --salt quantum-circuit-local-v1 > runs/dqi.json
python -m src.package_benchmark_1_2 --baseline official/sample_submission --b1 out/invsqrt.kmb --b2 out/dqi.kmb --receipt runs/dqi.json --output out/submission.zip
```

The packaging command fails closed unless Benchmark I matches its verified
SHA-256 and the Benchmark II receipt matches the exact binary and full
problem parameters, with a >=30x improvement. An explicit
--allow-below-target option permits a verified intermediate submission,
but is not the default. No Kaggle submission is made by the workflow.

After verification and packaging, the user can submit:
```sh
kaggle competitions submit -c google-verifiable-quantum-circuit-compilation -f out/submission.zip -m "Benchmark I v11 and Benchmark II verified candidate"
```

The leaderboard is the final authority; the local mirror score is not
an official submission result.

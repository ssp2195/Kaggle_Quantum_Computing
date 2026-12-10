# Combined Benchmark I and II: verified results

Both full-size DQI experiments passed the pinned native verifier on 102,400 shots, with zero value and phase failures. Current best: tower-norm inversion.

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

Rebuild the best DQI candidate using the pinned reference:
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

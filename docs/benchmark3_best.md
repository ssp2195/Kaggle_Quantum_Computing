# Current verified B3 incumbent

Full native PASS: **1.13819270674744x**, score 2948182296.7436476, shape (65,60,32), 11-bit angles, J=9, 80937 Toffolis, 733 qubits, 254464 trajectories. Source: dictionary profile joint11shift. Receipt: results/benchmark3_verified_joint11shift.json. Reproduce the original profile with pinned compiler and verifier:
```sh
python -m src.benchmark3_dictionary --verifiers official/verifiers --input official/sample_submission/dfthcsos/submission.npz --output runs/joint11shift --profile joint11shift
```
The original verified submission SHA-256 is 46132ed2e19ffe1554bce5dd811c8232f520bb3e7bc5575b25a09bcb68f52db3. Floating-point refits may differ at the byte level across runners. Independently verify any regenerated candidate; do not reuse the old hash/receipt for a changed binary. The new reproduction workflow uploads its freshly verified output and receipt. The 20x target remains unmet.

Historical shift40's independent rebuild failed its hash check; no byte-identical reproduction claimed.

---

# Historical B3 incumbent v2

Full native PASS: **1.0455189708611061x**, score **3209506170.4636607**, 90363 Toffolis, 730 qubits, 254464 trajectories. R,B,C=65,60,40, brot=12, J=8, effective normalization 48.65469047238028. Source shift40; verified run 49112708113 job 151075937009. The 32-column variant also passed (1.0389295093540714x) but is worse overall.

Rebuild using original official sample and pinned CI:
```sh
python -m src.benchmark3_best_verified_v2 --verifiers official/verifiers --input official/sample_submission/dfthcsos/submission.npz --output out/dfthcsos
python official/verifiers/dfthcsos/verify.py out/dfthcsos --salt quantum-circuit-local-v1
```
Expected SHA-256: ba9180c1744b1a4bc584b0b4915ac70a80dd4cf7310088ec3bdc1e8d632cee4d. The dedicated v2 wrapper is new; the identical underlying shift40 configuration passed full native verification. See results/benchmark3_verified_shift40.json. No official Kaggle submission. Target 20x remains unmet. B1/B2 source and original frozen receipts unchanged. Other ongoing workflows are experiments, not promoted incumbents.

---

# Historical verified Benchmark III incumbent v1

Full native PASS: 1.0373403452021068x, score 3234810642.2697353, 90363 total Toffolis, 730 total qubits, 254464 trajectories. Original reference score 3355599588.3155365. Shape 65,60,40, brot 12, J 8. SVD compression and exact orthogonal ensemble L1 rotation. The initial rank ROM did not improve the reference. The target 20x remains unmet.

Rebuild using the original competition sample and pinned CI environment:
```sh
python -m src.benchmark3_best_verified --verifiers official/verifiers --input official/sample_submission/dfthcsos/submission.npz --output out/dfthcsos
python official/verifiers/dfthcsos/verify.py out/dfthcsos --salt quantum-circuit-local-v1
```
Expected submission SHA-256: 62e93f1c2227908c4e4e5c9749a820cc9a53252735dcaa8283c216725a06a76d. This dedicated wrapper has not yet been rerun; the identical underlying rotate profile passed full native verification. The receipt is in results/benchmark3_verified_ensemble_svd40.json.

Further experiments: refit12 recovered C=32 reconstruction accuracy but substantially worsened E_gap. The new shift optimizer directly minimizes the convex physical SOS gap objective and optionally a convex LCU penalty over the physical W offsets, preserving fixed S and beta. It recomputes one-body eigenvectors and verifies the actual angles. The baseline gap is used as an attainable physical reference, not a numerical cancellation trick. This experiment is not a verified winner until the unchanged verifier passes.

B1/B2 files are kept at frozen parent 8934ddbce8dcf14e7d6891d6f52f7636ea21a55d. No Kaggle submission has been made.

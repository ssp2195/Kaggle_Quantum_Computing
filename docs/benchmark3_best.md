# Current verified Benchmark III incumbent

Full native PASS: 1.0373403452021068x, score 3234810642.2697353, 90363 total Toffolis, 730 total qubits, 254464 trajectories. Original reference score 3355599588.3155365. Shape 65,60,40, brot 12, J 8. SVD compression and exact orthogonal ensemble L1 rotation. The initial rank ROM did not improve the reference. The target 20x remains unmet.

Rebuild using the original competition sample and pinned CI environment:
```sh
python -m src.benchmark3_best_verified --verifiers official/verifiers --input official/sample_submission/dfthcsos/submission.npz --output out/dfthcsos
python official/verifiers/dfthcsos/verify.py out/dfthcsos --salt quantum-circuit-local-v1
```
Expected submission SHA-256: 62e93f1c2227908c4e4e5c9749a820cc9a53252735dcaa8283c216725a06a76d. This dedicated wrapper has not yet been rerun; the identical underlying rotate profile passed full native verification. The receipt is in results/benchmark3_verified_ensemble_svd40.json.

Further experiments: refit12 recovered C=32 reconstruction accuracy but substantially worsened E_gap. The new shift optimizer directly minimizes the convex physical SOS gap objective and optionally a convex LCU penalty over the physical W offsets, preserving fixed S and beta. It recomputes one-body eigenvectors and verifies the actual angles. The baseline gap is used as an attainable physical reference, not a numerical cancellation trick. This experiment is not a verified winner until the unchanged verifier passes.

B1/B2 files are kept at frozen parent 8934ddbce8dcf14e7d6891d6f52f7636ea21a55d. No Kaggle submission has been made.

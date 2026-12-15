# Current verified B3 incumbent: wide52 p12

Native PASS 2.1742556014394876x, score 1543332617.4226842; (8,143,52), 12-bit, 31490 Toffolis, 787 qubits. Receipt: results/benchmark3_verified_wide52_p12.json. [Source workflow](https://github.com/ssp2195/Kaggle_Quantum_Computing/actions/runs/49422515257), [artifact](https://github.com/ssp2195/Kaggle_Quantum_Computing/actions/runs/49422515257/artifacts/16830818231), source commit 434ad3f2976909f1deaf8973a1fb046a90293976. Archive SHA256 53d80e0b3d077c47eb93a3f07b8e74c3b2a7a455e9d1cb29171ca3b716b11807. Reproduce using source commit workflow and its own checkpoint input; byte-identical regeneration not established. Target 10x unmet.

---

# Historical verified B3 incumbent: exact10-rotate5

Native PASS: **1.2788626458896044x**, score 2623893659.808407, shape (65,60,32), 10-bit angles, J=10, 72689 Toffolis, 734 qubits, lambda_eff 49.17920183884453, 254464 trajectories. Receipt: results/benchmark3_verified_exact10_rotate5.json. Only the joint W/H2_I orthogonal ensemble rotation changed; the reference loader remains best. Cross-block quotient was tested but not selected.

Source [run 49334679694](https://github.com/ssp2195/Kaggle_Quantum_Computing/actions/runs/49334679694), job 151813084554, source commit a96d404d54692e7b95ff6e8b3f2c95cddc6a06e1. [Native artifact](https://github.com/ssp2195/Kaggle_Quantum_Computing/actions/runs/49334679694/artifacts/16779872815), archive SHA-256 0232df49c5e72aaaa0bf9dbea95fec0943d2d7ad94d73d63b65666e10db46849, expires 2027-03-14. Submission SHA-256 bc6e7a1256da69bcc1c5149436bd525f6d1b654967654b3aaf5abe93a732669a.

Reproduce with the source commit's .github/workflows/benchmark3-exact-quotient.yml and original exact10 artifact 16686796919 (hash verified by the generator):
```sh
python -m src.benchmark3_exact_quotient --verifiers official/verifiers --incumbent /path/to/original/exact10/candidate --output runs/exact-quotient
```
Verify regenerated binaries independently. Byte-identical independent reproduction is not established. Immediate target 10x, not yet met. No B1/B2, official verifier, data or shifts modified.

---

# Historical verified B3 incumbent: exact10

Native PASS: **1.2647323697716424x**, score 2653209223.166651, shape (65,60,32), 10-bit angles, J=10, 72689 Toffolis, 734 qubits, 254464 trajectories. Receipt: results/benchmark3_verified_exact10.json.

Source run [49135439052](https://github.com/ssp2195/Kaggle_Quantum_Computing/actions/runs/49135439052), job 151148009288, source commit 4ab3f96c4292f019f2cec8c147854458314b8cf6. [Original candidate and receipt artifact](https://github.com/ssp2195/Kaggle_Quantum_Computing/actions/runs/49135439052/artifacts/16686796919), archive SHA-256 d9a447188e3b5e91ede27a93b9bf20ab20ad1b2f021f6f844225d47f0afa5a04, expires 2027-03-13. Submission SHA-256 6c1d03a197e717c81752104b0c69c10d2073028b9a94e4214559a71f9414604b.

Reproduce at the source commit with the pinned dependencies in .github/workflows/benchmark3-homotopy.yml:
```sh
python -m src.benchmark3_homotopy --verifiers official/verifiers --input official/sample_submission/dfthcsos/submission.npz --output runs/homotopy --profile exact10
```
Independently verify regenerated binaries; byte-identical reproduction is not established. The 20x target remains unmet. No changes to B1/B2 or official verifier.

---

# Historical verified B3 incumbent: joint11shift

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

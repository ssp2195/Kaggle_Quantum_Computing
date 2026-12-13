# Benchmark III initial investigation

Parent SHA: 8934ddbce8dcf14e7d6891d6f52f7636ea21a55d. The source, tests, receipts and packaging of B1/B2 are unchanged.
The competition reference B3 score is 3355599588.3155365, so 20x requires <=167779979.41577682.
Baseline: R=65 B=C=60, 3976 rows, 75 angles, brot=12 J=8, lambda_eff=49.30136925057438,
T=93237 Q=730, of which 79480 ANGLES Toffolis and 13757 heuristic Toffolis.
Even free ANGLES, at fixed factorization, precision and lambda_eff, has a floor
49.30136925057438 * 13757 * (186+544+12) only if the baseline's reported 186 persistent
includes no word registers; the correct minimum uses 90 heuristic persistent + 544 temp + 12 word,
giving about 438 million (7.8x upper bound, not a global bound).
The 186 figure in the worked baseline includes the 96 word registers.
Hence 20x requires significant classical factorization or precision/normalization improvement as well.

Experiments: exact GF(2) rank factorization of low-address ANF blocks; native MBUC;
per-batch-size static resource sweep; exact global row sign gauge; precision rounding;
joint SVD compression of W and H2_I over ensemble dimension C.
The latter preserves the joint Gram at full rank but truncation and L1 normalization changes
must be evaluated by the pinned chemistry verifier. No score is claimed before full PASS.
Future high-impact routes: refit quantized vectors and weights jointly, lower R/B/C by constrained
training, optimize orbital tree and exact gauge, and investigate QROM select-swap tradeoffs.
The first CI tries official per-file Kaggle downloads, checks fixed-shift and FCIDUMP hashes,
and does not commit any competition data or other participants' circuits.
The pinned verifier mirror lacks the data files, so if downloads are rejected, supply official
files in an authorized execution environment. No official submission is made.

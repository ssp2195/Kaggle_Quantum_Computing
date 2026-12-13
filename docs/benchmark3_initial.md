# Benchmark III initial investigation

Parent SHA: 8934ddbce8dcf14e7d6891d6f52f7636ea21a55d. The source, tests, receipts and packaging of B1/B2 are unchanged.
The competition reference B3 score is 3355599588.3155365, so 20x requires <=167779979.41577682.
Baseline: R=65 B=C=60, 3976 rows, 75 angles, brot=12 J=8, lambda_eff=49.30136925057438,
T=93237 Q=730, of which 79480 ANGLES Toffolis and 13757 heuristic Toffolis.
Even free ANGLES, at fixed factorization, precision and lambda_eff, has a conditional floor of 49.30136925057438 * 13757 * (90+544+12) = 438142353.15997803 (maximum 7.658697x improvement). The 186 persistent qubits in the worked baseline include 96 angle-word qubits; choosing J=1 gives the optimistic 646 total.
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

## Cost-screening examples (not accuracy-certified)
Holding lambda_eff at 49.301369, using the pinned heuristic model and J=8:

| R,B,C | brot | heuristic T | minimum Q | score with free ANGLES | ANGLES T budget at 20x |
|---|---:|---:|---:|---:|---:|
| 65,60,32 |12|9705|730|349282946|impossible|
| 65,60,16 |12|7203|727|258170613|impossible|
| 32,32,16 |10|5164|673|171340598|impossible|
| 24,24,16 |10|4529|413|92217077|3711|
| 16,24,16 |10|4201|411|85124286|4079|

These shapes are cost scenarios, not valid factorizations. A lower C alone is unlikely to suffice. First workflow 49101534782 hit HTTP 404 during anonymous download. The revised downloader tries the encoded official file endpoint and, if needed, an authorized Kaggle CLI download via repository secrets. No data or credentials are committed.

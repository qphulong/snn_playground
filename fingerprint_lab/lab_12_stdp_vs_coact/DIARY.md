# lab_12_stdp_vs_coact diary

## 2026-12-22 22:10 — opened (user: "open lab 12 ... take charge completely" overnight); plan written, phases A+B launched
Code copied from lab_11 @ bef1b1d. diag12 smoke: zero-lag matrices of the new pass equal the stored C0all exactly
(3 clips, max diff 0.0); top-80 rebuild error 1e-15.

## 2026-12-22 22:20 — centred STDP option added (idea "fairness", the local analogue of C2's centring)
`cen=1`: potentiation uses X_i - Xbar_i, depression Y_j - Ybar_j (running means, tau_bar 1 s, carried across passes).
test_cen_exact.py: cen=0 bit-identical to 2ec34ea on 2 clips; cen=1 runs, hidden 20 Hz, same weight mean (column cap),
smaller weight spread (sd 0.030 vs 0.035). Installed while phase B runs (later arms import it; default path identical).

## 2026-12-22 22:28 — phase A done (diag12.py, 27 min, exit 0)
Zero-lag check of the new pass vs stored C0all: max diff 0.0. EER lda / mlp (3 seeds):

| set | dims | lda | mlp |
|---|---|---|---|
| c0all (C2, reference) | 3240 | 0.1165 | 0.1223 |
| trio (S, reference) | 5760 | 0.1304 | 0.1332 |
| trio + input rates | 5840 | 0.1333 | 0.1301 |
| C2 top-1 | 3240 | 0.2173 | 0.2084 |
| C2 top-2 | 3240 | 0.1831 | 0.1799 |
| C2 top-4 | 3240 | 0.1535 | 0.1568 |
| C2 top-8 | 3240 | 0.1327 | 0.1378 |
| C2 top-16 | 3240 | 0.1204 | 0.1270 |
| C2 top-32 | 3240 | 0.1244 | 0.1312 |
| C2 + lag 10 ms | 9640 | 0.1115 | 0.1158 |
| C2 + lag 10 + 20 ms | 16040 | 0.1100 | 0.1168 |
| C2 + antisymmetric lag 10 ms | 6400 | 0.1187 | 0.1308 |
| rates + lag 10 ms only | 6480 | 0.1148 | 0.1215 |

Reading:
- A1 coverage: the trio sits where C2 cut to ~8 patterns sits (0.1327 / 0.1378 vs trio 0.1304 / 0.1332); 16 patterns get
  close to full C2. Consistent with "STDP keeps only the strong patterns" (descriptive, not proof). -> coverage arms
  (k 16, weaker inhibition, H 48, more routings) are the best bets.
- A2 input rates: no clear gain (mlp -0.003, lda +0.003). Not the gap.
- A3 timing: a 10 ms lag adds to C2 (0.1115 / 0.1158, better on both readers) -> the input does carry lag information,
  and lagged C2 is a STRONGER control than C2. The bar for STDP rises to ~0.112 if lagged C2 is the comparison.

## 2026-12-22 22:42 — R0 reproduces lab_11 M20_s0 exactly (Wraw identical, weights lda 0.1448 / mlp 0.1359)
Queue: phase B (12 more arms, ~14 min each, H48 / LR ~2x) -> B2 centred (run_lab12b.sh) -> C1 6 routings (run_lab12c.sh).

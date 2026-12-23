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

## 2026-12-23 01:27 — phase B done (12 single-seed arms, routing seed 0, all exit 0, hidden 20 Hz, no silent neurons)
Weights EER (lda / mlp), paired with R0 = 0.1448 / 0.1359. Rule: mlp better by >= 0.003, lda not worse by > 0.003.

| arm | change | lda | mlp | verdict |
|---|---|---|---|---|
| R0 | base | 0.1448 | 0.1359 | — |
| I05 | inh 0.5 | 0.1469 | 0.1430 | worse |
| I02 | inh 0.25 | 0.1500 | 0.1576 | worse |
| A05 | alpha 0.5 | 0.1502 | 0.1332 | mixed (lda worse) |
| A09 | alpha 0.9 | 0.1408 | 0.1377 | mixed (mlp worse) |
| T10 | STDP window 10 ms | 0.1450 | 0.1362 | tie |
| T40 | STDP window 40 ms | 0.1433 | 0.1379 | tie |
| K16 | 16 strong inputs | 0.1423 | 0.1420 | mlp worse |
| K4 | 4 strong inputs | 0.1435 | 0.1353 | tie |
| RA10 | depression ratio 1.0 | 0.1444 | 0.1369 | tie |
| RA14 | depression ratio 1.4 | 0.1450 | 0.1363 | tie |
| H48 | 48 hidden neurons | **0.1318** | **0.1275** | **PASS** (-0.013 / -0.008) |
| LR | lr 0.1, 4 passes | 0.1454 | 0.1365 | tie |

Reading: only capacity helps. Coverage through weaker competition HURTS (inhibition is doing useful work); window,
depression balance and step noise do nothing. Fits phase A (trio ~ C2 cut to 8 patterns): more neurons = more patterns.
Next (queued, run_lab12d.sh after B2 / C1): H48 trio + join, H96 trio + join. Caveat to report: H48 trio = 11,520
weights vs C2's 3,240 numbers (both read through 200 PCA dims per block).

## 2026-12-23 02:03 — phase B2 done: centred STDP NEGATIVE (all exit 0, hidden 20 Hz)
| arm | lda | mlp |
|---|---|---|
| R0 base | 0.1448 | 0.1359 |
| CEN (cen=1, tau_bar 1 s) | 0.1596 | 0.1544 |
| CEN3 (tau_bar 0.3 s) | 0.1633 | 0.1551 |
| CENA5 (cen=1, alpha 0.5) | 0.1621 | 0.1496 |
Subtracting each trace's running mean (the local analogue of C2's centring) costs ~0.015-0.02 on both readers.
The uncentred rule's rate-driven potentiation is useful here; centring is not the way to C2. Idea dropped.

## 2026-12-23 02:43 — phase C1 done: 6 routings (H24 x 6 = 144 neurons) MIXED
Single seeds X_s3/4/5: lda 0.1433 / 0.1419 / 0.1396, mlp 0.1410 / 0.1419 / 0.1362 (seed 0..2: 0.1448 / 0.1359 etc.).
join6 (11,520 dims, 200 PCA): lda 0.1263 / mlp 0.1383 ± 0.0021 vs trio 0.1304 / 0.1332 -> lda better, mlp worse.
More independent routings do not give what more neurons per network gives (H48 single seed 0.1318 / 0.1275).
Same neuron count as an H48 trio, so the H48 trio (queued) is the capacity-matched comparison.

## 2026-12-23 03:20 — H48 trio done
Single seeds H48_s0/1/2 lda 0.1318 / 0.1335 / 0.1329, mlp 0.1275 / 0.1312 / 0.1324 (H24: 0.1448/0.1359, lab_11 s1/s2).
joinH48 (11,520 dims): lda 0.1256 / mlp 0.1285 ± 0.0020 vs H24 trio 0.1304 / 0.1332 -> better on both by ~0.005.
Gap to C2 (0.1165 / 0.1223): 0.014 / 0.011 -> 0.009 / 0.006. Closer, NOT a match (rule: within 0.003).
Capacity-matched (144 neurons each): H48 trio beats the 6-routing join on mlp (0.1285 vs 0.1383), ties on lda.

## 2026-12-23 04:50 — H96 trio CONFOUNDED (rate), re-run queued; H192 stopped
H96_s0/1/2 calibration hit the top of the exc_scale search (64): hidden 16.8 / 16.9 / 16.7 Hz instead of 20.
Numbers kept for the record, not for the verdict: single seeds lda 0.1310 / 0.1315 / 0.1305, mlp 0.1274 / 0.1312 /
0.1301; joinH96 (23,040 dims) lda 0.1225 / mlp 0.1281 ± 0.0050.
Fix: `wta_screen.py cal_hi=` (upper end of the search; default 64 = unchanged). H192_s0 (same problem) stopped by me
after ~2 min (PIDs of my own run_lab12e/f + its workers). Phase G (run_lab12g.sh): H96r trio with cal_hi=512 + join,
compare12 for H96r / H48 / base, then H192_s0 with cal_hi=1024.

## 2026-12-23 06:20 — H96r trio (20 Hz) done: no gain over H48
Hidden 19.88 / 19.96 / 20.11 Hz (cal_hi=512). Single seeds lda 0.1335 / 0.1331 / 0.1335, mlp 0.1285 / 0.1305 / 0.1327
(H48: 0.1318 / 0.1335 / 0.1329, 0.1275 / 0.1312 / 0.1324) -> tie.
joinH96r (23,040 dims, 200 PCA per block): lda 0.1244 / mlp 0.1322 ± 0.0076 (seeds 0.1307 / 0.1254 / 0.1404) vs
joinH48 0.1256 / 0.1285 ± 0.0020 -> lda tie, mlp worse and noisy. Capacity gain stops at 48 neurons per network
(at this reader). The 16.8 Hz H96 (0.1225 / 0.1281) looked slightly better: a lower hidden rate may help at H96;
not tested, noted only.

## 2026-12-23 ~07:10 — compares done; run STOPPED by user; lab_12 screen verdict so far
compare12 (lda / mlp; mlp numbers for *_pca400 equal the PCA-200 ones, i.e. the MLP path ignores that PCA setting):
| set | M20 (H24) | H48 | H96r |
|---|---|---|---|
| STDP trio | 0.1304 / 0.1332 | 0.1256 / 0.1285 | 0.1244 / 0.1322 |
| STDP trio, PCA 400 (lda) | 0.1273 | 0.1200 | 0.1233 |
| C2 zero-lag | 0.1165 / 0.1223 | same | same |
| C2 zero-lag, PCA 400 (lda) | 0.1135 | same | same |
| C2 + 10 ms lag | 0.1115 / 0.1158 | same | same |
| C2 + 10 ms lag, PCA 400 (lda) | 0.1038 | same | same |
| trio + C2 | 0.1096 / 0.1195 | 0.1088 / 0.1217 | 0.1098 / 0.1260 |
Verdict against the PLAN rule: no MATCH (best STDP H48 trio is 0.009 / 0.006 behind C2, 0.016 / 0.013 behind lagged C2).
STDP still adds a little to C2 on lda (0.1165 -> ~0.109) and much less on mlp.
H192_s0 was mid-calibration when the user said stop; I killed run_lab12g.sh (PID 298040) and its 5 H192 workers by PID.
No H192 result.

## 2026-12-23 08:57 — phase H idea 2: input -> input STDP layer (6,320 synapses, learn only), first scoring
Check (inpair12.py check): replayed input spikes = Network.run counts and 10 ms frames exactly; F by matrix vs event loop
rel diff 2e-7. Build 6000 clips in 6 min.
| set (+ "rates" = 80 input rates appended) | lda | mlp |
|---|---|---|
| C2 (c0all) | 0.1165 | 0.1223 |
| C2 + 10 ms lag | 0.1115 | 0.1158 |
| raw pair STDP P10 / P20 / P40 | 0.1691 / 0.1612 / 0.1596 | 0.1511 / 0.1510 / 0.1509 |
| P10 / P20 / P40 + rates | 0.1679 / 0.1625 / 0.1592 | 0.1581 / 0.1495 / 0.1464 |
| symmetric part PS20 + rates | 0.1531 | 0.1467 |
| antisymmetric part PA20 + rates | 0.1598 | 0.1640 |
| soft-bound rule SB / + rates | 0.1800 / 0.1571 | 0.1847 / 0.1728 |
| kernel C2 (same window, z-scored spikes) K10 / K20 / K40 + rates | 0.1154 / 0.1133 / 0.1156 | 0.1183 / 0.1191 / 0.1180 |
| best pair (PS20_rates) + C2 | 0.1171 | 0.1229 |
| best pair + H48 trio | 0.1217 | 0.1342 |
Reading: the raw STDP weights are far worse than both C2 and the hidden trio, but the SAME window on z-scored spikes
beats C2 by ~0.003 on both readers (K20: -0.0032 / -0.0032; at the MATCH/WIN edge). The timing information is there;
the raw weights are swamped by the rates (F_AB grows with rate_A x rate_B, the readers cannot undo a product).
Soft bounds make it worse (weights saturate toward rate-set values). Next (H2, run alongside the queue): rescale
F by the two input rates only (sqrt(n_A n_B)), with and without the chance level subtracted.

## 2026-12-23 12:10 — phase H idea 1 (weights over time) SG24 done; SG48 reader killed (memory); controls queued
Trios with snap_seg=6 (exact: test_seg_exact.py PASS; w diff 1e-16 = summation order). SG24_s0..2 lda 0.1448 / 0.1440
/ 0.1444, mlp 0.1359 / 0.1384 / 0.1373 (= M20 seeds); SG48_s0..2 = H48 seeds (0.1318 / 0.1335 / 0.1329, 0.1275 / 0.1312 /
0.1324). Hidden 19.95-20.11 Hz.
seq12 SG24 (blocks of 200 PCA dims for lda; the mlp reads raw features with BatchNorm, no PCA):
| set | lda | mlp |
|---|---|---|
| final trio (= join M20) | 0.1304 | 0.1332 |
| 6 pieces (34,560 dims) | 0.1204 | 0.1546 |
| final + spread over pieces | 0.1469 | 0.1531 |
| final + drift (last - first) | 0.1871 | 0.1685 |
| first piece / last piece | 0.1914 / 0.1825 | 0.1599 / 0.1639 |
| C2 whole clip | 0.1165 | 0.1223 |
| C2 on the same 6 pieces | 0.1473 | 0.1455 |
| C2 + spread / + drift | 0.1200 / 0.1265 | 0.1304 / 0.1349 |
Reading: on lda the STDP pieces beat the final trio by 0.010 while C2 pieces lose 0.031 to whole-clip C2; mlp gets worse
for both (34k raw dims). Needs the
dims control (6 x 200 PCA dims vs 200; the trio at PCA 400 was 0.1273). Queued: ctrl12 dims (final trio and C2 at one
block of 1200 PCA dims; SG48 pieces). seq12 SG48 exit 137 (out of memory: ran next to inpair12 norm); its "final"
line 0.1256 / 0.1285 = joinH48 (check OK).
Idea 2 H2 so far (rate-normalised pair weights, N1 = F/sqrt(n_A n_B), N2 = minus chance, + rates):
N1_10 0.1613 / 0.1556, N2_10 0.1585 / 0.1576, N2S_10 (symmetric part of N2) 0.1140 / 0.1792, N1_20 0.1562 / 0.1449,
N2_20 0.1533 / 0.1431. N2S_10 lda beats C2 (0.1165) but its mlp is far off: outliers from small counts suspected (mlp
standardises raw features with BatchNorm). Queued: ctrl12 clip (same features clipped to the train 1..99th percentile).
Note: inpair12 norm ran 40 min per set next to the trio runs (I started it in parallel; should have queued it).

## 2026-12-23 12:37 — phase H controls: idea 2 rate-normalised pair STDP MATCHES C2; idea 1 pieces gain is not "more dims"
Idea 2, N2 = (F - chance) / sqrt(n_A n_B), symmetric part (W_AB + W_BA), + input rates (inpair12 norm, ctrl12 clip):
| set | lda | mlp |
|---|---|---|
| C2 | 0.1165 | 0.1223 |
| N2S_10 / clipped | 0.1140 / 0.1125 | 0.1792 / 0.1798 |
| **N2S_20** / clipped | **0.1123** / 0.1123 | **0.1228** / 0.1273 |
| N2S_40 / clipped | 0.1156 / 0.1142 | 0.1230 / 0.1254 |
| N1 (no chance subtraction) 10/20/40 | 0.1613 / 0.1562 / 0.1541 | 0.1556 / 0.1449 / 0.1428 |
| N2 full (both directions) 20/40 | 0.1533 / 0.1529 | 0.1431 / 0.1431 |
| kernel C2 K20 (matched control) | 0.1133 | 0.1191 |
| C2 + 10 ms lag | 0.1115 | 0.1158 |
N2S_20 vs C2: lda -0.0042, mlp +0.0005 -> MATCH by the PLAN rule (within 0.003 on both), not WIN. It ties its matched
kernel-C2 control on lda and is 0.004 behind on mlp; lagged C2 still leads on mlp. Clipping does not help (the 10 ms mlp
failure is not outliers; unexplained). The chance subtraction is what makes it work (N1 -> N2S); the full
two-direction N2 is poor although it holds the same numbers (the symmetric part is what the readers can use; the
antisymmetric "who fires first" part was weak in phase A too).
Caveat: the rate rescale and chance subtraction are done after learning from the weights + the two input spike counts;
a synapse can track both locally, but this is not yet one online rule.
Idea 1 dims control (ctrl12 dims, lda only): final trio at ONE block of 1200 PCA dims: SG24 0.1343 (200 dims 0.1304),
SG48 0.1227 (0.1256); C2 at 1200 dims 0.1177 (0.1165). So more dims do not explain the pieces gain.
SG48 6 pieces: lda **0.1073** (final 0.1256; C2 0.1165; lagged C2 0.1115), mlp raw 0.1647 (69k raw dims overfit).
C2 on the same pieces got worse (0.1473): the gain is specific to the STDP weights over time.
Running: ctrl12 pcamlp = the mlp fed by the lda reader's own per-block PCA front, for every set (fair mlp for pieces).

## 2026-12-23 13:08 — phase H final: fair mlp (PCA front), leaky-C2 twin for idea 1, combos. Verdict
Fair mlp = the lda reader's own per-block PCA front feeding the mlp (ctrl12 pcamlp, leaky12, combo12); it also helps
C2 (0.1223 -> 0.1182), so every set below uses it:
| set | lda | mlp |
|---|---|---|
| C2 | 0.1165 | 0.1182 |
| C2 + 10 ms lag | 0.1115 | 0.1130 |
| kernel C2 K20 | 0.1133 | 0.1214 |
| **idea 2: N2S_20 (rate-normalised pair STDP, symmetric) + rates** | **0.1123** | **0.1185** |
| N2S_20 + C2 | 0.1088 | 0.1199 |
| H24 trio final / 6 pieces | 0.1304 / 0.1204 | 0.1260 / 0.1446 |
| H48 trio final / 6 pieces | 0.1256 / 0.1073 | 0.1178 / 0.1276 |
| C2 on the 6 pieces (no memory) | 0.1473 | 0.1437 |
| leaky C2 pieces, forgetting 3 / 10 / 30 s | 0.1131 / **0.1021** / 0.1050 | 0.1299 / 0.1214 / 0.1250 |
| leaky C2 mean of pieces 3 / 10 / 30 s | 0.1169 / 0.1119 / 0.1192 | 0.1276 / 0.1201 / 0.1287 |
| leaky10 pieces + H48 pieces | 0.0994 | 0.1210 |
(note: with the fair mlp the H48 trio final 0.1178 already ties C2 0.1182 on mlp; lda still 0.009 behind.)

Verdict idea 2 (input -> input STDP, learn only): **MATCH** with C2 (lda -0.004, mlp +0.0003), the first STDP system in
this project to reach the professor's bar. Needed: rescale by the two input spike counts and subtract the chance
level, then the symmetric part — done offline from the weights + counts (local quantities, but not yet one online
rule). Lagged C2 still leads on mlp (0.1130), so "STDP = an online estimator of the window-weighted correlation table"
is the honest reading, which is also the formula the professor asked for.
Verdict idea 1 (reader sees the fingerprint over time): the gain is real (H48 lda 0.1256 -> 0.1073; not more PCA dims)
but NOT STDP-specific: C2 with the same kind of memory (leaky, 10 s) read over the same pieces does as well or better
(0.1021 / 0.1214). STDP adds 0.003 on lda on top of it, nothing on mlp. The general finding: reading a forgetting
summary over time beats a frozen whole-clip summary, for STDP and C2 alike (mlp: only leaky C2 keeps it).
Nothing running; machine free.

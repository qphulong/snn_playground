# lab_08_pass_protocol diary

## 2026-11-23 — lab opened; protocol (user: "auto open a lab 8 protocol screening ... ask verify questions first")

User: screen how the fingerprint is made from the passes: still 16 passes but average the last n (1, 2, 4, 8), or
passes a..b; fewer passes (4 / 8 / 12) or up to 32 (my choice); plus a convergence check ("epoch 8 is not so different
from epoch 9 but epoch 1 is significantly different from epoch 2"). Answers to my questions: new lab
`lab_08_pass_protocol`; champion on 30 s clips without shuffle (= lab_07 L30); one 32-pass run per routing seed; rule
"better EER, else cheapest tie". Code = lab_08_cut_shuffle @ 542c520.

**Today's fingerprint** (all labs since lab_04): 16 passes, reset between passes, snapmean over passes 9-16 (snap_from 8).

**Design.** In reset mode a pass depends only on the weights it starts from, never on later passes, so ONE run of
32 passes that saves each pass's mean weights gives every window: "only b passes, average from a" = window [a, b];
"last n of 16" = [17-n, 16]. The window mean = the mean of the per-pass means (every pass has the same number of
normalisation ticks) = what the snapmean of a b-pass run with snap_from a-1 gives. exc_scale fixed at L30's
(seed 0: 23.896; seeds 1 / 2: 23.565), not recalibrated, so passes 1-16 are exactly L30's.

**Checks** (`test_snap_pass.py`, 2 clips of the 30 s cache, all pass):
1. default kernel = lab_08_cut_shuffle's (542c520) bit for bit;
2. snap_pass, 16 passes: last weights and spike counts bit for bit; snapmean equal to 6e-16; mean of the per-pass weights
   over passes 9-16 = the default fingerprint (5.5e-9, float32 storage);
3. 32 passes: the first 16 per-pass means are bit for bit the 16-pass run's.
On the full run: window [9, 16] must reproduce L30_s0 (0.1422 mlp / 0.1539 lda) within float noise.

**Windows scored** (`pp_score.py`; weights block, the screen's lda and mlp 3 seeds; passes counted from 1):
- reference [9, 16];
- last n of 16: [16, 16], [15, 16], [13, 16], [9, 16]; all 16: [1, 16];
- 4 passes: [4, 4], [3, 4], [1, 4]; 8: [8, 8], [7, 8], [5, 8]; 12: [12, 12], [11, 12], [9, 12], [7, 12];
- 24: [24, 24], [17, 24], [13, 24]; 32: [32, 32], [25, 32], [17, 32], [9, 32];
- single passes 1, 2, 3, 6 (with 4, 8, 12, 16, 24, 32 above: the score's convergence curve).

**Convergence check** (clean test clips): for every pass k, the distance (1 - cosine) of pass k's weights to pass k+1's
and to the end state (mean of passes 17-32), each as a share of the stranger distance at pass k; next to it the same
speaker in another session. Converged = the pass-to-pass step is small next to the session / speaker distances and
stops shrinking.

**Rules (fixed now):**
- Win: a window >= 0.01 better than [9, 16] on BOTH readers -> trio (routing 1, 2 with 32 passes) and join vs joinL30
  (0.1385 / 0.1367); passes again by >= 0.01 on both -> full-scale plan.
- Else cheapest tie: the window with the fewest passes RUN (b) whose score is within 0.005 of [9, 16] on both readers ->
  confirm as a trio (within 0.005 of joinL30 on both); a confirmed tie with b < 16 makes the full-scale extraction cheaper
  (cost ~ b).
- Otherwise: today's protocol stays.

**Cost:** one 32-pass run about 70 min (2x the passes), scoring about 1 h (26 windows); trio +2 runs. Nothing on Kaggle.

## 2026-11-23 — phase 1 (routing seed 0, 32 passes): converged by pass 2; no window wins; cheapest tie = 2 passes

`PP32_s0` (exc 23.896 fixed, 32 passes, snap_pass): 4,757 s for 6,000 clips, healthy (hidden 20.13 Hz, silent 0.000; =
L30). Its own snapmean (passes 9-32): weights 0.1478 ± 0.0107 mlp / 0.1550 lda, input 0.1933 / 0.2258 (= L30 exactly).
`pp_score.py PP32_s0` (`results/pp_PP32_s0.json`, log `results/logs/pp_PP32_s0.log`).

**Reference reproduced:** window [9, 16] lda 0.1539 (= L30_s0 exactly), mlp 0.1414 (L30_s0 0.1422; float32 rounding moves
the mlp within its noise). Below, differences are against this window (0.1414 / 0.1539).

**Convergence** (clean test clips, Euclidean distance as a share of the stranger distance at the same pass):

| pass k | to pass k+1 | to the end state (mean of passes 17-32) | same session | same speaker, other session |
|---|---|---|---|---|
| 1 | 0.476 | 0.489 | 0.268 | 0.832 |
| 2 | 0.078 | 0.066 | 0.204 | 0.812 |
| 3 | 0.071 | 0.056 | 0.203 | 0.811 |
| 4-16 | 0.070 | 0.054 | 0.203 | 0.811 |
| 17-31 | 0.070 | 0.050 (inside the average) | 0.203 | 0.811 |

Plain: pass 1 -> 2 is a big jump (half a stranger); from pass 2 on every step is the same size (0.070) and never
shrinks: the weights reach their fixed point within 2 passes and then jitter around it from pass to pass (about a third
of the same-session distance; most likely the hidden-noise timing, which differs every pass). The session and speaker
distances are fixed from pass 2. "Epoch 8 vs 9" = "epoch 2 vs 3": already converged; only epoch 1 vs 2 differs.

**Windows** (weights block; tie = within 0.005 of [9, 16] on both readers):

| passes run | window | mlp | lda | |
|---|---|---|---|---|
| 1 | [1, 1] | 0.1471 (+0.006) | 0.1623 (+0.008) | worse |
| 2 | [2, 2] | 0.1448 (+0.003) | 0.1529 (-0.001) | tie |
| 3 | [3, 3] | 0.1446 (+0.003) | 0.1544 (+0.000) | tie |
| 4 | [4, 4] / [3, 4] / [1, 4] | 0.1433 / 0.1449 / 0.1430 | 0.1544 / 0.1525 / 0.1548 | ties |
| 6 | [6, 6] | 0.1438 | 0.1529 | tie |
| 8 | [8, 8] / [7, 8] / [5, 8] | 0.1438 / 0.1405 / 0.1410 | 0.1563 / 0.1544 / 0.1533 | ties |
| 12 | [12, 12] / [11, 12] / [9, 12] / [7, 12] | 0.1422 / 0.1417 / 0.1476* / 0.1413 | 0.1531 / 0.1548 / 0.1560 / 0.1544 | ties (* mlp ± 0.008) |
| 16 | [16, 16] / [15, 16] / [13, 16] / [9, 16] / [1, 16] | 0.1487* / 0.1443 / 0.1435 / 0.1414 / 0.1413 | 0.1546 / 0.1559 / 0.1546 / 0.1539 / 0.1535 | ties (* mlp ± 0.008) |
| 24 | [24, 24] / [17, 24] / [13, 24] | 0.1426 / 0.1447 / 0.1436 | 0.1552 / 0.1544 / 0.1549 | ties |
| 32 | [32, 32] / [25, 32] / [17, 32] / [9, 32] | 0.1430 / 0.1426 / 0.1431 / 0.1476* | 0.1558 / 0.1534 / 0.1538 / 0.1550 | ties (* mlp ± 0.011) |

- **No window wins** (>= 0.01 better on both readers): the best are 0.0009 better on mlp ([7, 8]) and 0.0014 on lda ([3, 4]).
- The three windows outside the tie band ([9, 12], [16, 16], [9, 32]) are out only on the mlp, each with a large mlp
  seed spread (± 0.008-0.011) and lda in the band: one unstable mlp seed, not a worse fingerprint.
- Averaging more passes adds little: single passes from pass 2 on tie the 8-pass average; 2-8 passes averaged pull the
  mlp in by about 0.002-0.003.
- **Cheapest tie by the rule: 2 passes, fingerprint = pass 2's mean weights** ([2, 2]: +0.0034 mlp, -0.0011 lda);
  8x fewer passes than today. Next (rule): confirm as a trio, P2_s0/1/2 = 2-pass runs (snap_from 1), joined, within 0.005 of
  joinL30 (0.1385 / 0.1367) on both readers. P2_s0 must also reproduce [2, 2].

## 2026-11-23 — phase 2: the 2-pass fingerprint confirmed as a trio — TIE with today's 16-pass protocol

`run_P2.sh`: P2_s0/1/2 = 2 passes, snap_from 1 (fingerprint = pass 2's mean weights), exc fixed at L30's per seed;
about 6 min of simulation per network (16 passes: about 38 min). P2_s0 reproduces window [2, 2] exactly (0.1448 / 0.1529).

| | s0 mlp / lda | s1 mlp / lda | s2 mlp / lda | trio mlp | trio lda |
|---|---|---|---|---|---|
| L30, 16 passes, avg 9-16 | 0.1422 / 0.1539 | 0.1502 / 0.1471 | 0.1398 / 0.1539 | 0.1385 ± 0.0033 | 0.1367 |
| P2, 2 passes, pass 2 | 0.1448 / 0.1529 | 0.1501 / 0.1495 | 0.1418 / 0.1562 | 0.1402 ± 0.0063 [0.1352, 0.1381, 0.1473] | 0.1363 |

Rule (cheapest tie confirmed when the trio is within 0.005 of joinL30 on both readers): mlp +0.0017, lda -0.0004 ->
**CONFIRMED TIE.** Distances same session / speaker 0.204 / 0.812 (L30 trio: 0.189 / 0.810). Input rates identical.

Plain: on the 30 s screen, 2 passes per clip make as good a fingerprint as 16. The weights reach their fixed point in
2 passes; the other 14 only average out a small pass-to-pass jitter that the readers do not need. For full scale this
would cut the SNN extraction to about 1/8 of the passes (lab_08_fullscale_30s's wave: 38 Kaggle sessions of up to ~8 h).
Not yet shown: that it holds at full scale (the backend there has ~10x the speakers and may use finer detail) — a
full-scale check would be one wave at 2 passes, or a vox1-only extraction compared on the same backend. User's call.

## 2026-11-23 — CLOSED (user: "close both labs and clean up and commit")

**Conclusion: TIE at 1/8 of the cost.** Per-clip STDP weights converge by pass 2 (pass 1 -> 2 = 0.476 of a stranger,
then a flat 0.070 pass-to-pass jitter). No pass window beats today's [9, 16] by 0.01; 2 passes (fingerprint = pass 2's
mean weights) tie it on a trio (joinP2 0.1402 / 0.1363 vs joinL30 0.1385 / 0.1367), about 6 vs 38 min of simulation per
network. Shown on the 30 s screen only: a full-scale check (Kaggle, user's call) is needed before the full-scale
extraction switches to 2 passes. Supports converge + snapmean: convergence is fast and measurable.

**Cleanup:** deleted `runs/wpass_PP32_s0.npy` (1.4 GB; rerun = one 32-pass run, about 80 min, then `pp_score.py`),
the `cache_j6x8000` link and the copies `runs/wta_L30_s{0,1,2}.npz` (originals in lab_07/runs). Kept:
`runs/wta_PP32_s0.npz`, `runs/wta_P2_s{0,1,2}.npz`, `results/pp_PP32_s0.json`, all results and logs.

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

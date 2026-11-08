# lab_05 plan: three kernels with different time scales (approved 2026-11-06; run: NO PASS, see DIARY.md)

Idea (user, 2026-11-05): F_sparse24x3, but each of the three networks ("kernels") learns from a
different timing range and fires at a different rate. Nothing below has been run.

## 1. What stays the same as F_sparse24x3

- Three independent F_sparse24 networks that do not inhibit each other: 80 zca20 inputs, 24 hidden,
  all-to-all inhibition 1.0, fixed routing (8 strong random inputs, weak 0.05) = 75% of the excitatory
  budget, plastic triplet STDP = 25% at lr 0.25, threshold jump 0.05 / tau_vth 2 s, 16 passes,
  snapmean from pass 8. Routing seeds 0, 1, 2. Weights of the three are joined (72 x 80) for the reader.
- Same screen: 6,000 clips, same split, same readers (mlp 3 seeds, lda).

## 2. What changes per kernel

The user's rule (2026-11-06): tau does not have to lie inside the timing range. It has to be the value
that learns *best* from that range.

**How "learns best" is measured here.** In STDP a pre spike followed by a post spike Δ ms later changes the
weight by exp(-Δ/tau). So tau decides how much of the learning comes from each gap. The score is the
share of the whole STDP window that falls inside the kernel's range:
share = exp(-a/tau) - exp(-b/tau) for range a..b ms. The best tau is (b - a) / ln(b / a).

| tau (ms) | share 10-25 ms | share 25-60 ms | share 60-150 ms |
|---|---|---|---|
| 16 | **0.326** | 0.186 | 0.023 |
| 20 (now) | 0.320 | 0.237 | 0.049 |
| 40 | 0.244 | **0.312** | 0.200 |
| 60 | 0.187 | 0.291 | 0.286 |
| 70 | 0.167 | 0.275 | 0.307 |
| 100 | 0.126 | 0.230 | **0.326** |

Reading: tau 60-70 still *hears* a 10-25 ms gap well (exp(-25/65) = 0.68), but it hears 50-100 ms gaps
almost as well. Only 17-19% of its learning would then come from 10-25 ms, against 33% at tau 16-20.
The rest would overlap with kernels 2 and 3. So by this measure the current tau of 20 ms is already
about the best for 10-25 ms (0.320 vs the maximum 0.326).

Caveat: the score treats every gap as equally common. If the network's real gaps are mostly short, a
larger tau costs less than the table says. Step 0 (optional) measures the real gaps.

Proposed kernels (ranges for kernels 2 and 3 are my guess at "around 50" and "around 100", so that the
three ranges touch and do not overlap):

| kernel | timing range | STDP tau (taupre = taupost) | slow traces tau_x / tau_y | hidden rate | rate x tau | routing seed |
|---|---|---|---|---|---|---|
| k1 | 10-25 ms | 20 ms (unchanged) | 100 / 125 ms | 20 Hz | 0.4 | 0 |
| k2 | 25-60 ms | 40 ms | 200 / 250 ms | 10 Hz | 0.4 | 1 |
| k3 | 60-150 ms | 100 ms | 500 / 625 ms | 5 Hz | 0.5 | 2 |

- k1 is the current network unchanged, so its screen run equals `s0_ref` (0.2071).
- Slow traces scale with tau (same ratio 5 and 6.25 as now). The other option is to keep them at
  100 / 125 ms for every kernel. **User to decide.**
- STDP amplitudes stay at lr 0.25 for all kernels. A larger tau gives each spike pair more learning, but a
  lower rate gives fewer pairs. rate x tau stays about 0.4-0.5, so the learning per clip stays about the same.
- Rate: exc_scale is calibrated per kernel to its target, as now (`wta_screen.py` TARGET argument).

## 3. Runs (screen, about 7 min each, 7 runs about 50 min, all local)

| run | routing | tau | rate | why |
|---|---|---|---|---|
| b0 | 0 | 20 | 20 | = k1; same as s0_ref; runs/ was deleted at lab_04 close |
| b1 | 1 | 20 | 20 | baseline trio (heads.json three_heads 0.1988 / 0.2429) |
| b2 | 2 | 20 | 20 | baseline trio |
| k2 | 1 | 40 | 10 | kernel 2 |
| k3 | 2 | 100 | 5 | kernel 3 |
| r2 | 1 | 20 | 10 | control: k2's rate with the old tau |
| r3 | 2 | 20 | 5 | control: k3's rate with the old tau |

Joins (`join_heads.py`, weights only): base = b0+b1+b2; **multi = b0+k2+k3**; rate-only = b0+r2+r3.
The rate-only join tells whether a gain comes from the new tau or only from the lower rate.

Command shape (kernel 2):
`python wta_screen.py k2 24 1 10 init=sparse1 alpha=0.75 lr=0.25 tau_vth=2000 vth_jump=0.05 n_epochs=16 snap_from=8 taupre=40 taupost=40 tau_x=200 tau_y=250`
(`wta_screen.py` already passes these tau settings to the network; no code change needed.)

## 4. Pass rule (fixed before the runs)

- Win: multi join mlp <= 0.196 (base trio 0.1988, other same-tau trios 0.2001-0.2025, join seed sd about
  0.004), and lda clearly below 0.2429.
- For each kernel alone: weights vs input mlp gap (k1 now +0.029). If k3's weights only repeat the
  input rates (gap near 0), k3 adds nothing.
- Health: silent share and min rate per kernel (risk: at 5 Hz some neurons go silent).
- If multi wins on the screen, full scale follows the F3_FULLSCALE steps (about 3 accounts x 3 kernels).

## 5. Optional step 0: measure the real gaps (about 5 min, local)

Run k1 (F_sparse24) on 200 screen clips and count how often an input spike comes Δ ms before a
hidden spike, for Δ 0-200 ms, against what chance gives at the same rates. That shows which gaps
really carry learning and lets the taus be chosen from real gaps instead of the flat assumption above.
Needs a small new script (spike times are not stored now).

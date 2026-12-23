# lab_12 plan (written 2026-12-22 before any run)

Screen = lab_11 phase 1 mel20 (6000 clips, same split, readers lda + mlp x3). References (lab_11):
trio joinM20 lda 0.1304 / mlp 0.1332; C2 (c0all = input rates + all 3,160 pairs) lda 0.1165 / mlp 0.1223;
trio + C2 lda 0.1096 / mlp 0.1195. Single seed M20_s0 weights lda 0.1448 / mlp 0.1359.

## Phase A — diagnostics, no STDP runs (diag12.py)
- A1 C2 rebuilt from top-k components, k 1..32. Prediction: if few k already reach the trio's EER, STDP's loss is
  coverage (it keeps only strong patterns).
- A2 trio + input rates. Prediction: small gain (rates alone 0.19; single-seed "full" did not help in lab_11).
- A3 lagged C2 (10 / 20 ms, full asymmetric). This is the fair stronger control: if lags help C2, the bar for STDP rises.

## Phase B — single-seed STDP screen (routing seed 0), one axis at a time, hidden rate re-calibrated to 20 Hz
R0 reproduction; competition inh 0.5 / 0.25; plastic budget alpha 0.5 / 0.9; STDP window tau 10 / 40 ms;
routing width k 4 / 16; depression ratio 1.0 / 1.4; capacity H 48; noise lr 0.1 with 4 passes.
Paired against R0 (same routing seed). Promote to a trio (seeds 1, 2 + join) if mlp improves by >= 0.003
without lda getting worse by > 0.003; at most the 3 best. Then one combination trio of the best axes.
Also: 3 extra routing seeds of the base -> 6-routing join (coverage at the system level; larger vector, noted).

## Rule
Trio vs C2 on both readers. MATCH = within 0.003 of c0all on both; WIN = better on both. Anything that helps STDP
is also checked against lagged C2 (A3). Framing: which function of the input is more useful, never "STDP learns more
than the input". Screen only: nothing goes to full scale or Kaggle without the user.

## Phase H (2026-12-23 day run, user's ideas; approved 08:27)
All on the lab_12 screen set (6000 mel20 clips, same split, LDA + MLP 3 seeds). Start ~08:45, hard stop 16:45.

### Idea 2: input-to-input STDP layer (first, ~3 h)
- New script `inpair12.py`. For every ordered pair A→B of the 80 inputs (6,320 synapses), pair STDP driven by the same input spikes the SNN sees. No effect on any voltage, so no network to simulate, only spike traces (numba).
- Weight A→B grows when A fires shortly before B and shrinks when B fires before A. Per clip from the same start, 2 passes, read the weights at the end (same protocol as S).
- Arms (single run each, readers as usual):
  - P20: linear rule (no weight limits), window 20 ms on both sides.
  - P10 and P40: window 10 ms and 40 ms.
  - PSB: the real version, with soft weight limits like our hidden STDP, window = best of the above.
  - PSYM / PASYM: symmetric part only (A→B + B→A) vs asymmetric part only (A→B − B→A), to see what "who fires first" adds.
  - Each arm with and without the 80 input rates appended (C2 has them).
- Controls in the same pass: plain C2, C2 + 10 ms lag (have both), and "kernel C2" = z-scored cross-correlation weighted by the same STDP window (the matched control).
- Joins: best P arm + H48 trio, best P arm + C2.
- Verdict rule (PLAN.md): MATCH = within 0.003 of C2 on both readers, WIN = better on both; also report against lagged and kernel C2.
- Time: code + exactness check (linear rule vs direct correlogram formula on 2 clips) 45 min; one spike pass that saves input spikes to disk ~25 min; ~6 arms x ~12 min; joins 20 min. ~3 h, done ~11:45.

### Idea 1: fingerprint over time (second, ~3.5 h)
- Add weight snapshots to `wta_screen.py`: during pass 2, save the 3 x 24 weights every 5 s (6 snapshots per 30 s clip). Default off, output bit-identical when off (checked like the cen change).
- Run the H24 trio (S, current default) with snapshots: 3 x ~14 min. H48 too if time allows (3 x ~17 min).
- C2 per 5 s segment (6 tables per clip), from the saved spikes, ~15 min.
- New reader `seq12.py`: small attention-pooling MLP over the 6 snapshots (same size budget as the current MLP); also mean-only of snapshots as a sanity control.
- Fair comparison: S sequence vs S final, C2 sequence vs C2 whole clip. STDP gains only count if they beat what the same reader gives C2.
- Time: code 1 h, runs ~1 h 15 min, reader + scoring 1 h. Done ~15:30.

### Safety
- Local CPU only, no Kaggle. Heartbeat log, DIARY entries and a commit after every phase.
- Nothing starts after 16:15 that can't end by 16:45. At 16:45 I stop my own processes by PID, write the DIARY and commit, so the machine can be shut down at 17:00.
- If idea 2 code isn't exact by 10:00, I report that and go straight to idea 1.

Changes while coding: segments = 6 equal pieces of the clip (clips are 27-30 s, not all 30); the over-time reader = the 6 pieces as 6 reader blocks + spread / drift summaries (reuses the validated LDA/MLP readers) instead of a new attention reader; the H48 trio with snapshots is queued (build was faster than estimated).

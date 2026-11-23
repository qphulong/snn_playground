# lab_08_cut_shuffle diary

## 2026-11-23 — lab opened; cut-and-shuffle screen protocol (waiting for the user's approval)

User: "what about full scale data augmentation, i think a 30 second, random cut n time, then random shuffle them, each
pass through the snn we do an entirely new cut and shuffle", then "open a lab 8 for this, screen first, tell me the snn
protocol first, when i approve go for screen". Code = lab_07 @ e1b556a.

Prior evidence (lab_07 order probe, 15 s): reordering 3 thirds per pass moved the weights 3% of the same-session
distance, one random cut + swap 4%, crop 60% 29% (and crop 60% screened worse). Expected: small n ties L30, large n
(pieces near STDP's ~0.1 s memory) hurts. The screen measures it.

**Network (unchanged champion, = lab_07 L30):** F_sparse24 (24 hidden, fully connected soft-WTA, sparse fixed routing
k 8 strong / weak 0.05, alpha 0.75 fixed part, triplet STDP lr 0.25, tau_vth 2000, vth_jump 0.05), reset mode (state
reset before each pass, weights carry over), 16 passes, snapmean from pass 8, exc_scale recalibrated to 20 Hz hidden.
Input = lab_01 B_hz20_in20 zca20 (80 inputs, 20 Hz).

**Data:** `cache_j6x8000` (up to 6 consecutive ~5 s pieces of one session, median 28.5 s, mean 22.2 s), same split
(600 train / test speakers as every screen).

**New option** `pass_order=cutshuf`, `n_cut=N`: before EVERY pass (pass 0 included), cut the clip at N-1 random points
(uniform over the clip, sorted, distinct, every piece >= 1 ms), shuffle the N pieces, play them back to back. Same length
as the clip, so calibration and snapmean are unchanged. Draw seeded by (clip seed, pass) -> reproducible, different every
pass and every clip. Each training and test clip is treated the same way (the fingerprint of a test clip is also made
from shuffled passes). The input layer runs on the shuffled current, so the input rates are recomputed per run.

**Checks before scoring:** (1) cache rebuilt = lab_07's: input spike counts of L30_s0 reproduced on 4 clips;
(2) `pass_order=same` reproduces L30_s0 bit for bit (`test_rule_exact.py`); (3) `cutshuf n_cut=1` = same (bit for bit).

**Arms, phase 1** (routing seed 0, singles, vs L30_s0 weights 0.1422 mlp / 0.1539 lda):

| arm | pieces | mean piece on a 22 s clip |
|---|---|---|
| CS4 | 4 | about 5.6 s |
| CS16 | 16 | about 1.4 s |
| CS64 | 64 | about 0.35 s |
| CS256 | 256 | about 0.09 s (near STDP's memory: expected to hurt; tells where the floor is) |

**Readers:** the screen's lda and mlp (3 seeds), blocks weights / input / full, as lab_07.

**Rules (fixed now):**
- Sieve: an arm goes to a trio (routing 1, 2 + join) if its single beats L30_s0 by >= 0.01 on BOTH readers
  (single-run mlp noise about ±0.004).
- Pass: the trio beats joinL30 (0.1385 mlp / 0.1367 lda) by >= 0.01 on BOTH readers -> write a full-scale plan.
- No arm through the sieve -> NO PASS, idea closed.

**Cost:** cache rebuild about 1.5 h; each single about 40 min alone (L30: 33 min of simulation for 6,000 clips + readers),
4 singles about 2.7 h one after another (two at a time on 4 cores is not faster). Nothing on Kaggle.

## 2026-11-23 — approved, renamed, code + checks done, screen queued (user: "rename to lab 8 something ... then you are freely to act on the new lab 8")

Renamed lab_09_cut_shuffle -> lab_08_cut_shuffle (a second lab_08 next to lab_08_fullscale_30s).

**Code.** `snnfp/network.py`: `pass_order="cutshuf"`, `n_cut` (default 1): before every pass (pass 0 included) n_cut-1
distinct cut points drawn uniformly over the clip's frames, pieces played in a random order, seeded by (clip seed, pass).
New `test_cutshuf.py`, `check_cache30.py` (copy of check_cache15.py for the 30 s cache), `chain_cs.sh` (waits for the cache,
then `run_night.sh results/logs/cs_phase1.txt`).

**Checks (all pass):**
1. `test_cutshuf.py`: default kernel = lab_07's (e1b556a) bit for bit; cutshuf n_cut 1 = default bit for bit; n_cut 4 / 64:
   all 16 passes play a reordering of the clip's own frames (same columns, same length), every pass different, weights
   differ from the default. ALL OK.
2. `check_cache30.py` (on the first clips of the rebuilding cache): input spike counts equal lab_07's stored L30_s0 on 4/4
   clips (lengths 27.8-30.0 s); snapmean weights equal up to float16 storage (max diff 9e-5).

Cache `cache_j6x8000` rebuild started 2026-11-23 (log `results/logs/cache_j6x8000.log`); phase 1 (CS4, CS16, CS64, CS256)
starts automatically after it (heartbeat `results/logs/night_heartbeat.log`).

## 2026-11-23 — phase 1 results: NO PASS (every arm ties L30)

Ran 12:23-14:56 (`results/logs/cs_phase1.txt`, logs `results/logs/CS*.log`), all exit 0, about 38 min each. Every arm
calibrated to L30's exc_scale 23.896 (shuffling keeps the drive), healthy: hidden 20.0 Hz, silent 0.000.

| arm (pieces, mean piece on 22 s) | weights mlp | weights lda | input mlp | input lda | full mlp | full lda | weights vs input (mlp) | dist. same session / speaker |
|---|---|---|---|---|---|---|---|---|
| L30_s0 (lab_07, no shuffle) | 0.1422 | 0.1539 | 0.1933 | 0.2258 | 0.1397 | 0.1544 | +0.051 | 0.189 / 0.810 |
| CS4 (5.6 s) | 0.1433 ± 0.0046 | 0.1515 | 0.1922 | 0.2269 | 0.1389 | 0.1531 | +0.049 | 0.175 / 0.809 |
| CS16 (1.4 s) | 0.1406 ± 0.0064 | 0.1527 | 0.1938 | 0.2262 | 0.1405 | 0.1524 | +0.053 | 0.169 / 0.809 |
| CS64 (0.35 s) | 0.1421 ± 0.0026 | 0.1500 | 0.1917 | 0.2283 | 0.1412 | 0.1506 | +0.050 | 0.165 / 0.808 |
| CS256 (0.09 s) | 0.1431 ± 0.0022 | 0.1496 | 0.1924 | 0.2217 | 0.1423 | 0.1481 | +0.049 | 0.164 / 0.807 |

- **Sieve (>= 0.01 better than L30_s0 on BOTH readers): no arm passes.** mlp moves -0.002 to +0.001 (noise); lda is
  0.001-0.004 better in every arm, at most 0.0043 (CS256), under half the bar and inside the lda's ±0.005.
  => NO PASS by the fixed rule; no trio, no full-scale plan.
- Predictions: ties at small n were right; "CS256 hurts" was WRONG — even 0.09 s pieces (near STDP's ~0.1 s memory)
  leave the speaker identity intact. The weights depend on which short stretches of sound the clip contains, not on their
  order, down to about 0.1 s pieces; the fake timing at the joins (255 per pass) costs nothing measurable.
- Only consistent movement: the same-session distance falls with n (0.189 -> 0.164), the speaker distance does not
  (0.810 -> 0.807). Shuffling removes order-specific detail that two clips of a session do not share; it does not bring
  clips of the same speaker in other sessions closer. Same-session pairs are never scored, so it does not show in EER.
- Plain: cut-and-shuffle before every pass gives the same fingerprint as playing the clip as it is. As augmentation it
  adds nothing for the fingerprint.

## 2026-11-23 — phase 2: CS16 trio, NO PASS (user: "i see 16 seem a little better, no?", then "run the CS16 trio")

CS16 routing 1 / 2 (`results/logs/cs_phase2.txt`; s0 = the phase-1 CS16 run, copied to CS16_s0), joined with join_heads.py.

| | s0 mlp / lda | s1 mlp / lda | s2 mlp / lda | trio mlp | trio lda |
|---|---|---|---|---|---|
| L30 (no shuffle) | 0.1422 / 0.1539 | 0.1502 / 0.1471 | 0.1398 / 0.1539 | 0.1385 ± 0.0033 | 0.1367 |
| CS16 | 0.1406 / 0.1527 | 0.1499 / 0.1453 | 0.1410 / 0.1485 | 0.1407 ± 0.0022 | 0.1359 |

Rule (trio >= 0.01 better on both readers): mlp +0.0022 (worse), lda -0.0008 -> **NO PASS**. Per seed the mlp moves
-0.0016 / -0.0003 / +0.0012 (noise); lda is 0.001-0.005 better per seed but the join erases it. CS16's phase-1 lead was
noise. Cut-and-shuffle closed as an idea (lab stays open until the user closes it).

## 2026-11-23 — CLOSED (user: "close both labs and clean up and commit")

**Conclusion: NO PASS.** A fresh random cut-and-shuffle of the 30 s clip before every STDP pass (4-256 pieces, down to
about 0.1 s) gives the same fingerprint as playing the clip straight: singles tie L30_s0, CS16 trio 0.1407 / 0.1359 vs
joinL30 0.1385 / 0.1367. The fingerprint depends on which short sounds a clip holds, not their order; as augmentation
it adds nothing. Today's protocol stays.

**Cleanup:** deleted `cache_j6x8000/` (10 GB; rebuild with `build_cache_join.py 6 8000`, about 1.5 h) and the copies
`runs/wta_L30_s{0,1,2}.npz` (originals in lab_07/runs). Kept: `runs/wta_CS*.npz` (27 MB each), all results and logs.

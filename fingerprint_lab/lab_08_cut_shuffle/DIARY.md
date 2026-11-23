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

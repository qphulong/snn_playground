# lab_06 night 1 — screen plan (waiting for the user's go)

All networks are **F_sparse24** (24 hidden, inhibition 1.0, 20 Hz, fixed part 75%, STDP x0.25, slow threshold,
16 passes, snapmean from pass 8) unless a row says otherwise. Every test is **3 networks, routing seeds 0/1/2, joined**
(user, 2026-11-12: "do on the 24x3 network cause 120 seem unnecessary expensive").

Reference: b0+b1+b2 joined, weights only: **MLP 0.1988, LDA 0.2429** (lab_05). Other random trios: MLP 0.2001-0.2025
(mean 0.2006), LDA 0.2429-0.2481 (mean 0.2454). Single networks: MLP 0.2071-0.2085, LDA 0.2631-0.2648.
MLP seed noise about 0.003-0.004.

Script: `run_night1.sh` (one run at a time, heartbeat `results/logs/night1_heartbeat.log`, restartable).

## Test 1 (user's idea): fixed routes learned from ONE person

The screen uses 800 of the 1,211 VoxCeleb1 dev speakers; reference speakers come from the other 411 (451 eligible
with >= 3 sessions and >= 20 utterances), so no screen speaker is seen. Per person: 20 clips (5 s, round robin over
sessions, about 100 s), 16 passes, each neuron keeps its 8 largest learned weights as its strong routes
(`make_routes.py`, files `results/routes_<tag>.npy/.json`, already made).

Pre-check (done, `results/logs/make_routes.log`):

| mode | neuron cosine | strong-set overlap | inputs used | routes kept from random seed |
|---|---|---|---|---|
| random routing (seeds 0-2) | | 0.10 | 73-75 / 80 | |
| **pure**: learn from the person only (no fixed part, random start) | 0.985-0.990 | 0.44-0.56 | 27-37 | |
| pure, stronger inhibition while learning (2 / 4 / 8) | 0.99 | 0.38-0.51 | 31-41 | |
| **refined**: the person reshapes a random routing (F_sparse24 learning, top 8 of the plastic part) | 0.905-0.925 | 0.25-0.41 | 45-51 | 3.5-4.1 of 8 |

Pure learning COLLAPSES (all neurons learn the same loud inputs, as in lab_03). Refined keeps the neurons different;
the person changes about half of each neuron's routes.

| trio | people (held-out rank) | mode | runs |
|---|---|---|---|
| rA1-3 | 0, 1, 2 | refined, seeds 0/1/2 | 3 |
| rB1-3 | 3, 4, 5 | refined, seeds 0/1/2 | 3 |
| uA1-3 | 0, 1, 2 | pure (control: shows the cost of collapse) | 3 |

**Pass (fixed before running):** BOTH refined trios reach MLP <= 0.196, or BOTH give a clear LDA gain (<= 0.2379,
i.e. 0.005 below the best random trio). One trio alone is luck.

## Test 2 (approved idea 2): plastic hidden-to-hidden synapses as a second fingerprint

The all-to-all inhibition (start 1.0) learns with the kernel's existing inhibitory STDP (upper bound 2.0); its
snapmean over the same ticks as the input weights is read out: 24 x 23 = 552 numbers per network (1,656 per trio).
Rate is calibrated with plasticity on. One-clip check: inhibition spreads 0.83-1.18, mean stays 1.00, rate unchanged.

| trio | inhibitory STDP | runs |
|---|---|---|
| lat_s0-2 | x0.25 (as input->hidden) | 3 |
| lat4_s0-2 | x1 | 3 |

Joins per trio: input->hidden weights only (`_w`, should tie the reference: does plastic inhibition hurt them?),
hidden->hidden only (`_lat`, does it hold identity?), both (`_both`).

**Pass:** `_both` reaches MLP <= 0.196 or LDA <= 0.2379.

## Test 3 (user's idea): clip length x passes

The local VoxCeleb1 audio is cut at about 5 s (median 4.99 s, max 5.06 s), so the screen can only go SHORTER.
Clips are re-encoded from the audio cut to the length (the encoder normalises each clip by its own level, so cutting
the 5 s features would leak); re-encoding at 5 s reproduces the cache exactly. `build_cache_len.py`, caches
`cache_<ms>/` (about 5 min each).

| trio | length | passes | runs |
|---|---|---|---|
| L15 | 1.5 s | 16 | 3 |
| L25 | 2.5 s | 16 | 3 |
| L35 | 3.5 s | 16 | 3 |
| (b0-2) | 5 s | 16 | reference |
| L15p32 | 1.5 s | 32 | 3 |
| L25p32 | 2.5 s | 32 | 3 |

A measurement, no pass rule: EER against length (singles and trios). If it still falls steeply from 3.5 to 5 s,
length is a lever; going past 5 s then needs longer audio (joined utterances of a session, or the 8 s full scale).

## Dropped after checks

- Fixed-total normalisation (idea 3): the existing cap already holds every neuron's total at the cap (column sums
  5.905-5.907 vs cap 5.907 on a clip), so it would change almost nothing. The user was right.
- Clips per session: mostly a backend question; the screen cannot judge it well.

## Cost

31 runs (b0 done; about 15 min per 5 s run incl. readers, about 9-15 min for short clips) + 3 caches + joins: about 7.5 h.
Order: reference trio, test 1, test 2, test 3 (so the most important finish first).

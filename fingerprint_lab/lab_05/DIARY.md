# lab_05 diary

## 2026-11-06 — lab opened, plan drafted

User: "please prepare lab 5". Copied lab_04 code @ 513a941 and the screen baselines.
User on tau (verbatim): "when i say tau to detect within range 10-25ms, i dont mean that tau to be in
that range, i mean the tau have to be some value that able to efficiently learn from 10-25ms range, it
could be 60 or 70 ms aslong as it efficienly work in 10-25 ms".
Draft in `KERNELS_PLAN.md`: tau per kernel chosen as the value that puts the largest share of the STDP
window inside the kernel's range (k1 20 ms, k2 40 ms, k3 100 ms). By this measure 60-70 ms would put only
17-19% of k1's learning in 10-25 ms, against 32% at 20 ms. Waiting for the user to confirm the architecture.
Nothing run.

## 2026-11-06 — step 0: real input->hidden gaps in k1 (`step0_gaps.py`, log `results/logs/step0_gaps.log`)

User: "i agree with your plan, you have permission to go all step" (taus 20/40/100, slow traces scaled,
rate-only controls kept, step 0 included). k1 = s0_ref on 200 training clips, last pass at 1 ms
(input 20.2 Hz, hidden 20.6 Hz). Observed / chance, each hidden neuron's 8 strong inputs, input first:
1 ms 6.40, 3-5 ms 1.97, 10 ms 1.67, 20 ms 1.43, 25 ms 1.35, 40 ms 1.22, 60 ms 1.11, 100 ms 1.01, 150 ms 0.98.
Hidden first: 5 ms 1.84, 10 ms 1.38, 25 ms 1.12, 50 ms 1.03. All 80x24 pairs: near 1 beyond 25 ms.
Share of the real learning signal (excess x exp(-d/tau), d 1-200) in 10-25 / 25-60 / 60-150 ms:
tau 20: 0.217 / 0.072 / 0.003; tau 40: 0.254 / 0.138 / 0.010; tau 60: 0.263 / 0.170 / 0.014;
tau 100: 0.271 / 0.201 / 0.016 (rest from 1-10 ms).
Reading: (1) the flat-gap table in KERNELS_PLAN.md was wrong for this network: with the real gaps a larger
tau gives the 10-25 ms range MORE share (user's point holds: 60-70 ms > 20 ms). (2) There is almost no
input->hidden timing beyond about 100 ms, so no tau makes a kernel learn mainly from 60-150 ms; k3 at
100 ms mostly learns 1-60 ms timing with a longer memory. Measured in k1 only (20 Hz); k2/k3 gaps may differ.
Step 1 runs as planned (not changed by this).

User: "approve, you are free to do what ever you want with the 3 different tau kernel structure".
Added k1t60 (routing 0, tau 60, slow traces 300/375, 20 Hz) after the 7 runs (`run_step1b.sh`).
b0 reproduces s0_ref exactly (weights mlp 0.2071 / lda 0.2631, input 0.2364, silent 0.000); about 11 min per run.

## 2026-11-06 — step 1 + step 2: screen runs and joins (logs `results/logs/`)

Single kernels (weights only; mlp mean of 3 seeds / lda; gap = weights vs input mlp):

| run | routing | tau (slow) | rate | mlp | lda | gap | silent |
|---|---|---|---|---|---|---|---|
| b0 (= k1, = s0_ref exactly) | 0 | 20 (100/125) | 20 | 0.2071 | 0.2631 | +0.029 | 0.000 |
| b1 | 1 | 20 | 20 | 0.2085 | 0.2633 | +0.028 | 0.000 |
| b2 | 2 | 20 | 20 | 0.2074 | 0.2648 | +0.029 | 0.000 |
| k2 | 1 | 40 (200/250) | 10 | 0.2109 | 0.2673 | +0.026 | 0.000 |
| k3 | 2 | 100 (500/625) | 5 | 0.2249 | 0.2850 | +0.012 | 0.005 |
| r2 | 1 | 20 | 10 | 0.2168 ± 0.0066 | 0.2646 | +0.020 | 0.000 |
| r3 | 2 | 20 | 5 | 0.2185 | 0.2710 | +0.018 | 0.004 |
| k1t60 | 0 | 60 (300/375) | 20 | 0.2083 | 0.2763 | +0.028 | 0.000 |

Joins (`join_heads.py`, weights only, 5760 dims):

| join | runs | mlp | lda |
|---|---|---|---|
| base | b0+b1+b2 | **0.1988** ± 0.0039 | 0.2429 |
| multi (plan) | b0+k2+k3 | 0.2022 ± 0.0016 | 0.2427 |
| rateonly | b0+r2+r3 | 0.2049 ± 0.0052 | 0.2388 |
| t60_40_100 | k1t60+k2+k3 | 0.2066 ± 0.0017 | 0.2475 |
| t60_40_20 | k1t60+k2+b2 | 0.1999 ± 0.0015 | 0.2456 |

base reproduces lab_04 heads.json exactly (0.1988 / 0.2429).
**Result: NO PASS.** Pass was multi mlp <= 0.196 and lda clearly below 0.2429; multi is 0.2022 / 0.2427,
inside the spread of other same-tau trios (0.2001-0.2025). No join beats base.
Reading: (1) every slower kernel is weaker alone than a 20 ms / 20 Hz kernel, and the join does not get
back more than it loses; (2) at 10 Hz, tau 40 beats tau 20 (0.2109 vs 0.2168, control seed sd 0.0066);
at 5 Hz, tau 100 is worse than tau 20 (0.2249 vs 0.2185), as step 0 predicted (almost no timing beyond
about 100 ms); (3) tau 60 at 20 Hz ties tau 20 on mlp (0.2083 vs 0.2071) but is worse on lda (0.2763 vs
0.2631), and it does not make the join better. Different time scales do not add identity that three
routings of the same 20 ms / 20 Hz network do not already give. No full scale.

## 2026-11-06 night — five ideas (user: "approve all 5, now are now freely explore the 5 ideas")

Queues (one run at a time; heartbeat `results/logs/night_heartbeat.log`):
- A (`run_night_a.sh`): idea 1 t40r20 / t100r20 / t30r20 (taus 40 / 100 / 30 at 20 Hz, routings 1 / 2 / 1, slow
  traces x5 / x6.25); idea 2 k2p32 / k3p32 / b0p32 (32 passes, snapmean from 16); idea 4 diag (lab_04
  s8_diag1_inh03: H 80, diag1, inh 0.29); then joins.
- B (`run_night_b.sh`): idea 3 sp_b0 / sp_b1 / sp_b2 with `wta_screen_spread.py`, then `join_spread.py`.
Idea 3 code: `snnfp/network.py` also sums the squares of the snapmean snapshots and returns
w_std = per-synapse std over the snapshots (same ticks as the mean). Checked before install on 3 test
clips (scratchpad copy vs the old kernel): w and hidden counts byte-identical. Spread is about 10-14% of
the weight (median std / w 0.10-0.14). `wta_screen_spread.py` = wta_screen.py + Sraw saved and sets
spread / mean_spread; `join_spread.py` scores mean, spread, mean+spread of joined runs.
Idea 2 check: `conv_check.py` (16 -> 32 pass change of each clip's matched weights vs the distance to another clip).

### Queue A results (22:39-00:48, all exit 0)

Single networks (weights only, mlp / lda; gap vs input mlp):

| run | routing | tau | rate | passes | mlp | lda | gap |
|---|---|---|---|---|---|---|---|
| t30r20 | 1 | 30 | 20 | 16 | 0.2068 | 0.2620 | +0.030 |
| t40r20 | 1 | 40 | 20 | 16 | 0.2067 ± 0.0069 | 0.2657 | +0.030 |
| t100r20 | 2 | 100 | 20 | 16 | 0.2108 | 0.2917 | +0.026 |
| b0p32 | 0 | 20 | 20 | 32 | 0.2060 | 0.2652 | +0.031 |
| k2p32 | 1 | 40 | 10 | 32 | 0.2123 | 0.2638 | +0.024 |
| k3p32 | 2 | 100 | 5 | 32 | 0.2187 | 0.2844 | +0.018 |
| diag | distance, H 80 | 20 | 20 | 16 | 0.2037 | 0.2408 | +0.033 (= lab_04 s8 exactly) |

Joins (weights only):

| join | mlp | lda |
|---|---|---|
| base b0+b1+b2 (earlier) | 0.1988 | 0.2429 |
| tau_20_40_100r20 b0+t40r20+t100r20 | 0.1991 ± 0.0008 | 0.2512 |
| tau_20_30_100r20 b0+t30r20+t100r20 | 0.2004 ± 0.0048 | 0.2498 |
| tau_20_40r20_b2 b0+t40r20+b2 | 0.1985 ± 0.0029 | 0.2454 |
| multi_p32 b0+k2p32+k3p32 | 0.2037 ± 0.0026 | 0.2435 |
| b0b1_diag b0+b1+diag | **0.1983 ± 0.0006** | **0.2375** |
| b0_diag b0+diag | 0.2003 ± 0.0034 | 0.2402 |

Idea 2, convergence (`conv_check.py`, median per clean clip, 16 -> 32 passes change / distance to another clip):
b0 0.045, k2 0.064, k3 0.103. The slow kernels' clips also lie much closer together (other-clip distance
2.04 / 0.95 / 0.41): their weights differ less between clips.

Reading:
- Idea 1 (taus 30-100 at 20 Hz): every tau ties on mlp alone (0.2067-0.2108) and the join ties base
  (0.1985-0.2004); lda gets WORSE with tau 100 (0.2917 alone, 0.2512 joined). Tau diversity adds nothing.
- Idea 2: 16 passes are near converged for 20 Hz and 10 Hz; k3 (5 Hz) was a little under-trained
  (0.2249 -> 0.2187 with 32 passes) but its join is no better (0.2037). Not converging is not why lab_05 failed.
- Idea 4: distance routing joined with two random routings is the best so far, 0.1983 / 0.2375, lda 0.005
  below base (about one sd), mlp the same. No pass (mlp > 0.196).

### Queue B results (idea 3, mean + spread of the snapshots; 00:48-01:23, all exit 0)

Mean weights reproduce b0/b1/b2 exactly (0.2071 / 0.2085 / 0.2074 mlp). Weights only, mlp / lda:

| | mean | spread alone | mean + spread |
|---|---|---|---|
| sp_b0 | 0.2071 / 0.2631 | 0.2585 / 0.3235 | 0.2140 / 0.2577 |
| sp_b1 | 0.2085 / 0.2633 | 0.2613 / 0.3209 | 0.2159 / 0.2571 |
| sp_b2 | 0.2074 / 0.2648 | 0.2604 / 0.3260 | 0.2142 / 0.2632 |
| trio join | 0.1988 / 0.2429 | 0.2441 / 0.3006 | 0.2057 / 0.2375 |

Reading: the spread alone carries speaker identity, but less than the input rates (0.26 vs 0.236 mlp).
Adding it helps the linear reader a little (trio lda 0.2429 -> 0.2375) and hurts the mlp (0.1988 -> 0.2057,
same in every single run). No pass. The spread is mostly a noisier copy of what the mean already says.

### Queue C results (idea 4 last joins + idea 5 seed swaps; 01:23-01:45, all exit 0)

t40r20s2 (tau 40, 20 Hz, routing 2): mlp 0.2069, lda 0.2702, gap +0.030.

| join | mlp | lda |
|---|---|---|
| b0_t40_diag b0+t40r20+diag | 0.1983 ± 0.0027 | 0.2382 |
| b0_t40_b2_diag (4 networks) | 0.2002 ± 0.0025 | 0.2362 |
| b0b2_diag | 0.1998 ± 0.0016 | 0.2394 |
| b1b2_diag | 0.1972 ± 0.0021 | 0.2360 |
| b0b1_t40s2 | 0.1975 ± 0.0005 | 0.2446 |

Idea 5, is the distance gain luck? Two random routings + distance, three seed pairs: mlp 0.1983 / 0.1998 /
0.1972 (mean 0.1984), lda 0.2375 / 0.2394 / 0.2360 (mean 0.2376). Three random F_sparse24 routings, four
trios (heads.json + lab_04 join_j3_s013/s023/s123): mlp 0.1988 / 0.2008 / 0.2025 / 0.2001 (mean 0.2006),
lda 0.2429 / 0.2446 / 0.2481 / 0.2458 (mean 0.2454). Every distance trio beats every random trio on lda
(by 0.004-0.012); mlp mean 0.002 better. A small gain that holds over seeds, but no pass (mlp > 0.196).
Tau 40 trios (0.1985, 0.1975) vs random: mlp about 0.002 better, lda no better. Small, not a pass.

### Queue D results (idea 4, a third kind: pdiag = distance routing with the input order shuffled; 01:45-02:22)

pdiag (H 80, init=pdiag1 = width 1, shuffle seed 0, inh 0.29, 20 Hz): exc_scale 20.49, hidden 19.99 Hz
(min 6.4, max 39.1), silent 0.2%. Weights mlp **0.2003** ± 0.0022, lda **0.2325**, gap vs input +0.036:
the best single network on the screen so far (F_sparse24 0.2071 / 0.2631, diag 0.2037 / 0.2408). New:
lab_04 tried the shuffle only at width 4 (s8_pdiag4 0.2223 / 0.2925).

| join | mlp | lda |
|---|---|---|
| b0b1_pdiag b0+b1+pdiag | 0.1974 ± 0.0049 [0.1954, 0.1938, 0.2029] | 0.2290 |
| b0_diag_pdiag | 0.1994 ± 0.0007 | 0.2310 |
| b0b1_diag_pdiag (4 networks) | 0.1967 ± 0.0021 | 0.2300 |

No pass on mlp (best 0.1967 > 0.196), but lda is now 0.013 below base. Queue E: idea 5 on pdiag, shuffle
seeds 1 and 2 (`wta_screen.py` init=pdiag<sigma>s<seed>; default seed 0 unchanged).

### Queue E results (idea 5 on pdiag: shuffle seeds 1, 2; 02:23-03:31, all exit 0)

| single (H 80, inh 0.29) | mlp | lda | gap |
|---|---|---|---|
| pdiag (shuffle 0) | 0.2003 | 0.2325 | +0.036 |
| pdiag_s1 | 0.2046 ± 0.0038 | 0.2400 | +0.032 |
| pdiag_s2 | 0.2001 | 0.2405 | +0.036 |

| join | mlp | lda |
|---|---|---|
| pdiag3 pdiag+s1+s2 | 0.1977 ± 0.0025 | 0.2296 |
| b0b1_pdiags1 | 0.1988 ± 0.0013 | 0.2356 |
| b0b1_pdiags2 | 0.1966 ± 0.0011 | 0.2362 |
| b0_pdiag_pdiags1 | 0.2043 ± 0.0020 | 0.2308 |

pdiag holds over shuffles: single mean 0.2017 / 0.2377 vs F_sparse24 0.2071-0.2085 / 0.2631-0.2648.
Two random + one pdiag, three shuffles: mlp 0.1974 / 0.1988 / 0.1966 (mean 0.1976), lda 0.2290 / 0.2356 /
0.2362 vs random trios mean 0.2006 / 0.2454. No join passes mlp <= 0.196 (best 0.1966).
Open question: pdiag differs from F_sparse24 in routing AND size (H 80, inh 0.29). Queue F: control
sp80 = random sparse routing (k 8) at H 80, inh 0.29.

### Queue F result (control for pdiag: random sparse routing at the same size; 03:32-04:04)

sp80 (H 80, inh 0.29, init=sparse k 8 seed 0, 20 Hz): hidden 20.2 Hz (10.1-31.3), silent 0.0%.
Weights mlp **0.1992** ± 0.0014, lda 0.2394, gap +0.037. Join b0+b1+sp80: 0.1970 ± 0.0057 [0.1944, 0.1931,
0.2035] / 0.2421.
Reading: random routing at H 80 / inh 0.29 is as good as pdiag (0.2017 / 0.2377 mean of 3 shuffles), so
the distance pattern is not what helps: the SIZE at the same total inhibition is (80 x 0.29 = 23 per spike
on the rest, F_sparse24 24 x 1.0). lab_04: H 48 at inh 1.0 (double the total) 0.2116 / 0.2457; H 24 at
inh 0.5 0.2039 / 0.2641. More neurons help when total inhibition is held. Queue G: sp80 routing seeds 1, 2 + joins.

### Queue G results (idea 5 on sp80: routing seeds 1, 2; 04:05-05:10, all exit 0)

| single (H 80, inh 0.29, random k 8) | mlp | lda |
|---|---|---|
| sp80 (seed 0) | 0.1992 | 0.2394 |
| sp80_s1 | 0.1993 | 0.2344 |
| sp80_s2 | 0.1995 | 0.2410 |
| join sp80x2 (seeds 0+1) | 0.1985 ± 0.0040 | 0.2344 |
| join sp80x3 (seeds 0+1+2) | 0.2014 ± 0.0039 | 0.2319 |

sp80 is very stable over routings (mlp 0.1992-0.1995), and ONE sp80 network (6,400 numbers) equals the
F_sparse24 three-routing join (5,760 numbers, 0.1988 / 0.2429) on mlp and beats it on lda. Joining sp80s adds
little (mlp flat or worse, lda a little better).

## 2026-11-07 morning — night summary (5 ideas, about 6.5 h of runs, nothing passes)

Pass rule (multi-network join mlp <= 0.196 and lda clearly below 0.2429): no run passes. Best mlp joins
0.1966-0.1974 (two random + pdiag, four networks with diag + pdiag); best lda 0.2290 (b0+b1+pdiag).
1. Taus 30-100 at 20 Hz: tie. Tau diversity adds nothing.
2. 16 passes are converged enough (change 16->32 is 4-10% of the distance to another clip); k3 at 5 Hz a
   little under-trained, but more passes do not rescue the three-kernel join.
3. Spread of the snapshots: identity in it but less than the input rates; mean+spread worse on mlp.
4./5. Other kinds of network join a little better (lda), and the best new single network is the distance
   routing with shuffled inputs (pdiag, 0.2017 / 0.2377 over 3 shuffles). BUT the control sp80 (random
   routing, same size H 80, inh 0.29) is as good or better (0.1993 / 0.2383 over 3 routings): the gain comes
   from 80 neurons with the same total inhibition, not from the routing pattern.
Main lead for the user: network size at fixed total inhibition (H 24 inh 1.0 -> H 80 inh 0.29: single-network
mlp 0.2077 -> 0.1993, lda 0.2637 -> 0.2383). Not tried: H above 80 at fixed total inhibition; sp80 at full scale.

## 2026-11-07 — size push on the screen (`run_size.sh`, heartbeat `results/logs/size_heartbeat.log`)

User: "commit lab 5, then push size further on the screen". Committed 90aa21d. Random sparse routing
(k 8, routing seed 0), total inhibition held at about 23 (inh = 23 / (H - 1)), 20 Hz, 16 passes:
sp120 (inh 0.1933), sp160 (0.1447), sp240 (0.0962). Compare sp80 (inh 0.29): 0.1993 / 0.2383.

| run | H | inh | mlp | lda | weights vs input | min / max Hz | silent |
|---|---|---|---|---|---|---|---|
| F_sparse24 (b0) | 24 | 1.0 | 0.2071 | 0.2631 | +0.029 | | 0 |
| sp80 (seed 0) | 80 | 0.29 | 0.1992 | 0.2394 | +0.037 | 10.3 / 31.1 | 0 |
| sp120 | 120 | 0.1933 | 0.1959 ± 0.0042 | 0.2371 | +0.0405 | 9.5 / 31.5 | 0 |
| sp160 | 160 | 0.1447 | 0.1980 ± 0.0037 | 0.2365 | +0.0385 | 8.7 / 31.9 | 0 |
| sp240 | 240 | 0.0962 | 0.2004 ± 0.0044 | 0.2329 | +0.0360 | 8.3 / 32.4 | 0 |

Reading: mlp is flat from H 80 to 240 (0.1959-0.2004, all inside the reader seed sd of about 0.004); the best,
sp120, is one routing seed and 0.0034 below sp80 = about one sd, so not yet a real gain. lda keeps improving
slowly with size (0.2394 -> 0.2329). Weights-vs-input gap peaks at H 120 (+0.0405) and falls at 240. Cost grows
with H (sp240 about 2 h for training + 20 min for readers, against about 22 min for sp80). sp240 full
(weights + rates) is worse on mlp (0.2030): the MLP struggles with 19,200 inputs on the screen's data.
Size gives most of its gain by H 80-120. Not run: seed repeats of sp120.

## 2026-11-08 — sp120 routing seeds (`run_size_seeds.sh`, heartbeat `results/logs/size_seeds_heartbeat.log`)

User: "ok routing seeds of 120, go". Same settings as sp120, routing seeds 1 and 2.

| run | routing | mlp | lda | weights vs input | min / max Hz | silent |
|---|---|---|---|---|---|---|
| sp120 | 0 | 0.1959 ± 0.0042 | 0.2371 | +0.0405 | 9.5 / 31.5 | 0 |
| sp120_s1 | 1 | 0.1981 ± 0.0022 | 0.2340 | +0.0383 | | 0 |
| sp120_s2 | 2 | 0.1958 ± 0.0052 | 0.2398 | +0.0406 | 9.7 / 31.7 | 0 |
| **mean of 3** | | **0.1966** | **0.2370** | +0.040 | | |
| sp80, 3 routings | 0-2 | 0.1992-0.1995 | | +0.037 | | 0 |

Reading: all three H 120 routings beat all three H 80 routings on mlp (worst H 120 0.1981 < best H 80 0.1992);
mean gain about 0.0027. Small but consistent across routings, so H 120 is a real (modest) gain over H 80. lda
mean 0.2370 vs H 80 about 0.239. Still above the lab-5 pass line (mlp <= 0.196) on average; one network of 120
neurons (0.1966) is slightly better than the lab-4 F_sparse24x3 join (0.1988). Not run: joins of the three sp120.

## 2026-11-08 — joins of the three sp120 routings (`run_join120.sh`, heartbeat `results/logs/join120_heartbeat.log`)

User: "ok join both, go". `join_heads.py`, weights only (stored float16).

| join | dims | mlp (3 seeds) | lda |
|---|---|---|---|
| sp120 alone, mean of 3 routings (screen) | 9,600 | 0.1966 | 0.2370 |
| sp240 (one network, same 240 neurons) | 19,200 | 0.2004 | 0.2329 |
| sp120x2 (routing 0+1) | 19,200 | 0.2008 ± 0.0027 [0.1977, 0.2023, 0.2025] | 0.2323 |
| sp120x3 (routing 0+1+2) | 28,800 | 0.2029 ± 0.0064 [0.2013, 0.1975, 0.2100] | 0.2314 |
| lab 4 F_sparse24x3 | 5,760 | 0.1988 | 0.2429 |

Reading: NO PASS. Joining makes mlp worse (0.1966 -> 0.2008 -> 0.2029) and noisier, while lda improves only a
little (0.2370 -> 0.2323 -> 0.2314). sp120x2 = sp240 on both readers: at 240 neurons it does not matter whether
they are one competing group or two separate ones. Same pattern as sp240 and sp240 full: past about 10,000
numbers per clip the screen's MLP gets worse, so the screen cannot judge bigger fingerprints. Caveat: join
numbers use stored float16 weights (lab 4: 1 head 0.2095 here vs 0.2071 on the screen), so a join of sp120
alone is the exact like-for-like control. Not run.

## 2026-11-08 — full scale for F_sparse120 (routing seed 0): plan

User: "go full scale on the first seed of 1 120 network". Plan: `F120_FULLSCALE.md`. User's order: commit, local code
and smoke, Kaggle smoke push (its timing decides whether shards must be split; user prefers 38 shards in one go),
backend memory option A (memmap training weights).

## 2026-11-08 — F_sparse120: code and local smoke

- `snnfp/variants.py`: `F_sparse120` (F_sparse24 with H 120, inh 0.1933, routing seed 0). `calibration/calibration_F_sparse120.json`
  = F_sparse24's input constants, exc_scale null (computed from vox2 shard01 in the Kaggle smoke, then shipped).
- `ann_backend.py`: `--mmap PATH` keeps the train weights in a memory-mapped .npy instead of RAM (user's option A);
  family F now gets one identity per hidden neuron for any H (H 24 unchanged). `verify_outputs.py`: F_sparse120 shapes.
- Local smoke (vox1 dev_07 as train 240 fp with aug, dev_06 as eval 120 fp): extraction OK, hidden 19.4 Hz, 0 silent,
  2.17 s/fp/worker (about 3x F_sparse24), verify ALL OK. Backend `--smoke --cpu`: RAM and `--mmap` runs give identical
  numbers (EER 0.3999 / 0.3669 both); `--shuffle-weights` with `--mmap` runs.

## 2026-11-08 — F_sparse120 Kaggle smoke; every shard split in two

Kaggle smoke qphulong `snnfp-vox2-s31-k8-f120smoke` v1 (e621357; user: "you are allowed to execute step 3, smoke push"):
COMPLETE in 14 min, vox2 s31, 200 utterances x 2, 0 failed. exc_scale from shard01 22.2837 -> 19.91 Hz. 279 s per 400 fp
(F3 together 182 s: x1.53). Estimated by dataset size (shard01 9.9 h): shards 16 12.1 h, 13 11.6 h, 04 11.3 h, 13 more at
10.3-11.1 h -> over or near the 11.3 h stop. User: keep 16 passes (not 14); "for all shard must split".

- `fullscale.py --split i/n`: every n-th speaker of the shard from the i-th (sorted ids); picks, babble pool and seeds from the
  whole shard first. Output `fp_<v>__<corpus>__<shard>-h<i>of<n>.npz`, meta shard = the shard, meta split = i/n.
  Local check (dev_07, 120 utterances x 2): halves 1/2 + 2/2 = the unsplit file, 240 of 240 rows identical, no speaker in both.
- `verify_outputs.py` split-aware (picks vs local per half: identical). `build_kaggle_notebook.py --split`, `launch.py` row `split`.
- Kaggle allows at most 5 CPU sessions per account (40 slots): 76 halves = two waves of 38, same account/shard assignment as lab 4:
  `kernels/schedule_F120_w1_draft.json` (all h1of2), `..._w2_draft.json` (all h2of2). About 5-6 h per session. Dry-run OK.
- Smoke output downloaded (user's go) to `outputs_smoke_f120/` (not committed): verify ALL OK, 400 fp, hidden 19.38 Hz,
  input 19.73 Hz, silent 0%. `fix_exc.py` -> `calibration/exc_fixed/calibration_F_sparse120.json`, exc_scale 22.283729545607116,
  shipped in every session (no shard01 mount). Dry-run of wave 1 with it: OK.

## 2026-11-08 — disk cleanup (user: "delete the data you see safe-to-delete")

Windows host has only 19 GB free (WSL's df shows the virtual disk, not the host). Deleted 2.2 GB of closed-experiment run files
(scores stay in results/*.json and the DIARYs): lab_03_sound_types/runs sound_types_feats, frames, wta_w1-8,
content_vs_speaker_step1/2, wta_v_bump/nofix/randfix; lab_02/runs step0_lags, B_dly4_hz20; all __pycache__ in lab_0*.
Kept: lab_01/cache/zca20 (shared by every lab), lab_03_sound_types/runs/wta_v_sparse* (lab 4 join), lab_05/runs.

## 2026-11-08 — F_sparse120 wave 1 launched (user: "go wave 1")

`launch.py --together --schedule kernels/schedule_F120_w1.json --versions F_sparse120 --calibration calibration/exc_fixed/calibration_F_sparse120.json`
(code@c4e5046): 38 sessions (every shard's first half) pushed 21:15-21:52, none late, no halt. Log `kernels/launch_F120_w1.log`.
Check at 21:52: all 38 RUNNING, all printing heartbeats. Shard01 h1: 100 speakers, 13,568 of 25,518 utterances, 27,136 fp (about 5.3 h).
Expected done about 02:30-03:45 (shard16 h1 the longest, about 6 h).

## 2026-11-09 — F_sparse120 wave 1 (first halves) downloaded and verified

- `fetch_outputs.py --set F120_w1` (new set, folder suffix `-h1of2`): 38/38 complete, 16.7 GB in `outputs_F120_w1/`
  (log `results/logs/fetch_F120_w1.log`).
- `verify_outputs.py` (with -I): ALL OK, 38 files, 839,214 fingerprints, 3,682 speakers, 0 failed, hidden 19.9-20.6 Hz,
  0% silent, calibration identical in all 38. vox1 picks identical to local dev_01..07 (first-half speakers).
  Log `results/logs/verify_F120_w1.log`.
- Next: user uploads; then delete the local copy (user's OK); wave 2 (second halves) on the user's go.
- User uploaded wave 1 to `qphulong/vox1and2-fingerprints-tripletstdp`: status ready, 38/38 names and byte sizes
  identical to local (16.67 GB). The dataset's current version holds only these 38 (lab 4's F3 files are in older
  versions). Local copies deleted (user's OK).

## 2026-11-09 — F_sparse120 wave 2 (second halves) launched

`launch.py --together --schedule kernels/schedule_F120_w2.json --versions F_sparse120 --calibration
calibration/exc_fixed/calibration_F_sparse120.json`, pushes 09:58-10:35 (log `kernels/launch_F120_w2.log`).
First session (vox2 s01 h2of2, qphulong v108): split 2/2, 100 speakers, 11,950 of 25,518 utterances, 12 chunks,
estimate 4.65 h. Wave 2 must be ADDED to the dataset next to wave 1, not replace it.
- Check of all 38 (10:48): 37 RUNNING with logs. longquanph v54 (vox1 dev_06 h2of2) RUNNING but empty log (log read
  400) -> user stopped it; re-pushed as longquanph v56 at 10:54 (`kernels/schedule_F120_w2_rerun.json`). v56 log OK:
  split 2/2, 100 speakers, 9,522 of 19,022 utterances (first half 9,500), 5 chunks.

## 2026-11-09 — F_sparse120 wave 2 (second halves) downloaded, verified, uploaded

- All 38 wave 2 sessions COMPLETE by 16:12 (v56 replaces the stopped v54 for vox1 dev_06).
- `fetch_outputs.py --set F120_w2` (new set, suffix `-h2of2`; longquanph vox1 06 = v56): 38/38, 16 GB in
  `outputs_F120_w2/` (log `results/logs/fetch_F120_w2.log`; paused once by the user, resumed; one dropped
  connection on shard10, resumed).
- `verify_outputs.py` (with -I): ALL OK, 38 files, 839,659 fingerprints (vox1 58,741 / 625 speakers; vox2 780,918,
  half clean half augmented / 3,056 speakers), hidden 19.9-20.8 Hz, calibration identical, vox1 picks identical to
  local dev_01..07 (second halves). dev_07 h2 is small (2,572 fp, 25 speakers; h1 was 2,307 / 26): small shard,
  not a fault. Log `results/logs/verify_F120_w2.log`.
- npz moved to `outputs_F120_w2_npz/` for upload. User uploaded as a new version of
  `qphulong/vox1and2-fingerprints-tripletstdp` keeping wave 1: status ready, 76 files (38 h1 + 38 h2, every shard
  has both halves, nothing else), all 38 h2 names and byte sizes identical to local; h1 16.67 GB, h2 16.68 GB.

## 2026-11-11 — F_sparse120 backend at full scale: ties lab 4, no clear win

Smoke qphulong v82 (2 epochs, 40k rows): real 0.2431 -> 0.2041, shuffled 0.2692 -> 0.2390, peak RAM 15.9 GB,
54 ms/step on the cached sample. Full runs (user: "full scale, both version, on qphulong account, real vs shuffle, go"):
v83 real, v84 `--shuffle-weights`, 40 epochs asked, `--mmap /tmp/W_train.npy`, code@95df81a, pushed about 03:57 UTC.

| run | best (epoch) | mean ep10-end | final | rank-1 best | epochs done |
|---|---|---|---|---|---|
| **v83 F_sparse120 real** | **0.0965** (20) | 0.0985 (ep10-22) | 0.0965 | 0.672 | 23 / 40 |
| v84 F_sparse120 shuffled | 0.1932 (5) | collapsed ep 11 | 0.2548 | 0.330 | 24 / 40 |
| v78 lab 4 F_sparse24x3 real | 0.0971 (32) | 0.0995 (ep10-39) | 0.0977 | 0.671 | 40 |
| v79 lab 4 shuffled | 0.1909 (5) | collapsed ep 8 | 0.2169 | 0.334 | 40 |

- Weight gap on best: 0.0967 (rule >= 0.094): pass. Real beats 0.0971 best / mean / final on paper.
- But the margin is 0.0006 on best: inside likely backend-seed noise (one seed per arm, unmeasured in lab 4 too).
  Reading: one 120-neuron network TIES three 24-neuron networks joined; not an improvement.
- Not like for like: both runs stopped at the 11.3 h `--stop-at` guard. Full epochs took about 29 min, not the
  5.5 min of the smoke: random reads of the 30 GB train memmap from disk (the smoke sample sat in page cache).
  v83 was still improving slowly (best at ep 20, equal again at ep 22); v78's best came at ep 32.
- v84 collapsed at epoch 11 (train acc 0.43 -> 0.05, EER 0.196 -> 0.27), same pattern as v79: use best gap only.
- Peak RAM 19.2 / 19.3 GB. Leak check NOT run.
- Untried fix if this is ever re-run: train weights in float16 (about 15 GB, fits in RAM, no disk reads).

## 2026-11-12 — lab CLOSED (user's decision), result not positive

User: "close lab5 with a result that is not positive ... lab6 we will try different methods".
- Three kernels with different time scales / rates (the lab's question): screen NO PASS (0.2022 vs 0.1988).
- Night ideas and size push: no screen pass; lead F_sparse120 (one network, H 120, inh 0.29).
- F_sparse120 at full scale: vox1 EER 0.0965 vs lab 4 0.0971, gap 0.097: a tie, not a clear win
  (tiny margin, one seed, runs cut at 23/24 of 40 epochs, no leak check).
- Best full-scale result stays lab 4 F_sparse24x3 0.0971. The useful finding: one wider network carries the same
  weight identity as three joined small ones; widening the network does not add identity beyond that.
- `runs/` (30 screen run files, 1.9 GB, untracked) deleted, user's go ("commit and clean up").
- `outputs_smoke_f120/` (Kaggle extraction smoke output, 7.8 MB, untracked) deleted, user's go; its fixed calibration stays in `calibration/exc_fixed/`.

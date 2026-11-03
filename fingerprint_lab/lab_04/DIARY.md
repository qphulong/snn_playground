# lab_04 — diary

## 2026-10-31 — lab opened (nothing run)

User: "close lab 3, prepare the lab 4 directory, but dont do anything yet, i want a html file to
study the new architecture first". lab_03 closed (closing notes in its DIARY / README). lab_04 =
lab_03 full-scale tools + lab_03_sound_types screen tools (README). `ARCHITECTURE.html`: study guide
for F_sparse24 (pipeline, neuron model, fixed + plastic synapse pair, the real seed-0 routing pattern,
why the routing must be fixed and data-free, per-clip schedule, example plastic weights from the
screen run v_sparse, the reader, old vs new table, lab_03 learning curves, leak check, knob list).

Candidate knobs (proposed 2026-10-31, not decided): k (8), weak (0.05), alpha (0.75), H (24),
inh (1.0), routing seed, STDP scale (x0.25), passes (16/8), vth_jump / tau_vth (0.05 / 2 s),
hidden rate (20 Hz). Yardstick: screen weights-only mlp EER < 0.207 by >= 0.01 before full scale.

## 2026-11-02 — Sweep step 0: reproduction passes

Plan: `SWEEP_PLAN.md`. User: "go step 0". `wta_screen.py` gained `k=` and `weak=` for `init=sparse`, using
`snnfp/fullwta.sparse_start` (same draw as before at k 8, weak 0.05, seeds 0, 1, 2). The first launch crashed
because my `k` clashed with a loop variable in the script; renamed and rerun.

`s0_ref` = the `v_sparse` command in lab_04: stored weights and hidden counts identical to
`lab_03_sound_types/runs/wta_v_sparse.npz`; exc_scale 22.597; every MLP reader seed and LDA score equal
(weights mlp 0.2071, lda 0.2631; input 0.2364 / 0.2952). Log `results/logs/s0_ref.log`.
Time 11.5 min (simulation 7, readers 4.5), so 22 runs take about 4 to 4.5 h. Next: user's go on a group.

## 2026-11-02 — Sweep group A (routing): no win, flat

User: "do step 1 A". 7 runs, each changing one setting from `s0_ref` (0.2071 / 0.2631). Logs `results/logs/s1a_*.log`.
Routing checked from the stored W0: every run has the intended strong count and weak level.
Health fine: hidden means 20.1-20.4 Hz, silent under 0.05%.

| run | strong drive | exc_scale | weights mlp | weights lda | full mlp | common / per-neuron | sess / spk |
|---|---|---|---|---|---|---|---|
| s0_ref | 52% | 22.60 | 0.2071 | 0.2631 | 0.2068 | 66 / 34 | 0.640 / 0.877 |
| s1a_k4 | 38% | 22.60 | 0.2103 | 0.2581 | 0.2115 | 65 / 35 | 0.648 / 0.879 |
| s1a_k12 | 58% | 22.28 | 0.2094 | 0.2629 | 0.2109 | 68 / 32 | 0.633 / 0.875 |
| s1a_k16 | 62% | 22.28 | 0.2111 | 0.2654 | 0.2113 | 69 / 31 | 0.629 / 0.875 |
| s1a_al50 | 34% | 21.97 | 0.2106 | 0.2704 | 0.2117 | 64 / 36 | 0.653 / 0.881 |
| s1a_al90 | 62% | 22.92 | 0.2078 | 0.2632 | 0.2061 | 68 / 32 | 0.630 / 0.876 |
| s1a_wk0 | 75% | 21.67 | 0.2099 | 0.2621 | 0.2088 | 62 / 38 | 0.657 / 0.882 |
| s1a_wk20 | 27% | 21.97 | 0.2064 | 0.2706 | 0.2049 | 73 / 27 | 0.616 / 0.871 |

No win (needs <= 0.197). k16 is "worse" only by the letter of the rule (0.2111 vs 0.211, inside noise).
Reading: inside this range the amount of routing does not move the screen score. wk20 has the smallest per-neuron
share and the best MLP score, so a larger per-neuron share alone does not give a better score (one small example).
weak=0 is safe: zero-start weights learn (mean 0.066; 1.6% still exactly 0).

Correction: the 92% / 5% / 62% in ARCHITECTURE.html section 17 fit each weight on its OWN input's rate only (in-sample,
test clips). `weight_split.py` reproduces them (s0_ref 0.916 / 0.048 / 0.624). With all 80 rates, fitted on train and
scored on test: 96% / 16% / 69%. So rates predict more of the per-neuron part than the page's column suggests.

## 2026-11-02 — Sweep group B (competition): no win, two possible trends

User: "please continue step 1 B". 5 runs. Logs `results/logs/s1b_*.log`. Routing checked from W0. Health fine: hidden
means 19.9-20.3 Hz, silent at most 0.12% (H 64); within-clip spread widens with H and inh (H 64: 7.0-36.4 Hz).

| run | exc_scale | weights mlp (spread) | weights lda | full mlp | full lda | common / per-neuron | sess / spk | total min |
|---|---|---|---|---|---|---|---|---|
| s0_ref (H 24, inh 1) | 22.60 | 0.2071 (0.0023) | 0.2631 | 0.2068 | 0.2465 | 66 / 34 | 0.640 / 0.877 | 11.5 |
| s1b_h16 | 15.93 | 0.2072 (0.0040) | 0.2740 | 0.2076 | 0.2523 | 73 / 27 | 0.613 / 0.870 | 12 |
| s1b_h40 | 34.37 | 0.2060 (0.0011) | 0.2496 | 0.2080 | 0.2348 | 58 / 42 | 0.679 / 0.887 | 18 |
| s1b_h64 | 52.26 | 0.2061 (0.0017) | 0.2435 | 0.2033 | 0.2339 | 50 / 50 | 0.717 / 0.900 | 23.5 |
| s1b_inh05 | 13.66 | 0.2039 (0.0008) | 0.2641 | 0.2032 | 0.2463 | 77 / 23 | 0.594 / 0.865 | 14.5 |
| s1b_inh2 | 38.97 | 0.2139 (0.0014) | 0.2716 | 0.2143 | 0.2472 | 55 / 45 | 0.697 / 0.894 | 14 |

No win (needs <= 0.197). inh 2 is worse. Reading: weaker inhibition may help the MLP a little (0.2139, 0.2071, 0.2039),
and it is the first ordered trend, but inh 0.5 stays a tie. More neurons help LDA (0.274 to 0.2435) and leave the MLP flat.
This is the case flagged in the plan: 5,120 numbers on 3,600 training clips may hold the MLP back, so a tie at H 64 does
not rule it out. LDA also reads only 200 PCA components at every H. Still above co-activation's LDA 0.2137.
Per-neuron share again does not track the MLP score: inh 0.5 has the smallest share (23%) and the best MLP score.

## 2026-11-03 — Sweep groups C, E, D: step 1 ends with no win in 22 runs

User: "you are allow to complete all step cause i leave the machine afk all night". 10 runs, 22:03 to 00:09, one at a time.
Logs `results/logs/s1[cde]_*.log`. Health fine: rates on target, silent at most 0.39% (j0).

| run | exc_scale | weights mlp (spread) | weights lda | full mlp | hidden range Hz | common / per-neuron | sess / spk |
|---|---|---|---|---|---|---|---|
| s0_ref | 22.60 | 0.2071 (0.0023) | 0.2631 | 0.2068 | 11.7-29.6 | 66 / 34 | 0.640 / 0.877 |
| s1c_lr10 | 22.60 | 0.2069 (0.0025) | 0.2635 | 0.2064 | 11.6-29.5 | 66 / 34 | 0.643 / 0.877 |
| s1c_lr50 | 22.60 | 0.2075 (0.0055) | 0.2654 | 0.2076 | 11.6-30.0 | 67 / 33 | 0.638 / 0.877 |
| s1c_p8 | 22.60 | 0.2084 (0.0016) | 0.2627 | 0.2052 | 11.6-29.6 | 66 / 34 | 0.642 / 0.877 |
| s1c_p32 | 22.60 | 0.2060 (0.0009) | 0.2652 | 0.2074 | 11.7-29.6 | 66 / 34 | 0.640 / 0.877 |
| s1e_j0 | 18.07 | 0.2197 (0.0038) | 0.2830 | 0.2276 | 4.9-49.6 | 46 / 54 | 0.740 / 0.909 |
| s1e_j10 | 25.63 | 0.2047 (0.0018) | 0.2648 | 0.2063 | 13.7-27.0 | 73 / 27 | 0.615 / 0.870 |
| s1e_t500 | 20.21 | 0.2121 (0.0020) | 0.2621 | 0.2102 | 8.6-34.7 | 59 / 41 | 0.670 / 0.886 |
| s1e_t5000 | 23.90 | 0.2089 (0.0029) | 0.2654 | 0.2067 | 12.9-28.0 | 69 / 31 | 0.634 / 0.875 |
| s1d_hz10 | 9.91 | 0.2128 (0.0025) | 0.2658 | 0.2176 | 4.6-16.6 | 52 / 48 | 0.703 / 0.895 |
| s1d_hz30 | 37.37 | 0.2054 (0.0017) | 0.2648 | 0.2042 | 19.8-41.3 | 76 / 24 | 0.602 / 0.867 |

Result: no win (needs <= 0.197), none in the lean band (<= 0.203). Best of 22: s1b_inh05 0.2039, gain 0.0032. Step 2 skipped by its
rule; step 3 not needed. Not run: inh 0.25 (edge rule, needs a go).

Learning rate x0.1 to x0.5 and 8 to 32 passes do nothing: weights differ from s0_ref by 5-9% but the clip-to-clip change has the same
size (ratio 0.99-1.00) and the same distances. This fits "the fingerprint has converged" and removes the idea on the page that the
lower learning rate may have helped through memory length (at least over x0.1 to x0.5 on the screen).

Pattern across runs, after the fact, runs not independent, measures correlated with each other (Spearman with weights mlp EER, 18 runs
at H 24 and 20 Hz): rate unevenness between neurons +0.64, same-session distance +0.71, per-neuron share +0.70. So runs where neurons
share work more evenly and differ less per neuron score better, the opposite of my earlier suspicion that the per-neuron part holds
the gain. It does not prove that part carries no identity. H 40 and H 64 break the unevenness pattern (wide range, score still 0.206).
Next: the user decides.

## 2026-11-03 — User's idea: 80 hidden, fixed synapse falls with index distance (s4_diag): no win

User: "80 input neuron, 80 hidden neuron, keep the 2 sysnpase 1 fix 1 plastic idea, but this time, the fix synapse of neuron index a -
neuron index b grow weaker as the distance growth"; distance option A (|a - b| in index). `wta_screen.py` init=diag<sigma>: Gaussian, no
floor, no wrap; plastic start = same pattern. Otherwise F_sparse24 (alpha 0.75, inh 1, 20 Hz). Each run 26 min. Logs `results/logs/s4_*.log`.

| run | sigma | exc_scale | weights mlp (spread) | weights lda | full mlp | hidden range Hz | silent | common / per-neuron | sess / spk | verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| s0_ref (24, sparse) | - | 22.60 | 0.2071 (0.0023) | 0.2631 | 0.2068 | 11.7-29.6 | 0.01% | 66 / 34 | 0.640 / 0.877 | |
| s4_diag1 | 1 | 54.50 | 0.2105 (0.0043) | 0.2473 | 0.2101 | 1.1-49.3 | 1.63% | 32 / 68 | 0.749 / 0.916 | fails health (> 1% silent), does not count |
| s4_diag4 | 4 | 59.27 | 0.2337 (0.0027) | 0.3067 | 0.2301 | 5.2-33.7 | 0.60% | 41 / 59 | 0.734 / 0.912 | worse |
| s4_diag12 | 12 | 55.27 | 0.2379 (0.0019) | 0.3400 | 0.2369 | 7.3-31.1 | 0.70% | 56 / 44 | 0.708 / 0.904 | worse |

Narrower is much better. Width 4 and 12 are no better than input rates (0.2364). Width 1 is the only one near F_sparse24; its LDA is behind
co-activation's 0.2137. Silence is per clip: no neuron has a mean rate under 1 Hz (width 1 means 9 to 25 Hz), so the first neurons run low
but edge neurons alone do not explain it. Not checked further.
Confound: inhibition strength stayed 1, so total inhibition per neuron is 79 x 20 = 1,580/s vs 460/s at H 24. Same-total test: inh about 0.3
(proposed, needs a go). 6,400 numbers on 3,600 training clips may also hold the MLP back.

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

## 2026-11-03 — User's idea: a second kernel. Version A, two heads: lean, best so far, not a win

User: "what if we add another kernal, that makes total of 48 hidden". As stated (all inhibit all, same k) that is H 48, already bracketed
by H 40 and 64. Version A chosen: two groups of 24, inhibition only inside each group = two separate networks. `two_heads.py` joins the
stored lab_03 screen weights of routing seeds 0 and 1 (48 neurons, 3,840 numbers). No new simulation. Both runs have identical input spikes.

| set | weights mlp (reader seeds) | lda |
|---|---|---|
| seed 0 alone, this code | 0.2101 (0.2104, 0.2085, 0.2115) | 0.2631 |
| seed 1 alone, this code | 0.2098 (0.2066, 0.2102, 0.2127) | 0.2635 |
| **two heads** | **0.2018** (0.2023, 0.2035, 0.1996) | **0.2471** |
| two heads + input and hidden rates | 0.2049 | 0.2369 |

Check: LDA reproduces exactly, MLP does not: stored `v_sparse` is 0.2071. Stored weights are float16, the original run read full precision.
Same float16 data and seed repeat exactly (0.2104 twice), so it is not random; a tiny change in the input moves this MLP's result by 0.002-0.003.
So MLP differences under about 0.003 mean nothing. This applies to comparisons across the sweep too.

Verdict by the plan's rule: lean (0.197 to 0.203), the only lean result so far. Gain 0.005 against stored 0.2071, 0.008 against the same-code
single heads. LDA gain 0.016. H 40 / H 64 got LDA 0.2496 / 0.2435 and MLP 0.206, so two heads match them on LDA and may beat them on MLP, by about
the noise floor. Reading: a second independent view adds a little. Not shown: that removing competition between the groups is what helps.
Next: the user decides.

## 2026-11-03 — 3 and 4 heads: gain levels off at 3, still lean

User: "try 4 head". Seed 3 was not stored, so `s5_seed3` simulated it (F_sparse24, init=sparse3; healthy, screen 0.2093 / 0.2652). `heads.py`
joins seeds 0-3 on float16 weights, same code as `two_heads.py`. Logs `results/logs/s5_seed3.log`, `results/logs/heads.log`.

| heads | numbers | weights mlp (reader seeds) | lda | sess / spk |
|---|---|---|---|---|
| 1 (seeds 0, 1, 3) | 1,920 | 0.2101, 0.2098, 0.2087 | 0.2631, 0.2635, 0.2652 | 0.640 / 0.877 |
| 2 | 3,840 | 0.2018 (0.2023, 0.2035, 0.1996) | 0.2471 | 0.640 / 0.877 |
| 3 | 5,760 | **0.1988** (0.2033, 0.1962, 0.1969) | **0.2429** | 0.640 / 0.877 |
| 4 | 7,680 | 0.1996 (0.2018, 0.1979, 0.1992) | 0.2429 | 0.639 / 0.876 |

Verdict by the plan's rule: 3 heads is lean (needs <= 0.197). Not bending the line: the line was fixed against the stored 0.2071; against same-code
single heads (mean 0.2095) the gain is 0.0107. Both readers level off at 3. But LDA reads only 200 PCA components and the MLP has 3,600 training
clips, so this flattening can come from the readers and not the fingerprint. Raw distances do not change with heads, so the session problem is
not reduced. H 64 with competition: 0.2061 / 0.2435 (full-precision scoring, so comparison with heads is only good to about 0.003).
Next: the user decides.

## 2026-11-03 — Exploration after the heads; F_sparse24x3 prepared for full scale (nothing pushed)

User: "try B and C, you are freely to explore". All scored on the screen, weights only. B and C via `wta_screen.py` (full-precision scoring), joins via
`join_heads.py` (float16). Logs `results/logs/s6_*`, `s7_*`, `join.log`.

| run | weights mlp | lda | verdict |
|---|---|---|---|
| B: `s6_mix4_16` 24 k4 + 24 k16, all inhibit | 0.2051 | 0.2479 | tie |
| C: `s6_h48` 48 k8, all inhibit (reader spread 0.0073) | 0.2116 | 0.2457 | worse, within its noise |
| `j3_kmix` s0_ref + k4 + k16, all routing seed 0 | 0.2041 | 0.2500 | tie |
| `j3_dyn` inh 0.5 + jump 0.1 + 30 Hz, same routing | 0.2056 | 0.2629 | tie: no LDA gain, so heads need different routing |
| `s7_best` one network, those three settings | 0.2108 | 0.2762 | tie: settings do not add up |
| `j3_inh05` three heads inh 0.5, seeds 0, 1, 2 | 0.1973 | 0.2494 | lean, not clearly better than inh 1 |
| Other trios at inh 1: s123, s013, s023 | 0.2001, 0.2008, 0.2025 | 0.2458, 0.2446, 0.2481 | lean or just above: s012 (0.1988 / 0.2429) is a little lucky |

User: "ok prepare everything local and stop before the smoke launch", then "no, i want re-extract all, fresh". Plan and details: `F3_FULLSCALE.md`.
Code: `F_sparse24_s1/s2`, `ann_backend.py --join`, several shipped calibrations in the builders, `fix_exc.py`, verify knows the new versions.
Local checks (vox1 dev_06 / dev_07 standing in, scratchpad): extraction of 3 seeds 120 + 120 rows verify ALL OK, 0% silent; labels and input counts identical across
seeds; join gives W (4, 20, 72), each block exactly its network's weights, wrong rows refused; shuffle takes all 3 networks from the same other row and keeps rates; plain 24-token
path unchanged. Backend runs with --join, --join --shuffle-weights and plain. Those EER values mean nothing (tiny data, 2 speakers). Input-rate diff 0.0005 is float16 rounding.
Notebooks built, not pushed: smoke `kernels/qphulong__snnfp-vox2-s31-k8-f3smoke`, schedule dry-run OK. Seed 0 confirmed still on the dataset (38 files) but not used.

## 2026-11-03 — F_sparse24x3 Kaggle smoke passed

User: "commit on main and launch smoke" (86f61af). qphulong `snnfp-vox2-s31-k8-f3smoke` v1, vox2 s31, 200 utterances x 2, 3 seeds: COMPLETE in 15 min; download (user's go) in `outputs_smoke_f3/`.
verify ALL OK, 0 failed, 0% silent. Hidden 19.37 / 19.23 / 19.51 Hz, input 19.73 Hz. Labels and input counts identical across seeds; in_gain identical. exc_scale: seed 0 shipped 21.669572316239066,
seed 1 21.368870661442717, seed 2 21.669572316239066 (computed on Kaggle), written to `calibration/exc_fixed/` by `fix_exc.py`. Wall about 100-117 s per 400 fp, as lab_03.
Wave notebooks dry-run with shipped values: no shard01 mount. Next: user's go on wave 1.

## 2026-11-03 — One extraction wave: networks run together on one input

User: "can we merge into 1 launch wave only ... they only need input from input group". Timed locally: load + augment 0.16 s, features + current 0.44 s, network 0.32 s per fingerprint
(another job running, clips mean 4.9 s), so 3 networks cost about 1.7 x one. `fullscale.py --version a,b,c`: clip encoded once, then each network's `fingerprint` runs on the same currents,
one npz per version. No kernel change. Builders: `--together`. Checks: all arrays identical to the separate runs, 3 seeds on dev_06 (with aug) and dev_07, also after stopping and resuming from
parts; single-version run identical too; verify ALL OK. Built, not pushed: `kernels/qphulong__snnfp-vox2-s31-k8-f3tog`.

Screen, last local batch: `s8_pdiag4` (shuffled width 4) weights mlp 0.2223 lda 0.2925, against width 4 0.2337 / 0.3067: partway, so mixing across bands helps and near-duplicates still cost.

## 2026-11-03 — Second Kaggle smoke identical to the first; width 1 with fair inhibition ties 3 heads

qphulong `snnfp-vox2-s31-k8-f3tog` v1 (705591e, networks together, same 200 utterances x 2, shipped exc_scale): COMPLETE in 5 min, 182 s per 400 fp (first smoke 100-117 s per seed, factor 1.6-1.8, largest
shard about 7-8 h). All arrays identical to the first smoke for all 3 seeds; verify ALL OK. Download in `outputs_smoke_f3tog/`.

`s8_diag1_inh03` (user's distance idea, H 80, sigma 1, inh 0.29 = same total inhibition as F_sparse24): exc_scale 20.78, weights mlp 0.2037, lda 0.2408, full mlp 0.2048, full lda 0.2354; hidden 3.0-39.9 Hz, silent 0.4%,
passes health. Width 1 at inh 1 was 0.2105 / 0.2473 with 1.63% silent. A tie by the rule, about level with 3 heads (typical 0.2005 / 0.245) and the best LDA of any STDP design so far, still behind co-activation's 0.2137. One run only.
So "narrower is much better" in the s4_diag entry was partly the extra inhibition.

## 2026-11-05 — F_sparse24x3 at full scale: beats F_sparse24 on all three numbers; leak check still open

Extraction: 38 sessions, 114 files, verify ALL OK. Backend qphulong v78 (real), v79 (shuffled), settings = v75/v76, code@1de21c6.
Peak RAM 21.2 GB, about 2.9 h each.

| run | best (epoch) | mean ep10-39 | final | rank-1 best |
|---|---|---|---|---|
| **v78 real, 3 networks joined** | **0.0971** (32) | **0.0995** | **0.0977** | 0.671 |
| v79 shuffled, 3 networks | 0.1909 (5) | 0.2526 | 0.2169 | 0.334 |
| v75 real, 1 network | 0.1088 (32) | 0.1115 | 0.1098 | 0.608 |
| v76 shuffled, 1 network | 0.1906 (5) | 0.1983 | 0.2032 | 0.334 |

- Weight gap on best: 0.0938 (rule: at least 0.082).
- v79 collapsed at epoch 8 (train acc 0.39 to 0.02, EER 0.197 to 0.326) and only part recovered; v76 did not. Cause unknown.
  Its mean and final are therefore not a fair control: use the best gap only. Its best equals v76's, at the same epoch.
- One backend seed per arm; backend seed noise at full scale is not measured.
- Not yet a full win: `leak_check.py` must be extended to the joined fingerprint and run.

## 2026-11-05 — F_sparse24x3 leak check clean: full-scale win

`leak_check.py --join` (local, CPU; reproduces Kaggle: 0.0971 / 0.1909). Data: the 21 vox1 files in `leak_data/` and v78/v79 best checkpoints.
- A. Shard decoding on held-out speakers (majority chance 0.163): input rates 0.169, hidden rates 0.168, **weights 0.165**, input+hidden 0.164,
  v78 embedding 0.165, v79 embedding 0.172.
- B. Re-scoring:

| impostors | v78 real | v79 shuffled |
|---|---|---|
| all | 0.0971 | 0.1909 |
| same shard only | 0.0982 | 0.1932 |
| cross shard only | 0.0969 | 0.1905 |

  Same-shard costs +0.001 in real and +0.002 in shuffled, about as in lab 3. Per shard v78: 0.100 / 0.100 / 0.094 / 0.108 / 0.095 / 0.093 / 0.096 (dev_04 hardest in both arms).
- Verdict: the 0.0971 is voice, not machine. All full-scale win conditions met. One backend seed per arm, so seed noise stays unmeasured.

## 2026-11-05 — lab CLOSED (user's decision)

Result: F_sparse24x3 vox1 EER 0.0971 / 0.0995 / 0.0977, rank-1 0.671 (F_sparse24 0.1088 / 0.1115 / 0.1098, 0.608), shuffled best 0.1909, gap 0.094,
leak check clean. Screen sweep of 22 settings: no win. Not tried at full scale: distance routing (width 1, inh 0.29), which tied on the screen.
ARCHITECTURE.html section 17 corrected (all-80-rate column, per-neuron and memory-length readings). `runs/` and `leak_data/` deleted, user's go.

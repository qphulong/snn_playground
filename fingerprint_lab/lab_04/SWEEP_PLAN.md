# lab_04 sweep plan: find a better F_sparse24 configuration

Status: CLOSED 2026-11-05. Step 1 finished 2026-11-03 with **no win**, so steps 2 and 3 did not run. See the progress log.
The lab ended with F_sparse24x3 (three routing seeds joined), which won at full scale: `F3_FULLSCALE.md`.
Results go in the status tables here and in `DIARY.md`, so the work can stop and resume between groups.

## Goal

STDP compresses a clip's input spikes into a fixed fingerprint. It cannot create information. The goal
is to find settings that keep more of the speaker information from the spikes in that fingerprint.

## Reference: the current configuration (F_sparse24)

Screen command (the lab_03 run `v_sparse`):

```
python wta_screen.py NAME 24 1 20 init=sparse alpha=0.75 lr=0.25 tau_vth=2000 vth_jump=0.05 n_epochs=16 snap_from=8
```

| Score | Value |
|---|---|
| Screen, weights only, small MLP, 3 reader seeds (the yardstick) | 0.2071 (spread 0.0023) |
| Same, routing seeds 1 and 2 | 0.2085, 0.2074 |
| Screen, weights only, LDA | 0.2631 |
| Screen, input rates: MLP / LDA | 0.2364 / 0.2952 |
| Screen, input rates + co-activation, no STDP: MLP / LDA | 0.2296 / 0.2137 |
| Full scale, weights + rates, attention reader (best / mean / final) | 0.1088 / 0.1115 / 0.1098 |
| Full scale, shuffled weights (best) | 0.1906 |
| ECAPA on the input | 0.036 |

Screen data: 3,600 training clips and 1,600 clean test clips. Full scale and screen numbers cannot be
compared with each other.

## Protocol

**Method.** Change one setting at a time from F_sparse24, one group at a time. Then combine the winners.
I propose this over a full grid or an automatic search because:

- A run takes about 11.5 minutes on this machine, so a full grid is not affordable.
- Each result can be explained: only one thing changed. That is what the paper needs.
- The groups can be run separately, stopped and resumed.

The risk is missing a pair of settings that only work together. Step 2 covers the likely pairs.

**Every run:**

- Runs one at a time, because each run uses all 4 cores.
- Has its hidden rate recalibrated to the target by `exc_scale` (the script does this).
- Keeps everything else at F_sparse24: routing seed 0, input layer, clips, split and readers.
- Is checked after it finishes: calibrated rate at the target, under 1% silent neurons, no crash.
  A run that fails this is reported and does not count, even if its score looks good.

**Rules, fixed now so that they are not bent by the results:**

| Result (weights-only MLP, mean of 3 reader seeds) | Meaning |
|---|---|
| 0.197 or lower | **Win**: improves by at least 0.01. Goes to step 2 |
| 0.197 to 0.203 | Lean: recorded, not a win. May be used in step 2 only if the user decides |
| 0.203 to 0.211 | Tie: no effect we can trust |
| Above 0.211 | Worse: recorded. It shows the direction not to go |

0.01 is about four times the reader seed spread (0.0023) and seven times the routing seed spread (0.0014).

**Also reported for every run, never used to pick a winner:**

- LDA score on weights, and scores for input, rates and full.
- Hidden rate range and distance table (session, speaker, stranger).
- Common vs per-neuron split, and how much each is explained by input rates: `weight_split.py`, on the stored
  weights, with no new simulation.

**Edge rule.** If the best value in a range is at its end, one further value may be proposed. It needs a go.

**Stopping.** The user decides after each group whether to continue, change the plan or stop. If no setting
wins across all groups, that is reported as the result. Changing the design is the user's decision.

## Step 0: before the groups

- [x] **Code edit.** `wta_screen.py` accepts most settings as command-line options, but `k` and `weak` are
      not among them. Add `k=` and `weak=` for `init=sparse`, using `snnfp/fullwta.sparse_start`.
- [x] **Reproduce and time.** Run the reference command as `s0_ref`. It must give the same result as
      `v_sparse` (0.2071). It checks the edit and the lab_04 copy, and gives the real run time.

Result (2026-11-02): `s0_ref` reproduces `v_sparse` exactly: stored weights and hidden counts identical, all
scores equal, weights MLP 0.2071. Time 11.5 minutes: simulation 7 minutes, readers 4.5 minutes.

Time for all 22 runs: about 4 to 4.5 hours at this rate. Runs with more neurons or passes take longer.

## Step 1: the five groups

Commands show only what differs from the reference. Results go in `results/wta_screen_<name>.json` and
`runs/wta_<name>.npz` (about 27 MB per run at 24 neurons).

### Group A: routing (7 runs)

Sets how many strong routes each neuron has and how much drive goes through them. Fixed drive on strong
routes = alpha x k / (k + (80 - k) x weak). `k` 16 and `alpha` 0.9 give about the same share, with different
numbers of routes.

| Run | Change | Fixed drive on strong routes | Status | Weights MLP | Weights LDA | Verdict |
|---|---|---|---|---|---|---|
| `s1a_k4` | `k=4` | 38% | done | 0.2103 | 0.2581 | Tie |
| `s1a_k12` | `k=12` | 58% | done | 0.2094 | 0.2629 | Tie |
| `s1a_k16` | `k=16` | 62% | done | 0.2111 | 0.2654 | Worse (by 0.0001 over the line, within noise) |
| `s1a_al50` | `alpha=0.5` | 34% | done | 0.2106 | 0.2704 | Tie |
| `s1a_al90` | `alpha=0.9` | 62% | done | 0.2078 | 0.2632 | Tie |
| `s1a_wk0` | `weak=0` | 75% | done | 0.2099 | 0.2621 | Tie |
| `s1a_wk20` | `weak=0.2` | 27% | done | 0.2064 | 0.2706 | Tie |

Reference: 8 routes, 52%.

**Group A result (2026-11-02): no win.** All 7 passed the health check and used the intended routing. The range is
flat: 0.2064 to 0.2111 while fixed drive on strong routes runs from 27% to 75%. Per-neuron share runs from 27% to 37.5%.
Watch: with `weak=0` the plastic start on non-route inputs is also 0. Check that those weights still learn.

### Group B: competition (5 runs)

| Run | Change | Status | Weights MLP | Weights LDA | Verdict |
|---|---|---|---|---|---|
| `s1b_h16` | H = 16 | done | 0.2072 | 0.2740 | Tie |
| `s1b_h40` | H = 40 | done | 0.2060 | 0.2496 | Tie |
| `s1b_h64` | H = 64 | done | 0.2061 | 0.2435 | Tie |
| `s1b_inh05` | inh = 0.5 | done | 0.2039 | 0.2641 | Tie |
| `s1b_inh2` | inh = 2 | done | 0.2139 | 0.2716 | Worse |

Watch: `H` also changes the fingerprint size (1,280 to 5,120 numbers), and the MLP has only 3,600 training
clips. A large `H` may look worse on the screen because the reader overfits, not because the fingerprint
is worse. Neuron count was tested before only with the older learned start. Changing `H` or `inh` moves
`exc_scale` a lot, so record it.

**Group B result (2026-11-02): no win.** All 5 passed the health check and used the intended routing. Possible trends,
not wins: weaker inhibition scores better on the MLP (inh 0.5 0.2039, inh 2 0.2139); more neurons score better on LDA
(0.2740, 0.2631, 0.2496, 0.2435 for 16, 24, 40, 64) while the MLP stays flat.

### Group C: weight memory (4 runs)

| Run | Change | Weight memory | Status | Weights MLP | Weights LDA | Verdict |
|---|---|---|---|---|---|---|
| `s1c_lr10` | `lr=0.1` | about 6.7 s | done | 0.2069 | 0.2635 | Tie |
| `s1c_lr50` | `lr=0.5` | about 1.35 s | done | 0.2075 | 0.2654 | Tie |
| `s1c_p8` | `n_epochs=8 snap_from=4` | 2.7 s | done | 0.2084 | 0.2627 | Tie |
| `s1c_p32` | `n_epochs=32 snap_from=16` | 2.7 s | done | 0.2060 | 0.2652 | Tie |

Passes keep the rule of averaging the last half. Reference: about 2.7 s, 16 passes.

### Group D: activity (2 runs)

| Run | Change | Status | Weights MLP | Weights LDA | Verdict |
|---|---|---|---|---|---|
| `s1d_hz10` | target = 10 Hz | done | 0.2128 | 0.2658 | Worse |
| `s1d_hz30` | target = 30 Hz | done | 0.2054 | 0.2648 | Tie |

Watch: more spikes also means faster learning, so this is mixed with weight memory. Read it with group C.
Input stays at 20 Hz.

### Group E: threshold tiredness (4 runs)

| Run | Change | Status | Weights MLP | Weights LDA | Verdict |
|---|---|---|---|---|---|
| `s1e_j0` | `vth_jump=0` | done | 0.2197 | 0.2830 | Worse |
| `s1e_j10` | `vth_jump=0.1` | done | 0.2047 | 0.2648 | Tie |
| `s1e_t500` | `tau_vth=500` | done | 0.2121 | 0.2621 | Worse |
| `s1e_t5000` | `tau_vth=5000` | done | 0.2089 | 0.2654 | Tie |

Watch: check the spread of neuron rates and silent neurons, because this setting shares work between neurons.

Suggested order: A, C, B, E, D. Routing and memory are the settings we understand best, and C helps read D.
The groups do not depend on each other, so the user can choose any order.

**Step 1 result (2026-11-03): no win in 22 runs.** Best 0.2039 (`s1b_inh05`), range 0.2039 to 0.2197. No run reached the lean
band either. All passed the health check. Groups C, D and E add: learning rate and passes do nothing; no tiredness, short tiredness
and 10 Hz are worse.

## Step 2: combine the winners (at most 8 runs)

Test every combination of up to 3 winners, using the best value of each. Pick them from the results, and
treat `k` with `alpha`, and `lr` with hidden rate, as related. The bar is the same: 0.197 or lower.
Then confirm the best with routing seeds 1 and 2. All three seeds must win.

No winners from step 1 means no step 2.

## Step 3: full scale (only for a confirmed winner)

Kaggle, with all push, launch and download steps approved by the user, following `FULLSCALE_PROTOCOL.md`:
extraction, the backend with real and shuffled weights, then the leak check. A new configuration needs its
own hidden-rate calibration at full scale.

To count as better than F_sparse24, all of these must hold:

- Real beats 0.109, on best **and** on mean and final, because the best epoch is picked on vox1.
- The gap between shuffled and real is at least 0.082.
- The leak check is clean.

The screen and step 2 reuse the same test clips, so vox1 at full scale is the first independent test.

## Limits

- The screen reads weights alone with a small reader and little data. A setting can win there and not help
  at full scale, or the reverse.
- Testing 22 settings makes one lucky score more likely. Seed confirmation and the full-scale test guard
  against this.
- Tuning may close only part of the gap to 0.036. The rest may come from the fixed fingerprint design.

## Not in this sweep

- `wmax` and the plastic start: probably no effect.
- `mode="continuous"` and the follow-up questions in `ARCHITECTURE.html` section 22 (which sounds each
  neuron fires for, whether clip start teaches more, the full-scale `--features rates` control):
  each needs its own go.

## Progress log

| Date | Step | Result | Decision |
|---|---|---|---|
| 2026-11-02 | Plan written | Nothing run | User's go on step 0 |
| 2026-11-02 | Step 0 | Exact reproduction, 11.5 minutes per run | User's go on group A |
| 2026-11-02 | Group A | No win, range flat (0.2064 to 0.2111) | User's go on group B |
| 2026-11-02 | Group B | No win; inh and neuron-count trends noted | User: complete all steps, machine on overnight |
| 2026-11-03 | Groups C, E, D | No win in 10 more runs; 22 of 22 done | Step 2 skipped by its rule, step 3 not needed |
| 2026-11-03 | After step 1 | Sweep around F_sparse24 gave no winner | User's idea: 80 hidden, fixed part by index distance |
| 2026-11-03 | `s4_diag` (outside the sweep) | No win: width 1 fails health, widths 4 and 12 worse. See `DIARY.md` | User's idea: a second kernel, version A chosen |
| 2026-11-03 | Two heads (outside the sweep) | Lean: 0.2018, LDA 0.2471 | User: try 4 heads |
| 2026-11-03 | 3 and 4 heads | Lean: 3 heads 0.1988, 4 heads 0.1996, LDA 0.2429 both. Levels off at 3 | User: test 3 heads at full scale, fresh |
| 2026-11-03 | Full-scale preparation | Local work done, see `F3_FULLSCALE.md` | Waiting for the user's go on the Kaggle smoke |

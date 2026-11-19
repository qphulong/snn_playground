# lab_07

Opened 2026-11-14 by the user, after lab_06 closed positive (F_sparse24x3 on 15 s windows, full-scale vox1 EER 0.0721,
shuffled weights 0.1608). First question: does the STDP trio beat a no-learning statistic of its own input (rates +
zero-lag co-activation, C0) — the control a reviewer will ask for — before any further EER work.

## Contents

- Code = lab_06 @ a4b3417 (screen tools, full-scale tools, `snnfp/`, `calibration/`, `ARCHITECTURE.html`,
  `FULLSCALE_PROTOCOL.md`, `JOINED_FULLSCALE.md`). `kernels/`, `results/logs`, lab_06's run scripts, plan files and
  `outputs_smoke_w3/` were not copied.
- `results/baseline_lab06/`: trio joins on 5 s (`join_base.json`, 0.1988 / 0.2429) and 15 s (`join_join15.json`,
  0.1481 / 0.1529), and the six single-network screen jsons behind them.
- `runs/` (gitignored): copies of lab_06's stored screen runs `wta_b{0,1,2}.npz` (5 s) and `wta_J15_s{0,1,2}.npz` (15 s).
- `results/split.json` (the screen split), `cache` -> `../lab_01/cache` (5 s clips).

## lab_07 code

- New: `c0_control.py` (experiment 1: C0 vs the trio on the screen, both clip lengths).
- New: `snnfp/einet.py` (one kernel for B and C: per-neuron tau_h / vth_rest, recurrent E/I synapses with a fixed and a
  plastic part; `from_fullwta` rebuilds F_sparse24 exactly), `test_einet.py` (the bit-for-bit check),
  `ei_screen.py` (calibrate + probe + screen one B or C network), `run_B.sh`, `run_C.sh` (the overnight batches).
- STDP-rule options (night 2026-11-17/18, champion bit-exact by default): `snnfp/network.py` per-synapse bounds,
  exponent `mu`, `norm_fixed` 2 (zero-sum) / 3 (none); `snnfp/fullwta.py` anchor mode `dev` / `dev_mean`;
  `wta_screen.py` options `dev`, `dev_mean`, `mu`, `mu_bal`, `ratio`; `run_night.sh` (resumable queue of arms,
  queue files `results/logs/night_phase*.txt`).

## Status

Open. Experiment 1 (C0 control) stopped after the 5 s part: outside the paper's claim. Experiments B (random per-neuron
tau_h) and C (recurrent E/I network) screened overnight 2026-11-16/17: both fail (B_tau trio 0.1990 / 0.2492 = base; C_s0 0.2390 / 0.2969, worse than the input rates). Night 2026-11-17/18: the 4 agreed STDP-rule ideas
(anchor ± deviation, timing window, P/D balance, mu), 21 singles + 4 trios: no pass; best trio NR10 (A2−/A2+ 1.0) 0.1979 /
0.2429 = a tie with the champion; every anchor arm is worse than the input rates. 2026-11-19 data side + designed routing
(`design_routes.py`, pass_order perm3/rot/crop, cache_j6x8000 = 30 s sessions): reordering = no change, crop 60% worse,
designed routing ties random (x3/x5/x8 on 5 s; trio on 30 s); 30 s sessions win: single 0.1422 / 0.1539 vs 15 s 0.1560 /
0.1762, trio joinL30 0.1385 / 0.1367 vs J15 trio 0.1481 / 0.1529 (lda passes, mlp −0.0096). Next: the user's call.

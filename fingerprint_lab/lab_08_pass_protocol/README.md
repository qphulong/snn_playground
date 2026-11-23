# lab_08_pass_protocol

Opened 2026-11-23 by the user ("when this is done, i want you to auto open a lab 8 protocol screening"), after
lab_08_cut_shuffle phase 2 (CS16 trio, no pass). A third lab_08 folder, next to lab_08_fullscale_30s and lab_08_cut_shuffle.
Question: which passes should the fingerprint average (last n of 16, a window a..b, fewer or more passes, up to 32),
and when do the weights converge?

## Contents

- Code = lab_08_cut_shuffle @ 542c520. lab_08_cut_shuffle's diary, results and run scripts were not copied.
- `results/baseline_lab07/`: the 30 s screen runs L30_s0/1/2 and their trio join joinL30 (the reference).
- `runs/` (gitignored): copies of lab_07's `wta_L30_s{0,1,2}.npz`; `wpass_<name>.npy` = per-pass weights (n, 32, 80, 24) float32.
- `cache_j6x8000` -> `../lab_08_cut_shuffle/cache_j6x8000` (gitignored link; the 30 s cache, rebuilt there).
- `results/split.json` (the screen split), `cache` -> `../lab_01/cache`.

## lab_08_pass_protocol code

- `snnfp/network.py`: `snap_pass=1` also returns `w_pass` (n_epochs, n_syn), the mean weights of each pass (default 0:
  unchanged, bit for bit).
- `wta_screen.py`: `exc=<value>` uses a given exc_scale (no calibration); with `snap_pass=1` the per-pass weights are
  written to `runs/wpass_<name>.npy`.
- `test_snap_pass.py`: the checks; `pp_score.py NAME`: convergence table + readers for every window.

## Status

Open. Phase 1 (seed 0, 32 passes): converged by pass 2 (pass-to-pass step flat at 0.070 of a stranger from pass 2 on); no window wins; cheapest tie = 2 passes ([2, 2] 0.1448 / 0.1529 vs [9, 16] 0.1414 / 0.1539). Phase 2: 2-pass trio CONFIRMED TIE (joinP2 0.1402 / 0.1363 vs joinL30 0.1385 / 0.1367). Next: the user's call.

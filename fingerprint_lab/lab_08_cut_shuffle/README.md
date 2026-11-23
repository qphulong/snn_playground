# lab_08_cut_shuffle

Opened 2026-11-23 by the user ("open a lab 8 for this, screen first", then "rename to lab 8 something"; a second
lab_08 next to lab_08_fullscale_30s). Starting point = the best system, F_sparse24x3 on 30 s windows (full-scale vox1 EER 0.0698).
Question: does a fresh random cut-and-shuffle of the 30 s clip on every STDP pass make a better fingerprint?
Screen first (local, 30 s sessions); full scale only if the screen passes.

## Contents

- Code = lab_07 @ e1b556a (screen tools, `snnfp/`, full-scale tools, `calibration/`, docs). lab_07's diary, results,
  kernels and one-off run scripts were not copied.
- `results/baseline_lab07/`: the 30 s screen runs L30_s0/1/2 and their trio join joinL30 (the reference).
- `runs/` (gitignored): copies of lab_07's `wta_L30_s{0,1,2}.npz`.
- `results/split.json` (the screen split), `cache` -> `../lab_01/cache`.
- 30 s cache `cache_j6x8000/` (gitignored): rebuilt with `build_cache_join.py 6 8000` (about 1.5 h).

## Status

Open. Phase 1 (CS4/16/64/256, singles at 30 s) NO PASS: every arm ties L30 (weights mlp 0.1406-0.1433 vs 0.1422, lda 0.1496-0.1527 vs 0.1539). Phase 2: CS16 trio 0.1407 / 0.1359 vs joinL30 0.1385 / 0.1367, NO PASS. Next: the user's call.

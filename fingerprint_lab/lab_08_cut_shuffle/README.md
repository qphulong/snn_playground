# lab_08_cut_shuffle

Opened 2026-11-23 by the user ("open a lab 8 for this, screen first", then "rename to lab 8 something"; a second
lab_08 next to lab_08_fullscale_30s). Starting point = the best system, F_sparse24x3 on 30 s windows (full-scale vox1 EER 0.0698).
Question: does a fresh random cut-and-shuffle of the 30 s clip on every STDP pass make a better fingerprint?
Screen first (local, 30 s sessions); full scale only if the screen passes.

## Contents

- Code = lab_07 @ e1b556a (screen tools, `snnfp/`, full-scale tools, `calibration/`, docs). lab_07's diary, results,
  kernels and one-off run scripts were not copied.
- `results/baseline_lab07/`: the 30 s screen runs L30_s0/1/2 and their trio join joinL30 (the reference).
- `runs/` (gitignored): `wta_CS*.npz` (the L30 copies were deleted at close; originals in lab_07/runs).
- `results/split.json` (the screen split), `cache` -> `../lab_01/cache`.
- 30 s cache `cache_j6x8000/`: deleted at close (rebuild with `build_cache_join.py 6 8000`, about 1.5 h).

## Status

CLOSED 2026-11-23, NO PASS: cut-and-shuffle every pass (4-256 pieces) ties the unshuffled 30 s run (phase 1 singles; CS16 trio 0.1407 / 0.1359 vs joinL30 0.1385 / 0.1367). The fingerprint depends on which sounds a clip holds, not their order. Today's protocol stays.

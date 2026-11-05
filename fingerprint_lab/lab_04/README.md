# lab_04 — configuration search for the F_sparse24 architecture

Opened 2026-10-31 by the user, after lab_03 (F_sparse24 vox1 EER 0.109 vs lab_01 0.163, shuffled
0.191, leak check clean). Goal: find the best configuration of the fully connected soft-WTA network
with data-free sparse fixed routing. Read `ARCHITECTURE.html` first (how the network works, with the
real routing pattern, example fingerprints and the lab_03 results). Experiments: `DIARY.md`.

## Contents

- Full-scale tools = lab_03 @ 4b0ca62: `fullscale.py`, notebook builders, launch / push / fetch /
  verify / watch, `ann_backend.py`, `leak_check.py`, `snnfp/` (incl. `fullwta.py`), `calibration/`.
- Screen tools = lab_03_sound_types: `wta_screen.py` (6000 clips, yardstick = weights-only mlp EER),
  `wta_probe.py`, `wta_seed_noise.py`, `step0_lags.py`, `content_vs_speaker.py`; `screen.py` and
  `evaluate.py` are identical in both labs. Imports checked; `wta_probe.sparse_start` and
  `fullwta.sparse_start` give the same draw.
- `results/baseline_lab03/`: the lab_03_sound_types screen results to beat (v_sparse 0.2071,
  seeds 1/2 0.2085/0.2074, and the other fixed-part variants).
- `results/split.json` (the screen split), `cache` -> `../lab_01/cache`.

## Status: CLOSED 2026-11-05

Result: **F_sparse24x3** (F_sparse24 with routing seeds 0, 1, 2, run as three independent networks and
joined for the reader): vox1 EER **0.0971** best / 0.0995 mean / 0.0977 final, rank-1 0.671, against
F_sparse24's 0.1088 / 0.1115 / 0.1098, 0.608. Shuffled-weights control best 0.1909, gap 0.094. Leak
check clean (`results/leak_check_join3.json`). One backend seed per arm. The sweep of 22 settings
around F_sparse24 (`SWEEP_PLAN.md`) found no win on the screen. Full-scale steps: `F3_FULLSCALE.md`;
everything else: `DIARY.md`.

Data: fingerprints in the Kaggle dataset `qphulong/vox1and2-fingerprints-tripletstdp`, checkpoints in
qphulong `ann-backend-triplet-fingerprints` v78 and v79. Local `runs/` and `leak_data/` were deleted at
closing, so `weight_split.py`, `heads.py`, `two_heads.py` and `join_heads.py` need a screen rerun first;
their scores stay in `results/`.

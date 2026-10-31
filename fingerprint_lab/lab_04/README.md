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

Nothing has been run here. Nothing is run or pushed without the user's go.

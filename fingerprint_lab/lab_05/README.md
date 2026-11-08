# lab_05 — three kernels with different time scales

Opened 2026-11-06 by the user, after lab_04 (F_sparse24x3 vox1 EER 0.0971, shuffled 0.1909, leak check
clean). Question: do three F_sparse24 networks that learn from different timing ranges and fire at
different rates (20 / 10 / 5 Hz) carry more speaker identity than three copies of the same network?
Plan and architecture: `KERNELS_PLAN.md` (draft, waiting for the user's OK). Experiments: `DIARY.md`.

## Contents

- Code = lab_04 @ 513a941 (screen tools, full-scale tools, `snnfp/`, `calibration/`, `ARCHITECTURE.html`,
  `FULLSCALE_PROTOCOL.md`). `kernels/`, `results/logs` and the lab_04 plan files were not copied.
- `results/baseline_lab04/`: `wta_screen_s0_ref.json` (F_sparse24, weights mlp 0.2071 / lda 0.2631),
  `heads.json` (three heads 0.1988 / 0.2429), `join_j3_*.json` (other trios 0.2001-0.2025).
- `results/split.json` (the screen split), `cache` -> `../lab_01/cache`, empty `runs/`.

## Status: screen done 2026-11-06, NO PASS

Three kernels 20/40/100 ms at 20/10/5 Hz joined: weights mlp 0.2022 / lda 0.2427 vs three 20 ms / 20 Hz
routings 0.1988 / 0.2429 (pass was <= 0.196). Step 0 (real spike gaps), controls and extra joins: `DIARY.md`.

Night of 2026-11-06/07 (user-approved five ideas): no pass. Lead: one random-routing network with 80 hidden
neurons and inhibition 0.29 (`sp80`, same total inhibition as F_sparse24) gives weights mlp 0.1993 / lda 0.2383
over 3 routings, equal to the F_sparse24 three-routing join (0.1988 / 0.2429). See the night summary in `DIARY.md`.

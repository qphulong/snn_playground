# lab_09_fullscale_2pass

**CLOSED 2026-11-26 by the user, positive.** Best system = F_sparse24x3, 2-pass fingerprint, every 30 s VoxCeleb2
window with per-session resampling: vox1 EER 0.0679 ± 0.0003 (3 backend seeds; best 0.0676, v113), shuffled 0.1508
(gap 0.0832), leak check clean. 2 passes on lab_08's data: 0.0707 ± 0.0002 (rule passed). Details: `DIARY.md`.

Opened 2026-11-23 by the user ("ok open lab 9"), from both lab_08 screens: full scale with the 2-pass fingerprint
(lab_08_pass_protocol) and as much of the data as there is (every 30 s window of every VoxCeleb2 session, not <= 2).
Network = F_sparse24x3 unchanged (user agreed); only the pass count and the amount of training data change.

- Plan, data counts, imbalance handling, rules, steps: `PLAN.md`
- Log of what was run and found: `DIARY.md`
- Code: lab_08_fullscale_30s's full-scale scripts (@ 55077ee) copied; changes so far:
  - `snnfp/variants.py`: versions `P2_s0/1/2` = F_sparse24 / _s1 / _s2 with `n_epochs=2, snap_from=1` (fingerprint =
    mean of the weight snapshots during pass 2);
  - `calibration/exc_p2/`: their calibration = lab_08's 30 s `exc_w6` jsons, exc_scale unchanged;
  - `build_kaggle_notebook.py` (labels, time per fingerprint placeholder), `verify_outputs.py` (expected shapes).
- `kernels/schedule_W6.json`: lab_08's account / shard map (the start point of this lab's schedule).

Status: open. Steps 1-3 done: no augmented copies = worse (0.0725 vs 0.0696) -> 2 copies per window. Next = step 4 Kaggle smoke (user's go).

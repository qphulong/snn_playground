# lab_03 — diary

## 2026-10-30 — lab opened for F_sparse24; full-scale setup (nothing pushed)

User: "create directory lab_03 and prepare it for full scale (of course if the check is fine first)".
Check passed (lab_03_sound_types DIARY: three draws of the fixed part 0.2071 / 0.2085 / 0.2074).

Setup (README): version `F_sparse24`; extractor = screen run exactly; shipped calibration with
B_hz20_in20's input constants and exc_scale computed per session from vox2 shard01 (local smoke:
21.37 on vox1 dev_01 as a stand-in -> 20.15 Hz); `verify_outputs.py` knows F_sparse24 (weights
(4, 20, 24), hidden 15-25 Hz); `build_kaggle_notebook.py` ships `snnfp/fullwta.py`, estimate
0.31 / 0.41 s per fp (vox2 / vox1); `ann_backend.py --family F`.

Local smokes: extraction 40 utterances x 2 -> verify ALL OK (0.732 s/fp/worker, B_hz20_in20 0.673);
backend 2 epochs on 240 + 480 rows, real 0.328 / shuffled 0.387 (sanity only).

Draft launch: `kernels/schedule_F_draft.json` = lab_02's B2 schedule (38 sessions on 8 accounts,
same shard per account), times TBD. Built, not pushed: Kaggle smoke notebook
`kernels/qphulong__snnfp-vox2-s31-k8-fsmoke` (vox2 shard 31, 200 utterances).

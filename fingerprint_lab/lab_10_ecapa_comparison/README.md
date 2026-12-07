# lab_10_ecapa_comparison

Opened 2026-11-30 by the user ("use input co-activation for C2, open lab 10"), after the professor asked for ECAPA on
the same protocol as the SNN and for how much smaller the SNN is.

Question: how does our two-stage system (STDP fingerprint without labels + ANN backend with labels; lab_09 B,
vox1 EER 0.0679 ± 0.0003) compare with ECAPA (one network, end to end, labels) in accuracy, size, compute, time and
labels needed, and which of our stages does the work.

- Arms, protocol, metrics, open questions, steps: `PLAN.md`
- Log: `DIARY.md`
- Code (copied, unchanged so far):
  - lab_09_fullscale_2pass @ ef1491b: `snnfp/`, `calibration/`, `ann_backend.py`, the full-scale / Kaggle scripts,
    `kernels/dataset_v32_sizes.json`;
  - lab_07 @ ef1491b: `c0_control.py`, `step0_lags.py` (C0 co-activation definition, for arm C2);
  - `training/be_ann_w_fingerprints/ecapa_baseline.ipynb` @ ef1491b (standard ECAPA recipe, starting point for E1-E3).

Status: CLOSED 2026-12-07 (final table + verdict: DIARY.md, last two entries). Was: open. Prepared up to the real pushes (2026-11-30): code, local checks, Kaggle smokes, S re-scored with minDCF
Features complete 2026-12-02: qphulong/vox1and2-fingerprints-tripletstdp v36 (792 files, 110.2 GB; lab_09 fingerprints = v32).
(0.528 / 0.367), complexity table (DIARY). Protocol defaults in PLAN.md D; ready-to-push commands in PLAN.md F.
New code: features10.py, ecapa10.py, complexity.py, s_rescore.py, build_features_notebook.py, build_ecapa_notebook.py,
prepare_gpu_round.py, make_schedule.py, fetch10.py, verify10.py, flatten10.py; ann_backend.py (+ C0, minDCF, seed tag).

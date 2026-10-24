# Diary — lab_02: other SNN architectures

## 2026-10-24 — lab_02 opened

Code copied from `fingerprint_lab/lab_01/` at commit 39d20ef (lab_01 stays as it is; its DIARY
holds the full history up to here). Not copied: results (except `split.json` and the reference
evals `eval_B_r5_h40.json`, `eval_B_hz20_in20.json`), Kaggle kernel dirs and schedules, big data.

**Starting point** (lab_01 DIARY, last two entries): B_hz20_in20 at full scale, attention backend
v64 vox1 EER best 0.163 / mean ep 10-39 0.167 / rank-1 0.402; shuffled weights v63 0.183 / 0.185.
On the local screen: mlp full 0.234, weights only 0.234, input rates only 0.237.

**Goal.** Lower the EER further by changing the SNN architecture, with the identity carried by
the weights (real minus shuffled) as the key number.

**First candidate (proposed, not started; user decides).** Greedy layer-wise tonotopic pyramid:
4-5 STDP layers, fewer bands per layer going up (e.g. 20 -> 10 -> 5 -> 3 -> 2), local wiring,
each layer calibrated to ~20 Hz in turn; train layer 1 for a fixed number of passes, freeze it,
record its spikes and replay them to train layer 2, and so on (prior art: Kheradpisheh et al.
2018). Weights read out at every layer. Control: a single wide layer (radius 10, all 20 bands).
Main risk: too little learning time within one ~5 s clip.

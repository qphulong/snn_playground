# lab_03 — fully connected soft-WTA with data-free sparse fixed routing, at full scale

Opened 2026-10-30 by the user, for the winner of `lab_03_sound_types` (experiment 4, `v_sparse`):
on the screen its weights reach mlp EER 0.207 vs the input rates 0.236 and lab_01's network 0.234
(lda 0.263 vs 0.332), the same for three random draws of the fixed part. This lab takes it to full
scale. Experiments, decisions, results: `DIARY.md`.

## The network (`F_sparse24`, `snnfp/fullwta.py`, `snnfp/variants.py`)

| | B_hz20_in20 (lab_01 best) | F_sparse24 |
|---|---|---|
| input | 80 (zca20: 20 bands x 4 types), 20 Hz | same (same calibration constants) |
| hidden | 40, each sees +-5 bands (44 inputs) | 24, each sees all 80 inputs |
| per input->hidden pair | 1 plastic synapse | fixed synapse (75% of budget) + plastic synapse (25%) |
| fixed part | - | per hidden neuron 8 random inputs strong (1), 72 weak (0.05), seed 0; never learns, no data |
| lateral inhibition | inhibitory STDP, overlapping neighbours, capped | fixed 1.0, all-to-all |
| threshold adaptation | +0.3 / 100 ms | +0.05 / 2 s |
| STDP / schedule | triplet, 8 passes, snapmean from 4 | triplet x0.25, 16 passes, snapmean from 8 |
| hidden rate | 20 Hz | 20 Hz |
| fingerprint | weights (4, 11, 40) + counts | plastic weights (4, 20, 24) + counts |

The kernel (`snnfp/network.py`) adds the fixed part as `v += (w + wf)(1 - tr)`; wf = 0 for every
other network (B_hz20_in20 checked bit-identical). The lab_03 extractor reproduces the screen run of
v_sparse exactly (5 clips: max |dW| 0.0, identical spike counts).

## Full scale

Copied from `lab_02` @ 56aa80d (`fullscale.py`, notebook builders, launch / push / fetch / verify /
watch, `ann_backend.py`) + `lab_03_sound_types` snnfp. Protocol as lab_01/lab_02 (`FULLSCALE_PROTOCOL.md`):
k = 8 clips per session, vox2 31 shards aug = 1, vox1 7 dev shards clean, clips <= 8 s.

Calibration: `calibration/calibration_F_sparse24.json` ships B_hz20_in20's encoder + input constants
(zca, in_gain: identical input to the 0.163 run) with `exc_scale: null`; every session computes the
hidden drive from vox2 shard01 (same 8 clips / seeds as before, deterministic), so shard01 is attached.

Backend: `ann_backend.py --family F --version F_sparse24` (one token per hidden neuron; its "band"
embedding = its identity), real and `--shuffle-weights`, settings as lab_01 v64.

Local checks (2026-10-30): extraction smoke (vox1 dev_07, 40 utterances + aug) verify ALL OK, hidden
21.7 Hz, input 22.3 Hz, 0% silent; cost 0.73 s/fp/worker vs 0.67 for B_hz20_in20 (x1.09) -> Kaggle
sessions about 2-5.5 h; backend smoke (10 speakers, 2 epochs) runs real and shuffled.

Nothing is pushed without the user's go. `cache` -> `../lab_01/cache`.

## Status: CLOSED 2026-10-31

Result: vox1 EER **0.109** (rank-1 0.61) vs lab_01's 0.163; shuffled-weights control 0.191; leak
check (`leak_check.py`) clean. Details in `DIARY.md`. Continued in `../lab_04` (configuration search).

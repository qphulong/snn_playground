# lab_02_ceiling diary

## 2026-10-25 — lab opened

Why: lab_02 found that neither a second STDP layer nor delay taps add identity on top of L1; that
per-clip STDP forgets its starting weights (the fingerprint is a fixed function of the clip); and
that a plain input statistic (rates + zero-lag co-activation) ties the STDP weights on the screen.
Everything the SNN learns comes from the zca20 input, so its information content is the hard limit.

The user's target is EER about 0.05 (a properly trained ECAPA is about 0.01-0.02; the earlier 0.0624
ECAPA was handicapped: 1 clip / session, no augmentation, 2 s). The SNN is at 0.163.

Plan: ECAPA-TDNN on (1) the SNN's own input frames (zca80) and (2) log-mel (control), same recipe,
same data and protocol as the SNN full scale. Reading rule fixed before any run (`DESIGN.md`):
zca ceiling >= ~0.10 -> change the encoding first; <= ~0.03 -> the STDP step loses information;
only valid if the mel control reaches the low single digits.

Status: `DESIGN.md` drafted, four decisions open for the user (clips per session, model size,
epochs, optional zca20 run). Nothing built or run yet.

## 2026-10-25 — design approved

User: 1a (zca80 on the SNN's exact data, k = 8 + 1 augmented copy; mel80 control at k = 2 of the
same picks), ECAPA C = 512, 40 epochs, no zca20 run. Next: feature extraction (Kaggle CPU), then the
training notebook; smoke runs before any full launch.

## 2026-10-25 — feature extraction built; Kaggle smoke OK; training script built

- `features.py` (per shard folder of .npy: zca int8 (F, 20), mel uint8 (F, 80), offsets, ids). Checked
  locally against lab_02: clip picks identical (dev_04, 18,398 clips), rank < 2 = the per_session=2
  set, augmentation seeds identical, the 1 ms drive rebuilt from the stored z equals the SNN
  encoder's to the quantisation bound (max |diff| 0.00417).
- Smoke qphulong `prepare-fingerprint-triplet-stdp` v77 (vox2 s31, 300 clips x 2): heartbeat, 600
  rows, mel 250, 0 undecodable, 16 MB, 0.594 s/row/worker (0.149 s/row wall). It queued ~17 min
  before starting. Full run estimate: vox2 about 2.1 h per shard (2.5 h max), vox1 about 0.7 h;
  output about 1.2 GB per vox2 shard, about 43 GB total.
- `ceiling.py`: ECAPA C=512 (TaoRuijie, front-end removed) on the stored frames; zca80 = the SNN
  drive rebuilt on the GPU + fixed per-channel standardisation; mel80 = log-mel with per-crop mean
  normalisation; SpecAugment for both; eval = lab_02 ann_backend.verify verbatim on every eval clip.
  CPU-tested on tiny local sets (both inputs train + eval) and resume from a checkpoint (epoch and
  lr schedule continue).
- `launch.py`, `fetch_outputs.py`, `make_schedule.py` (lab_02's account/shard mapping, checked).

## 2026-10-25/26 — features extracted for all 38 shards, verified, uploaded

- Launch (user "go"): 38 Kaggle CPU sessions pushed 19:34-19:43 (8 accounts, lab_02's B2 mapping;
  `kernels/schedule_features.json`, every push in `kernels/PUSH_LOG.md`).
- 6 sessions sat RUNNING with an empty log (never started): qphulong v82 (s05), phulongquan02 v71
  (s15), jexinselena v60 (s26), jselena v47 (s31), jselena v50 (vox1 dev_03), longquanph v37 (vox1
  dev_06). Stopped by the user, re-pushed ~20:18 (`schedule_rerun1.json`); jselena v52 (s31) stuck the
  same way again, stopped, re-pushed as v54. No session failed once it had started; 0 undecodable
  files anywhere.
- Downloaded in two halves (local disk / upload size), `fetch_outputs.py --only vox2 --shards 1-19`
  then the rest. `verify_features.py` on every shard: OK (each job a row, offsets consistent, zca in
  range, mel exactly on rank < mel_k rows with zca's frame count, clean/augmented copies pair up, no
  label in two shards, no vox1/vox2 speaker overlap). Totals over both halves = the SNN full scale:
  vox2 31 shards, 1,562,018 rows (781,009 clean), 6,112 speakers; vox1 7 shards, 116,855 rows,
  1,251 speakers.
- Flattened for upload (rename only): `<corpus>_sNN__<file>` (vox1 dev_NN -> vox1_sNN), 10 files per
  shard. `ceiling.py` and `verify_features.py` now take shard prefixes found via `meta.json` (the
  folder layout still works): `--train ".../vox2_s*__meta.json" --eval ".../vox1_s*__meta.json"`.
- Uploaded by the user as the latest version of `qphulong/vox1and2-fingerprints-tripletstdp`: 380
  files, 43.6 GB, checked against the local files (2nd half byte-exact) and the sessions' summaries
  (1st half, per shard). This version holds only the ceiling features; the B2 fingerprints are in
  the previous version. Local copies deleted (summaries kept in `outputs/summaries/`, ignored).
- Next: GPU training notebook (mount the dataset, heartbeat, resume across sessions), smoke first.

## 2026-10-26 — RESULT: the encoding keeps the identity; the loss is in the STDP / fingerprint step

Training notebook: `build_train_notebook.py` (an account's existing GPU notebook as a new version, T4,
heartbeat, all 38 shards asserted, `--stop-at` 11.5 h, `--resume-from` for continuation sessions).
- Smoke v68 (qphulong): stopped by the user after 15 min. Random 2 s crops read straight from the
  dataset mount were >5 s per step (no step reached the timing log). Fix in `ceiling.py`:
  `--frames local` copies the frame arrays to the session's disk once (zca 16.8 GB in 3.5 min, mel
  26.4 GB in 5.5 min; /tmp has ~1.1 TB), memmaps them there, deletes them at the end (falls back to
  RAM when the disk is short); the log now splits each step into data wait and the rest, at steps
  1-10 and 11-110.
- Smoke v69 (qphulong, 0.44 h): batch 256 uses 4.2 GB of the T4; after the first (cold) epoch no data
  wait; ~300 ms/step -> zca80 ~32 min / epoch (6,101 steps), mel80 ~14 min with eval; eval 2.3-3 min.
- Full runs, 40 epochs planned, pushed together: mel80 qphulong v70, zca80 phlongquan v4. Both stopped
  by the user at 5.4 h (mel80 after 22 epochs, zca80 after 9): the question was answered. Outputs
  were not saved (stopped sessions); every epoch is in the saved logs `results/log_*.txt`, parsed into
  `results/ceiling_runs.json`.

vox1 EER (all 116,855 vox1 dev clips, lab_02 ann_backend protocol, same-session pairs excluded):

| | epochs | EER first epoch | EER last | Rank-1 last |
|---|---|---|---|---|
| SNN L1 fingerprint + attention backend (lab_01 v64) | | | 0.163 | |
| ECAPA on zca80 (the SNN's own input drive) | 9 | 0.0722 | 0.0356 | 0.947 |
| ECAPA on mel80 (control, k = 2 picks) | 22 | 0.1346 | 0.0289 | 0.970 |

At equal training rows seen (~12.2-12.5 M): zca80 0.0368 (epoch 8), mel80 0.0289 (epoch 22), so the
SNN's 80-channel input costs about a quarter more EER than log-mel, a small loss. Both curves were still
falling slowly when stopped (zca80 -0.001 / epoch).

Reading (rule fixed in `DESIGN.md` before any run): zca80 at 0.036 and falling is far below the
"change the encoding" line (>= ~0.10) and close to the "STDP step loses information" line (<= ~0.03).
The user's call: the encoding keeps the speaker information well enough; the fingerprint (per-clip
STDP weights) is where 0.163 vs ~0.03 is lost. The mel control did not reach the low single digits
of a full-recipe ECAPA (2 s crops, C = 512, 2 clips per session, this protocol) but is the same recipe
on both inputs, so the comparison stands.

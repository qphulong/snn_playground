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

## 2026-10-30 — Kaggle smoke OK; full-scale extraction launched (38 sessions)

- **Kaggle smoke** (user's go; qphulong `snnfp-vox2-s31-k8-fsmoke` v1, vox2 s31, 200 utterances):
  COMPLETE in 3 min, verify ALL OK, 400 fp (200 clean + 200 aug), hidden 19.6 Hz, input 19.7 Hz,
  0% silent, 400 fp in 61 s wall. Calibration computed there: exc_scale 21.9745.
- **Launch** (user's go, schedule 14:25-15:00, `kernels/schedule_F.json`, `kernels/launch_F.log`):
  #1-17 pushed 14:25-14:40 (qphulong v93-97, phlongquan v74-78, phulongquan02 v73-77, quanphulong03
  v66-67). Every one computed exc_scale **21.6696** (19.86 Hz on the 8 calibration clips) - but the
  smoke had 21.9745. Exact values: 21.669572316239066 vs 21.974505429338937 = the 9-step bisection
  differs only in its LAST step (the rate there sits on the 20 Hz line; the WTA network is sensitive
  enough that another Kaggle CPU can flip it). Risk: later sessions on such a machine would use a
  1.4% different drive, per shard (= per speaker group). Launcher paused at 14:40:32 before #18.
- **Fix (user's go):** sessions #18-38 ship `calibration/exc_fixed/calibration_F_sparse24.json` =
  the same json with exc_scale 21.669572316239066 written in (no shard01 mount). The 17 running
  sessions were kept: same value, same code -> identical fingerprints (all 17 checked in their logs).
  #18-38 pushed 15:40-16:00 (`kernels/schedule_F_rest.json`, `kernels/launch_F_rest.log`):
  quanphulong03 v68-70, selenajexin v64-68, jexinselena v68-72, jselena v58-62, longquanph v44-46.
- Speed (phlongquan v78, shard 10): 521 s per 2000 fp -> vox2 shards about 3-4.5 h.
- Health checks: 16:21 38 ok; 16:29 37 running + vox1 dev_07 COMPLETE (downloaded, verify ALL OK,
  picks identical to local 4879/4879, exc_scale = shipped value); 16:51 3 complete, 35 ok, no alerts.
  User shut the computer down ~16:55; resume when all shards finish: download all 38 outputs,
  verify_outputs.py (incl. one exc_scale everywhere), then backend real + shuffled (user's go).

## 2026-10-30/31 — Full-scale extraction COMPLETE and verified

All 38 sessions COMPLETE (session time 0.39-4.32 h). Downloaded with `fetch_outputs.py --set F`
(versions per session, `kernels/fetch_F.log`) into `outputs/<corpus>_<shard>/` (6.8 GB, gitignored).
`verify_outputs.py outputs/* --local-root vox1:7=...` (`results/verify_F.log`):
- every one of the 38 files: no problems (pairing, shapes (4, 20, 24), finite weights, rates);
- vox2 1,562,018 rows, 6,112 speakers; vox1 116,855 rows, 1,251 speakers (= lab_02 B2 run exactly);
  vox1 dev_07 picks identical to local (4879/4879); no unfinished parts anywhere;
- hidden 19.93-20.58 Hz, input 20.31-20.98 Hz, 0% silent everywhere;
- one exc_scale in all 38: 21.669572316239066 (zca, in_gain identical too). verify flags the 38
  calibration copies as DIFFERENT only because #18-38's shipped json carries exc_note and a rounded
  drive_hz (19.86 vs 19.8576): metadata only, every constant used is identical.
Next: upload as a dataset version (user), then backend real + shuffled (user's go).
- Uploaded by the user as a new version of `qphulong/vox1and2-fingerprints-tripletstdp` (38 files, names and byte sizes identical to local, status ready 2026-10-30 21:15). Local npz deleted (user OK); per-session summary/calibration kept in `outputs/`.

## 2026-10-30/31 — Backend RESULT: F_sparse24 vox1 EER 0.109 (lab_01 0.163); leak check clean

Backend (user's go), qphulong `ann-backend-triplet-fingerprints`, settings = lab_01 v64
(AttnNet, 40 epochs, all vox2 rows clean + aug, eval all vox1 pairs, same-session excluded):

| run | best (epoch) | mean ep10-39 | final | rank-1 best |
|---|---|---|---|---|
| **v75 real** `--family F --version F_sparse24` | **0.1088** (32) | 0.1115 | 0.1098 | 0.608 |
| v76 shuffled weights `--shuffle-weights` | 0.1906 (5) | 0.1983 | 0.2032 | 0.334 |
| lab_01 v64 real (B_hz20_in20) | 0.163 (33) | 0.167 | 0.165 | 0.402 |
| lab_01 v63 shuffled | 0.183 | 0.185 | | |

- EER 0.163 -> 0.109 (-33%), rank-1 0.40 -> 0.61. Weight gap (shuffled - real) 0.020 -> 0.082
  (best), 0.018 -> 0.087 (mean ep10-39): the STDP weights now carry ~4x more speaker identity.
- Shuffled control is a bit worse than lab_01's (0.191 vs 0.183): the 24 hidden rates of the WTA
  carry less than lab_01's 40 tonotopic ones; the whole gain is in the weights.
- Real run stable: 0.109-0.115 from epoch 9 on; real < shuffled in all 40 epochs.
- Screen predicted the direction (weights 0.207 vs input 0.236); full scale amplifies it.
- Still far from the ECAPA ceiling on the same input (0.036, lab_02_ceiling).

**Leak check** (user's go; `leak_check.py`, `results/leak_check.json`). Concern: the WTA network
is chaotic (the calibration bisection already differed between Kaggle CPUs), every vox1 shard ran in
its own session and every speaker lives in one shard -> a machine trace in the weights could make
cross-shard impostors easy. Data: the 7 vox1 files from the dataset (`leak_data/`, gitignored npz)
+ v75/v76 best checkpoints (`leak_data/backend/`, not committed).
- A. Shard decoding on held-out speakers (logistic regression, speaker-grouped 2-fold; majority
  chance 0.163): input rates 0.169, hidden rates 0.167, **weights 0.169**, input+hidden 0.164,
  v75 embedding 0.160, v76 embedding 0.166 -> no session signature anywhere.
- B. Re-scoring (CPU, reproduces Kaggle exactly: 0.1088 / 0.1906 (0.1905 with an own permutation)):

| impostors | v75 real | v76 shuffled |
|---|---|---|
| all | 0.1088 | 0.1905 |
| same shard only | 0.1101 | 0.1931 |
| cross shard only | 0.1086 | 0.1901 |

  Same-shard costs +0.001 in both arms (ordinary shard difficulty, not a leak). Per shard v75:
  0.110 / 0.112 / 0.106 / 0.121 / 0.107 / 0.105 / 0.110 (dev_04 hardest in both arms).
- Verdict: the 0.109 is voice, not machine. Result stands.

## 2026-10-31 — lab CLOSED (user's decision)

User: "close lab 3 ... lab 3 was a huge success". Result: F_sparse24 vox1 EER 0.109 (lab_01 0.163),
shuffled weights 0.191, weight gap 0.02 -> 0.08, leak check clean (commit 4b0ca62). Only one point
of the new architecture was tried (k 8, weak 0.05, alpha 0.75, H 24, lr x0.25, 20 Hz, routing seed 0).
Continued in `lab_04`: search for the best configuration of this architecture (screen first, then
full scale for a clear winner).

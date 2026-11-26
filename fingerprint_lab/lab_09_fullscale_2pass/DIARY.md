# lab_09_fullscale_2pass diary

## 2026-11-23 — lab opened; step 1 (local): 2-pass versions, smoke, timing

User ("ok open lab 9", after my answers): full scale with 2 passes, all the data; augmentation = today's (noise /
babble / reverb / reverb+noise, generated in code), 1 or 2 copies decided by a `--no-aug` control; imbalance = my call,
reported first (PLAN.md); F_sparse24x3 agreed; fingerprint = mean of the weight snapshots during pass 2 (not the weights
at the end of pass 2), i.e. `n_epochs=2, snap_from=1`, as lab_08_pass_protocol's P2 runs.

**Versions** `P2_s0/1/2` differ from F_sparse24 / _s1 / _s2 only in n_epochs (16 -> 2) and snap_from (8 -> 1) (checked
in code). exc_scale = lab_08's exc_w6 values (23.238 / 22.915 / 23.238), not recalibrated: passes 1-2 are the same
passes lab_08 ran first.

**Local smoke** (vox1 dev_07, 240 windows, w6 k2, 3 networks together, 4 workers; P2 vs lab_08's 16-pass versions on the
same windows; outputs_smoke_*/, gitignored): 0 failed; input spike counts identical; hidden rate equal (about 20.6 Hz
both); the 2-pass fingerprint lies 0.10 of a stranger distance from the 16-pass one (screen: pass-to-pass jitter 0.07),
all three seeds.

**Timing (correction to my earlier "8x cheaper"):** wall time for the 3 networks together, 60 / 240 windows: 2 passes
42 / 158 s, 16 passes 82 / 353 s. Per extra window: 0.64 s vs 1.50 s -> **2 passes are about 2.3x faster end to end,
not 8x.** About 0.52 s of the 0.64 s per window is decoding + the cochlea / encoder, which the pass count does not touch;
the simulation itself is 8x cheaper (0.06 s per pass per window). The 8x figure from the screen was simulation only.

**Consequence for the wave** (largest lab_08 vox2 session 8.9 h; time ~ audio x per-window cost x (1 + copies)):
all windows (1.72x the audio of k <= 2) x 0.43 x (1 + c) / 2 -> c = 1: about 0.74x lab_08 (largest session about
6.6 h); c = 2: about 1.1x (about 9.9 h; tight against the 11.3 h stop; a shard with more long sessions than average
could pass it; chunks are resumable and `--split` exists).

## 2026-11-23 — step 2 launched; step 3 (local): per-session resampling + arm-A subset in the backend, checks ALL OK

**Step 2 (user: "go for step 2"):** qphulong `ann-backend-triplet-fingerprints` **v104** = lab_08's 30 s fingerprints
(dataset v30, pinned, file sizes checked in the notebook), `--version F_sparse24 --join F_sparse24_s1,F_sparse24_s2
--no-aug --warmup 2 --margin-warmup 10`, 80 epochs (clean rows only = half the steps per epoch, so 80 epochs = the
updates of lab_08's 40), seed 1234 as v92. Compare with lab_08's 3 seeds: best 0.0696 ± 0.0006 (v92 0.0698).
Status poll: `watch_v104.sh` -> `results/logs/watch_v104.txt`. v104 was stopped in the queue by the user; relaunched
unchanged (rebuilt at 96a6c89, default path = lab_08 exactly, checked) as **v105** (`watch_v105.sh`); v105 also stopped in the queue by the user -> **v106** (`watch_v106.sh`).

**Step 3 code** (`ann_backend.py`; the loader also keeps each row's label):
- `--per-session-epoch K`: each epoch <= K windows per session drawn at random (fresh, own seeded stream), each with
  its clean row + one augmented copy at random; epoch size constant; LR schedule counts these steps.
- `--k-subset K` (arm A): only the windows a `--per-session K` extraction picks (first K of the crc32 permutation,
  recomputed from the labels) and only clean + `#aug1`.
- `--family F` accepts the `P2_*` versions; `build_ann_notebook.py`'s pinned-data finder accepts any version's files.

**Checks** (`test_backend_sampling.py`, all 7 local VoxCeleb1 shards as label lists with 2 fake copies; ALL OK):
- k-subset = exactly the windows `fullscale.enumerate_shard` picks with `--per-session` 1 / 2 / 3, on every shard;
  rows = clean + #aug1 only. Sum over the 7 shards at k = 2: 33,055 = lab_08's VoxCeleb1 count exactly.
- 40 epochs of resampling: exactly min(2, windows) windows per session, each with its clean row and one copy, no repeats;
  constant size (66,110 of 160,545 rows); a fresh draw every epoch; 99.5% of all windows seen in 40 epochs; copy #1 / #2
  used 50.0 / 50.0%.
- End to end on CPU (local P2 extraction, vox1 dev_06 as fake train: 150 windows x clean + 2 copies; eval dev_07):
  both options train and score; `--per-session-epoch 2` 172 of 450 rows per epoch; `--k-subset 2` 86 of 150 windows.
- Without the new flags the changed backend = lab_08's backend exactly (same losses and EERs, 2 epochs, same data).

**For step 7:** arm A relies on every window of a session being in the data. A failed fingerprint on Kaggle would shift
that session's pick. Check before arm A runs: the arm-A clean count per vox2 shard must equal lab_08's (220,672 in all).

## 2026-11-23 — step 2 result: the augmented copies help -> lab_09 makes 2 copies per VoxCeleb2 window

qphulong v106 (21:50-22:50, dataset v30 sizes checked, 220,672 clean train rows of 441,344, 80 epochs; log
`results/logs/backend_noaug_qphulong_v106.log`, `results/noaug_v106.json`):

| | best | epoch | final | curve every 10 epochs |
|---|---|---|---|---|
| lab_08, with 1 copy (3 seeds, 40 ep) | 0.0696 ± 0.0006 (0.0690-0.0701) | 20-28 | 0.0703 ± 0.0004 | |
| **no copies (v106, 80 ep = same updates)** | **0.0725** | 29 | **0.0781** | 0.151, 0.076, 0.074, 0.073, 0.074, 0.075, 0.077, 0.078 |

Without the copies the best EER is 0.0029 worse (about 5 backend-seed sd; one seed) and the run over-fits after epoch
~30 (final 0.0781 vs 0.0703): the copies act as the backend's regulariser. By the plan: **2 copies per window** in the
wave (cost about 1.1x lab_08; largest session about 9.9 h by the local timing, to be measured in the step 4 smoke).

## 2026-11-23 — step 4 Kaggle smoke: healthy; but on Kaggle 2 passes save only ~8% -> lab_09 costs about 2.4x lab_08

qphulong `snnfp-vox2-s31-k0w6-smoke` v1 (code@ after 03330dc; vox2 s31, `--per-session 0`, 2 copies, first 200 windows,
P2 x3 together, exc shipped): COMPLETE 0.21 h; 600 / 600 per network, 0 failed; hidden 19.66 / 19.54 / 19.82 Hz (lab_08
smoke 20.10 / 19.73 / 20.03); every augmentation kind (babble 97, noise 107, reverb 99, reverb+noise 97). Log
`results/logs/smoke_k0w6_qphulong_v1.log` (output not downloaded).

**Census of shard 31:** 5,548 windows (all), 25,868 pieces, 2,389 sessions; lab_08 had 3,371 windows there (k <= 2):
1.65x the windows.

**Time on Kaggle:** chunk 2 (no start-up) 305 s for 300 fp on 4 workers = 4.07 s per fp per worker at 4.39 pieces
per window = **0.93 s per piece**; lab_08's 16-pass smoke on the same shard: 3.62 s at 3.58 pieces = 1.01 s per piece.
So on Kaggle the 2-pass network makes a fingerprint only ~8% faster, not 2.3x as locally.

**Why** (local profile of one 28 s window, 1 thread): decode 0.30 s, augmentation <= 0.05 s, cochlea features 1.53 s
(gammatone filterbank 0.67 s + frame power 0.45 s), currents 0.04 s, 3 networks: 2 passes 0.31 s vs 16 passes 2.46 s.
Locally the network is ~55% of a 16-pass fingerprint; on Kaggle (solved from the two smokes) only ~8%: the cochlea
step dominates there. The screen's "8x" and the local "2.3x" do not transfer to Kaggle.

**Wave cost** (lab_08 wave per shard x 1.72 audio x 3/2 fingerprints per window x 0.92) = **about 2.4x lab_08**:
shard 31 about 8 h (lab_08 3.34 h), the largest vox2 shard about 21 h (lab_08 8.9 h) -> vox2 shards must be split
(`--split`, exact since lab_05): in 3 -> <= ~7-8 h per session, about 93 vox2 + 7 vox1 = ~100 sessions on 8 accounts.
Options for the user: split in 3 (2 copies, as decided); 1 copy (about 1.6x, split in 2, ~69 sessions); or first speed
up the cochlea step locally (would change floats, needs a check vs lab_08's fingerprints).

## 2026-11-24 — step 5: two waves, wave 1 schedule built + dry run (user: "do twice for every shard ... first half, download, update the dataset, then the second half"; "ok agree, build the wave 1 schedule")

User's plan, with one change agreed: split by estimated time, not exact halves (exact halves of the largest shards
would be about 10.5 h against the 11.3 h stop). `make_schedule.py`: estimated hours = lab_08 W6 `session_h` per shard
(from `lab_08_fullscale_30s/outputs_w6/*/summary.json`) x 2.37 for vox2 (1.72 audio x 3/2 rows x 0.92 for 2 passes)
or x 0.92 for vox1; each vox2 shard in the fewest parts (1-3, `--split i/n` by speaker, exact since lab_05) that keep a
part <= 9.8 h (1.5 h margin).

- **Wave 1** (`kernels/schedule_L9_w1.json`, 38 sessions, lab_08's account map): part 1 of every vox2 shard (k=all,
  2 copies) + the 7 vox1 shards whole (k=2, clean, same 33,055 windows as lab_08). Shards 09 / 13 / 16 / 25 (lab_08
  8.6-8.9 h) in 3 parts (~7 h each); shard 31 whole (~7.9 h); the other 26 in halves (5.5-9.6 h). vox1 0.7-2.6 h.
  Longest estimate 9.6 h (shard 08 half).
- **Wave 2** (`kernels/schedule_L9_w2_draft.json`, draft, 34 sessions): the other parts. Every wave 1 session prints its
  shard's whole census (windows), so wave 2 can be re-split from real counts before it launches.
- `launch.py`: a row's `aug_copies` now overrides `--aug-copies` (vox2 2, vox1 0 in one wave).
- Dry run: `launch.py --schedule kernels/schedule_L9_w1.json --window 6 --together --versions P2_s0 P2_s1 P2_s2
  --calibration calibration/exc_p2/calibration_P2_s{0,1,2}.json --dry-run`: 38 notebooks built, nothing pushed.
  Checked vox2 s05 (k=all, w=6, aug=2, split 1/2, P2 x3, calibration shipped, only its shard mounted), vox1 s04 / s07
  (k=2, aug=0, 1/1); all private, no tokens; stop 11.3 h.

Next: the wave 1 launch needs the user's go.

## 2026-11-24 — wave 1 launched (user: "wave 1  go")

`launch.py --schedule kernels/schedule_L9_w1.json --window 6 --together --versions P2_s0 P2_s1 P2_s2 --calibration
calibration/exc_p2/calibration_P2_s{0,1,2}.json`, code@9db6c05, pushed 22:23-23:00 one per minute, none late, no halt
(log `kernels/launch_L9_w1.log`). Versions: qphulong vox2 01-05 v123-127 · phlongquan 06-10 v104-108 · phulongquan02
11-15 v103-107 · quanphulong03 16-20 v96-100 · selenajexin 21-25 v94-98 · jexinselena 26-30 v98-102 · jselena vox2 31
v88, vox1 01-04 v89-92 · longquanph vox1 05-07 v63-65.

`watch_sessions.py --log kernels/launch_L9_w1.log` (after the last push): **38 / 38 RUNNING, all printing, 0 failed
fingerprints.** Each session's own eta after its first 2-6 chunks: vox2 halves 2.3-5.4 h left, thirds 2.8-3.5 h,
shard 31 whole 3.7 h, vox1 0.2-1.3 h -> the largest about 6 h in all, well under the 9.6 h estimate (early etas;
the estimate used lab_08's whole-session hours).

## 2026-11-25 — wave 1 complete (user: "i think they all done, please check")

`watch_sessions.py --log kernels/launch_L9_w1.log` (`results/logs/watch_w1_done.txt`, tails in `watch_w1_tail.txt`):
**38 / 38 COMPLETE**; every session wrote its 3 npz and printed "done in"; 1,453 chunks, all "(0 failed)"; none hit
the stop. Session hours: vox2 halves 2.89-6.09 h, thirds 2.94-3.99 h, shard 31 whole 4.30 h, vox1 0.32-1.42 h (the
plan estimated 5.5-9.6 h for vox2: lab_08's whole-session hours overstated the per-window cost).

Rows: vox2 wave 1 = 538,008 per network (179,336 windows x 3: clean + 2 copies); vox1 = 33,055 (5,140 / 5,347 /
5,343 / 5,209 / 5,282 / 5,365 / 1,369 = lab_08's count exactly). Output about 7.5 GB in all (3 networks).

Wave 2 (34 sessions, `schedule_L9_w2_draft.json`) kept as drafted: the second halves should take about the first
halves' time (<= ~6.5 h), the thirds 3-4 h each; 34 fit in one wave.

Next (each the user's go): download wave 1, verify, dataset update; then wave 2.

## 2026-11-25 — wave 1 downloaded + verified ALL OK (user: "go download wave 1")

`fetch_outputs.py --set L9_w1 --out outputs_w1` (new set: 5th item = the split's suffix, h1of2 / h1of3 / none; log
`kernels/fetch_L9_w1.log`): 38 complete, 0 dropped connections, 114 npz, 6.9 GB (gitignored).
`verify_outputs.py outputs_w1/* --local-root vox1:1..7=../../datasets/vox1/dev_0N` (`results/logs/verify_L9_w1.log`):
**ALL OK**, 114 / 114 files without problems, calibration identical in all 38 folders for the 3 networks, vox1 picks
identical to a local enumeration on all 7 dev shards.

| | rows | clean | sessions | speakers | mean clip | longest | hidden (s0 / s1 / s2) | input |
|---|---|---|---|---|---|---|---|---|
| vox2 wave 1 | 538,008 | 179,336 | 73,403 | 2,980 | 23.90 s | 30.85 s | 20.32 / 19.98 / 20.30 Hz | 20.54 Hz |
| vox1 (eval) | 33,055 | 33,055 | 22,496 | 1,251 | 20.78 s | 30.02 s | 20.35 / 19.99 / 20.27 Hz | 20.43 Hz |

vox1 = lab_08's eval set exactly (same rows, sessions, speakers, mean clip; hidden 20.36 / 20.00 / 20.28 in lab_08 ->
2 passes leave the firing rate unchanged). vox2: augmented kinds even (babble 89,662 / noise 89,270 / reverb 89,677 /
reverb+noise 90,063), 0% silent. Mean clip 23.90 s vs lab_08's 21.06 s (all windows: more full 30 s windows).

Flattened for upload: the 114 npz hard-linked into `outputs_w1_flat/` (no extra disk). Note for the dataset: a new
Kaggle dataset version replaces the file list, so the wave 2 update must hold wave 1 + wave 2 together (lab_08's 30 s
files stay in v30, pinnable via `kernels/dataset_v30_sizes.json`).

Next (the user's go): upload `outputs_w1_flat/` as a new version of `qphulong/vox1and2-fingerprints-tripletstdp`.

## 2026-11-25 — wave 1 uploaded (user: "i uploaded them, please check")

The user uploaded the 114 npz of `outputs_w1_flat/` as **version 31** of `qphulong/vox1and2-fingerprints-tripletstdp`
(02:25 UTC). Checked with the API: status ready, 114 files, names and byte sizes equal to the local files, 7.40 GB.
v31 holds only lab_09 wave 1 (P2_s0/1/2); lab_08's 30 s files stay in v30. Sizes written to
`kernels/dataset_v31_sizes.json` (pin with `build_ann_notebook.py --data-version 31`).

Next (the user's go): wave 2 launch (`kernels/schedule_L9_w2_draft.json`, 34 sessions).

Local copy cleaned (user: "clean the local dataset first"): the 114 wave 1 npz deleted (`outputs_w1/*/fp_*.npz`
and the `outputs_w1_flat/` links; 6.9 GB), now on Kaggle as v31 with sizes in `kernels/dataset_v31_sizes.json`.
Kept: each folder's summary.json, calibration json and fullscale.py (as lab_08's outputs_w6). For the wave 2 upload the
new version must keep v31's files (Kaggle's "new version" keeps existing files if not removed) or wave 1 is
re-downloaded.

## 2026-11-25 — wave 2 launched (user: "wave 2 go")

`launch.py --schedule kernels/schedule_L9_w2.json` (= the draft with push times; same flags as wave 1), pushed
09:35-10:08 one per minute, none late, no halt (log `kernels/launch_L9_w2.log`). Versions: qphulong vox2 01-05 2/2
v128-132 · phlongquan 06-08 2/2, 09 2/3 + 3/3 v109-113 · phulongquan02 10-12 2/2, 13 2/3 + 3/3 v108-112 ·
quanphulong03 14-15 2/2, 16 2/3 + 3/3, 17 2/2 v101-105 · selenajexin 18-22 2/2 v99-103 · jexinselena 23-24 2/2, 25 2/3
+ 3/3, 26 2/2 v103-107 · jselena 27-30 2/2 v93-96.
`watch_sessions.py --log kernels/launch_L9_w2.log` after the last push (`results/logs/watch_w2_start.txt`): **34 / 34
RUNNING, all printing, 0 failed**; own etas 2.5-5.7 h left.

## 2026-11-25 — wave 2 complete, downloaded + verified ALL OK (user: "they done, please check and download")

`watch_sessions.py --log kernels/launch_L9_w2.log` (`results/logs/watch_w2_done.txt`): **34 / 34 COMPLETE**, 0 failed.
`fetch_outputs.py --set L9_w2 --out outputs_w2` (new set from `kernels/schedule_L9_w2.json` + `kernels/launch_L9_w2.log`,
log `kernels/fetch_L9_w2.log`): 34 complete, 0 problems, 102 npz, 6.9 GB (gitignored).
`verify_outputs.py outputs_w2/*` (`results/logs/verify_L9_w2.log`): **ALL OK**, 102 / 102 files without problems,
calibration identical in all 34 folders and byte-identical to wave 1's.

| | rows | clean | sessions | speakers | mean clip | longest | hidden (s0 / s1 / s2) | input |
|---|---|---|---|---|---|---|---|---|
| vox2 wave 2 | 563,316 | 187,772 | 77,077 | 3,132 | 23.88 s | 30.85 s | 20.31 / 20.00 / 20.30 Hz | 20.55 Hz |
| vox2 wave 1 + 2 | 1,101,324 | 367,108 | 150,480 | 6,112 | | | | |

Wave 2 augmented kinds even (babble 94,044 / noise 93,675 / reverb 94,000 / reverb+noise 93,825), 0% silent.
Whole-shard check (wave 1 + 2): every vox2 shard has a complete part set (h1of2+h2of2 or h1..h3of3; shard 31 whole),
200 speakers per shard (shard 31: 112). vox2 totals equal lab_08 exactly on speakers (6,112) and sessions (150,480)
-> every session is present once; clean windows 367,108 = 1.66x lab_08's 220,672 (plan estimate ~357k).

Flattened for upload: the 102 npz hard-linked into `outputs_w2_flat/`; no name collides with v31's 114.
Next (the user's go): new version of `qphulong/vox1and2-fingerprints-tripletstdp` = v31's 114 files kept + these 102
(216 files, ~14.3 GB).

## 2026-11-25 — full dataset on Kaggle as v32 (user: "check the uploaded dataset")

`qphulong/vox1and2-fingerprints-tripletstdp` **version 32**: status ready, 216 files = v31's 114 (wave 1) + wave 2's
102, names and byte sizes all equal to the expected list, 14.71 GB. Sizes in `kernels/dataset_v32_sizes.json`
(pin with `build_ann_notebook.py --data-version 32`). This is the complete lab_09 extraction: vox2 31 shards (all parts),
vox1 dev 01-07.

## 2026-11-25 — step 7 backend smoke pushed (user: "smoker be test push")

qphulong `ann-backend-triplet-fingerprints` **v107** (code@b22dd36, T4, data v32 pinned, sizes checked in the notebook),
two `--smoke` runs in one session (load everything, 2 epochs on 40k random rows, eval on full vox1; not a result):
1. arm A: `--version P2_s0 --join P2_s1,P2_s2 --k-subset 2`. Check: arm-A clean windows = lab_08's 220,672.
2. arm B load: `--version P2_s0 --join P2_s1,P2_s2` (all 1,101,324 vox2 rows). Check: peak RAM fits the T4
   (lab_08: 6.6 GB for 441k rows -> about 17 GB expected), the 3 networks' rows match, time per step.
`--per-session-epoch` cannot run under `--smoke` (backend assert); its epoch = lab_08's size by construction.
Status poll: `watch_v107.sh` -> `results/logs/watch_v107.txt`. v107 sat QUEUED, stopped by the user; repushed unchanged as **v108** (`watch_v108.sh`); v108 also stopped in the queue by the user -> **v109** (`watch_v109.sh`), RUNNING at once.

v109 ran (T4) but **ERROR after 10 min, before any training**: the pinned-data path (kagglehub HTTP download of
`.../versions/32`) got **404** on all 5 tries (`results/logs/backend_smoke_v109.log`). Local API check: the download
endpoint serves v30 (4.8 GB zip) and v31 (5.8 GB) but 404s v32 (14.7 GB; zip probably too large or not built). Fix in
`build_ann_notebook.py`: the dataset is now always attached in the kernel metadata (mounts the latest = v32), and the
pinned-data code uses that mounted copy when all 216 file sizes equal `kernels/dataset_v32_sizes.json` (HTTP only as
fallback). Rebuilt; repush waits for the user's go.
Pushed (user: "push it") as **v110** (`watch_v110.sh` -> `results/logs/watch_v110.txt`). v110 stopped in the queue by the user -> **v111** (`watch_v111.sh`). v111 stopped in the queue by the user -> **v112** (`watch_v112.sh`). v112 also stopped by the user -> moved to **phlongquan `ann-backend-triplet-fingerprints` v12** (same notebook, owner only; `watch_phl_v12.sh`). phlongquan v12 cancelled in the queue by the user (22:15:59 CANCEL_ACKNOWLEDGED); retry tomorrow (2026-11-26) on the user's go. Nothing is running on Kaggle.

Retry 2026-11-26 (user: "push smoke again"): rebuilt (code@2c9a245), pushed as **phlongquan v13**, RUNNING on first check (`watch_phl_v13.sh` -> `results/logs/watch_phl_v13.txt`).

### 2026-11-26 step 7 backend smoke PASSED (phlongquan v13, COMPLETE 08:21:55, ~6 min)
- Data: mounted v32, 216/216 file sizes match `kernels/dataset_v32_sizes.json` (mismatching 0); 72 files per network (65 vox2 + 7 vox1). No HTTP download.
- Arm A (`--k-subset 2`): 220,672 of 367,108 clean windows -> 441,344 of 1,101,324 train rows (clean + aug1). Count = lab_08's 220,672 as expected.
- Arm B (all): 1,101,324 train rows. Eval both: 33,055 rows, 1,251 speakers, 22,496 sessions (= lab_08).
- Join P2_s1/P2_s2: rows match in every file; input rate diff 0.00045/0.00048 (lab_08 logs 0.00046/0.00048, same).
- Peak RAM: arm A 19.0 GB, arm B 14.4 GB (T4 box has 31 GB). Load 173 s / 95 s.
- Speed 38 ms/step -> full-data epoch ~1.1 min (A, 1,724 steps) / ~2.7 min (B, 4,302 steps; per-session resampling not active in smoke, so real B epochs will be shorter).
- Smoke EER (40k rows, 2 epochs, meaningless as a result): A 0.1771, B 0.1822; both learning.
- Log + histories in `results/smoke_phl_v13/`.
Next: step 7 proper (backends A and B x 3 seeds), push needs user's go; A/B pass rules still to be confirmed by the user.

## 2026-11-26 — step 7 pushed (user: "push step 7, rules ok")
Rules confirmed by the user: **A passes** if best EER within 0.003 of lab_08's 0.0698; **B wins** if its 3 best EERs
are all below A's 3 (no overlap). Settings = lab_08 v92 (40 epochs, defaults) + arm flags; one session per backend
seed, A then B in the same session (same machine for the pair). Dataset v32 (mount, sizes checked), code@18821c3.
- A: `--version P2_s0 --join P2_s1,P2_s2 --k-subset 2 --seed S`; B: same with `--per-session-epoch 2` instead of `--k-subset 2`.
- seed 1234 qphulong **v113**, seed 1235 phlongquan **v14**, seed 1236 phlongquan **v15**; all RUNNING at 08:27.
- Watcher `watch_step7.py` -> `results/logs/watch_step7.txt` (per version, never cancels).
Shuffled control + leak check on B follow, after these results, on the user's go.

## 2026-11-26 — step 7 result: A PASSES, B WINS (new best 0.0679 ± 0.0003)
All 3 sessions COMPLETE (01:25-03:13 UTC, ~1.8 h each); v32 mount 216/216 sizes OK in all; arm A 220,672 clean /
441,344 rows in all; arm B 1,101,324 rows, resampled to 441,344 rows per epoch (367,108 windows, 150,480 sessions);
eval 33,055 rows (= lab_08). Peak RAM A 19.0 GB, B 15.2 GB. Logs `results/step7/*.log.json`, summary `summary.json`.

| arm (3 backend seeds 1234/1235/1236) | best EER per seed | best mean ± sd | best epoch | mean ep 10-39 | final |
|---|---|---|---|---|---|
| lab_08 (16 passes, k<=2, 1 copy) | 0.0690-0.0701 | 0.0696 ± 0.0006 | 20-28 | | 0.0703 ± 0.0004 |
| **A** (2 passes, lab_08's windows, copy #1) | 0.0709 / 0.0706 / 0.0705 | **0.0707 ± 0.0002** | 33 / 25 / 27 | 0.0720 | 0.0713-0.0717 |
| **B** (2 passes, all windows, 2 copies, resampled) | 0.0676 / 0.0680 / 0.0681 | **0.0679 ± 0.0003** | 33 / 35 / 29 | 0.0696 | 0.0678-0.0682 |

- **A: PASS** (0.0707 vs 0.0698, 0.0009 worse, inside the 0.003 margin). Note: A's 3 seeds all sit above lab_08's 3
  (no overlap), so 2 passes do cost about 0.001 EER on the same data; small, within the agreed margin.
- **B: WIN** (all 3 B bests 0.0676-0.0681 below all 3 A bests 0.0705-0.0709; gap 0.0028, ~10 sd). B is also below all
  of lab_08's 3 seeds (0.0690-0.0701) -> **new best system: 0.0679 ± 0.0003** (lab_08 0.0696). B's curve is also
  flatter at the end (final 0.0678-0.0682 vs best 0.0676-0.0681), i.e. more data -> less over-fitting.
- Seed noise covers only the backend (one STDP extraction).
Next (PLAN): shuffled-weights control + leak check on B, needs the user's go.

## 2026-11-26 — shuffled control + leak check on B (user: "push shuffled control and leak check")
- Shuffled control: phlongquan **v16** = B seed 1234 settings + `--shuffle-weights` (code@a56d462, v32), RUNNING 10:18.
  Pairs with v113's B (0.0676). Watcher `watch_shuf.py` -> `results/logs/watch_shuf_v16.txt` (fetches its checkpoint at the end).
- Leak check inputs (local, `leak_data/`, gitignored): v113's real-B checkpoint `best_P2_s0_join3_pse2.pt` (history best
  ep 33, 0.06755) fetched per version; the 21 vox1 npz of dataset v32 (`kaggle datasets download -f`), 21/21 sizes match
  `kernels/dataset_v32_sizes.json`. `leak_check.py` got `--version` (default F_sparse24 = old behaviour) for P2_s0.

## 2026-11-26 — shuffled control + leak check on B: CLEAN, gap 0.0832
**Shuffled control** phlongquan v16 COMPLETE (B seed 1234 + `--shuffle-weights`): best **0.1508** (ep 10), mean ep
10-39 0.1586, final 0.1625 (history in `results/step7/`). Real B, same seed (v113): 0.0676 -> **gap 0.0832**
(lab_08: 0.1519 / 0.0698, gap 0.0821; lab_06 0.0887). The weights carry the identity the backend uses, as in lab_08.
**Leak check** (`leak_check.py --data leak_data/vox1 --version P2_s0 --join P2_s1,P2_s2 --real v113_..._pse2.pt
--shuffled v16_..._pse2.pt`, CPU 7 min, `results/leak_check_B.json`, log `results/logs/leak_check_B.log`):
33,055 rows, 1,251 speakers, chance 0.162.
- A. shard decoding (held-out speakers): input rates 0.174, hidden 0.174, weights 0.170, input+hidden 0.171, embeddings
  0.168 (real) / 0.173 (shuffled) -> weights not above the input's own level: no session signature.
- B. re-scoring reproduces Kaggle (0.0676 / 0.1509 vs 0.1508). Real: same-shard impostors 0.0685, cross-shard 0.0674;
  shuffled 0.1527 / 0.1506 -> cross-shard pairs not easier: **no leak**. Per shard (real) 0.064-0.075.
**So B's 0.0679 ± 0.0003 (best seed 0.0676) stands as clean, the new best system.** Watcher note: `watch_shuf.py`'s
poll hung after 11:15 (v16 ended meanwhile); killed by PID, checkpoint fetched by hand.
`leak_data/` (gitignored: 3 checkpoints + 21 vox1 npz) kept until the user says.
Step 7 complete; lab_09 stays open (only the user closes it).

## 2026-11-26 — LAB CLOSED by the user ("close lab 9"), POSITIVE
| system (F_sparse24x3, 30 s windows, vox1 33,055 rows) | best EER (3 backend seeds) | shuffled | gap | leak |
|---|---|---|---|---|
| lab_08: 16 passes, <= 2 windows/session, 1 copy | 0.0696 ± 0.0006 | 0.1519 | 0.0821 | clean |
| lab_09 A: 2 passes, lab_08's windows | 0.0707 ± 0.0002 (PASS, rule <= 0.003 worse) | | | |
| **lab_09 B: 2 passes, all windows, 2 copies, per-session resampling** | **0.0679 ± 0.0003** (WIN, no overlap with A or lab_08) | 0.1508 | 0.0832 | clean |
- New best system = B. 2 passes cost about 0.001 EER on the same data; using every window gains about 0.003.
- Seeds vary the backend only (one STDP extraction).
**Cleanup (user: "clean up the local dataset"):** deleted the 102 wave-2 npz in `outputs_w2/` (all on dataset v32,
sizes checked equal first), `outputs_w2_flat/` (hard links) and `leak_data/vox1/` (21 npz from v32); about 7.3 GB freed.
Kept: summaries / calibration / per-session scripts in `outputs_w1/`, `outputs_w2/`; the 3 backend checkpoints in
`leak_data/backend/` (26 MB); smoke folders (23 MB). Full data = Kaggle dataset v32 (sizes in `kernels/dataset_v32_sizes.json`).

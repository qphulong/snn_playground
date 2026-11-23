# lab_08_fullscale_30s — diary

## 2026-11-20 — opened; plan and local smoke (user: "commit lab 7 and prepare lab 8, plan the launch and wait for my go")

Lab 7 committed (657f481, persist-mode variants + calibration). Lab 8 = lab_06's full-scale scripts copied unchanged.

Window counts on local VoxCeleb1 (7 shards), `fullscale.enumerate_shard`:

| window, k | fingerprints | pieces | pieces / fp | full windows | lengths (pieces: count) |
|---|---|---|---|---|---|
| w3 k3 (lab 6) | 47,549 | 121,616 | 2.56 | 72% | 1: 7,602 · 2: 5,827 · 3: 34,120 |
| w6 k1 | 22,496 | 86,355 | 3.84 | 37% | 1: 4,499 · 2: 3,140 · 3: 2,501 · 4: 2,128 · 5: 1,807 · 6: 8,421 |
| w6 k2 (plan) | 33,055 | 139,436 | 4.22 | 48% | 1: 5,293 · 2: 3,837 · 3: 3,130 · 4: 2,674 · 5: 2,343 · 6: 15,778 |
| w6 k3 | 39,123 | 171,918 | 4.39 | 53% | 1: 5,596 · 2: 4,094 · 3: 3,367 · 4: 2,904 · 5: 2,555 · 6: 20,607 |

(lab_06 wrote 125,546 pieces for w3 k3; today's count is 121,616 on the same rule. Not chased: compute estimates use
ratios of today's counts.)

Local smoke: `fullscale.py --version F_sparse24,F_sparse24_s1,F_sparse24_s2 --window 6 --per-session 2 --limit 40`
on vox1 dev_07 with `calibration/exc_w3` (15 s exc_scale): 40 fingerprints in 72 s on 4 workers, 0 failed;
`verify_outputs.py --local-root vox1:7=...dev_07`: ALL OK, picks identical, max 30.02 s, mean 19.21 s, hidden 21.49 /
20.76 / 20.88 Hz, input 21.56 Hz, 0% silent. Hidden a little above 20 Hz with the 15 s scale -> recalibrate on 30 s
windows in the Kaggle smoke.

Draft schedule `kernels/schedule_W6_draft.json` = lab 6's 38-row account/shard map, per_session 2, times = lab 6 placeholders (set at launch); `launch.py --dry-run` builds all 38 notebooks (WINDOW 6, PER_SESSION 2, code@f1b298c).
Plan: `PLAN.md`. Waiting for the user's go on step 3 (Kaggle smoke) and on the rules.

## 2026-11-20 — Kaggle smoke on 30 s windows passed (user: "go with the smoke", then "its done, please check")

qphulong `snnfp-vox2-s31-k2w6-smoke` v1 (code@f1b298c; vox2 s31, 200 windows x 2 (clean + aug), 3 networks together,
exc_scale null -> calibrated on 30 s windows of shard01): COMPLETE in 0.23 h, 400/400, 0 failed. Downloaded to
`outputs_smoke_w6/` (gitignored, 5 MB). `verify_outputs.py`: **ALL OK** (152 sessions, 8 speakers, every augmentation
kind, 0% silent, calibration identical in the three files).

- exc_scale on 30 s windows: seed 0 23.2378, seed 1 22.9153, seed 2 23.2378 (15 s, exc_w3: 23.2378 / 22.9153 /
  22.9153; the bisection lands on the same grid points, seed 2 one step up). Hidden 20.10 / 19.73 / 20.03 Hz, input
  19.94 Hz. Written to `calibration/exc_w6/` (`fix_exc.py --to exc_w6`), to ship in every session.
- Length on vox2 (200 windows of 8 speakers, not representative of the corpus): mean 17.78 s, max 30.72 s, 34% at
  full 6 pieces (lab 6's smoke on the same shard: 11.92 s mean). So about 1.5x lab 6's audio per fingerprint here.
- Time: 3.62 s per fingerprint per worker = 0.204 s per audio second (lab 6 smoke 0.342; that smoke was one short chunk
  with idle workers at its end, so not taken as a speed-up). Estimate kept on compute = pieces: 1.15x lab 6 ->
  largest vox2 session about 8.2 h x 1.15 = **about 9.4 h** (inside the 11.3 h stop; a smoke-rate estimate is lower).
  No shard splits needed.

Next: step 4 (wave of 38) needs the user's go.

## 2026-11-20 — wave of 38 launched (user: "go, launch them all")

`launch.py --schedule kernels/schedule_W6.json --per-session 2 --window 6 --together --versions F_sparse24
F_sparse24_s1 F_sparse24_s2 --calibration calibration/exc_w6/*.json`, code@66eec97, pushed 09:05-09:42 one per minute,
none late, no halt (log `kernels/launch_W6.log`, `kernels/PUSH_LOG.md`). Versions (`fetch_outputs.py` set `W6`):
qphulong vox2 01-05 v118-122 · phlongquan 06-10 v99-103 · phulongquan02 11-15 v98-102 · quanphulong03 16-20 v91-95 ·
selenajexin 21-25 v89-93 · jexinselena 26-30 v93-97 · jselena vox2 31 v83, vox1 01-04 v84-87 · longquanph vox1 05-07
v60-62. At 09:42 every account's latest version RUNNING. Expected end: largest vox2 shard about 9.4 h after its push.
Check at about 10:00 (`watch_sessions.py --log kernels/launch_W6.log`, copied from lab_06): **38 / 38 RUNNING, all
printing, 0 failed fingerprints**; the vox1 sessions all mounted. Each session's own eta after its first 1-3 chunks: vox2
3-8.6 h left (largest: shard25 v93, shard13 v100, shard16 v91, shard09 v102, about 8.5-8.6 h left, so about 9 h in
all), vox1 1.5-2.5 h.

## 2026-11-21 — wave W6 complete, downloaded, verified ALL OK (user: "they done, please check status and download")

`watch_sessions.py --log kernels/launch_W6.log`: **38 / 38 COMPLETE**. Download (`fetch_outputs.py --set W6 --out
outputs_w6`, gitignored; log `kernels/fetch_W6.log`): unstable internet, dropped connections retried by the script; at
vox1 dev_04 one file stalled at 8 MB for 6 min, so the run was stopped and rerun with `--only vox1 --shards 4 5 6 7`
(finished folders skipped, fresh links). Result: 38 folders, 114 npz, 5.8 GB.

`verify_outputs.py outputs_w6/* --local-root vox1:6=... vox1:7=...` (`results/logs/verify_W6.log`): **ALL OK**, 114/114
files without problems, calibration identical in all 38 folders for all 3 seeds (= exc_w6), picks identical to a local
enumeration on vox1 dev_06 (5,365) and dev_07 (1,369).

| | rows | clean | sessions | speakers | mean clip | longest | hidden (s0 / s1 / s2) | input |
|---|---|---|---|---|---|---|---|---|
| vox2 (train) | 441,344 | 220,672 | 150,480 | 6,112 | 21.06 s | 30.85 s | 20.36 / 20.03 / 20.34 Hz | 20.47 Hz |
| vox1 (eval) | 33,055 | 33,055 | 22,496 | 1,251 | 20.78 s | 30.02 s | 20.36 / 20.00 / 20.28 Hz | 20.43 Hz |

vox1 rows = exactly the plan's count (33,055); 0.0% silent everywhere. Against lab 6 (W3): vox2 rows 0.69x (635,050),
vox1 0.70x (47,549), same sessions and speakers; mean clip 21.06 / 20.78 s vs 12.74 / 12.59 s = **1.65x the audio per
fingerprint** (plan: 1.65x). Size 2.05 GB per seed vs lab 6 about 2.8.

Next: step 6, the user uploads `outputs_w6/` as a new version of the fingerprint dataset; then step 7 (backend smoke).

Flattened for upload (user: "flattern the files so i can upload them in 1 go"): the 114 npz hard-linked into
`outputs_w6_flat/` (gitignored, no extra disk), as lab 6's `outputs_w3_flat/`: 38 per seed, 21 vox1 + 93 vox2; file names
already unique (`fp_<version>__<corpus>__<shard>.npz`), the backend globs `fp_<version>__<corpus>__*.npz`.

## 2026-11-22 — dataset uploaded (user: "i uploaded them, please check")

The user uploaded the 114 npz of `outputs_w6_flat/` as a NEW VERSION of `qphulong/vox1and2-fingerprints-tripletstdp`
(03:01 UTC). Checked: status ready, 114 files, names and byte sizes equal to the local files, 6.15 GB. The latest version
holds only the 30 s window files; lab 6's 15 s files (same names) live in the previous version (pin it for option B /
reruns of v86 / v87).

## 2026-11-22 — backend smoke on 30 s windows passed (user: "smoke test go", then "push smoke test again")

v88 (code@b8813b8) sat QUEUED 20 min with no T4; the user cancelled it. Repushed unchanged as qphulong
`ann-backend-triplet-fingerprints` **v89** (real + shuffled `--smoke` in one T4 session): RUNNING at once, COMPLETE in
6 min. 38 files per network found, all rows match across the 3 networks (vox2 and vox1); first load 241 s (cold
mount; second run 14 s); train 441,344 rows (smoke: 40,000, 5,920 speakers), eval 33,055 rows / 1,251 speakers / 22,496
sessions; W (4, 20, 72). **Peak RAM 6.6 GB** (lab 6: 9.0). **37 ms/step, about 1.1 min per full-data epoch** (1,724
steps; lab 6 1.5 min) -> 40 epochs well under 1.5 h per run. Smoke EERs (2 epochs on 40k rows, not a result): real
0.1736, shuffled 0.2110 (lab 6 smoke: 0.1806 / 0.2179). Output: scratchpad only.

Next: step 8, real and `--shuffle-weights` 40 epochs, settings = v86 / v87, needs the user's go.

## 2026-11-22 — full backend on 30 s windows: real 0.0698, shuffled 0.1519, gap 0.0821 (user: "push the 2 full be runs")

v90 / v91 sat QUEUED, the user stopped them; repushed unchanged as qphulong `ann-backend-triplet-fingerprints` **v92**
(real) / **v93** (`--shuffle-weights`), code@0a05107, settings = v86 / v87, 40 epochs each, both COMPLETE in 57 min,
peak RAM 7.2 / 7.2 GB. Logs pulled per version with `watch_sessions.read_log` (`kaggle kernels output <slug>/<N>` ignores
N and returns the latest version's files): `results/logs/backend_v92_real.log`, `backend_v93_shuffled.log`.

| run | best (epoch) | mean ep10-39 | final | rank-1 best |
|---|---|---|---|---|
| **v92 real, 30 s windows (mean 20.8 s)** | **0.0698** (28) | **0.0710** | **0.0703** | **0.835** |
| v93 shuffled, 30 s windows | 0.1519 (5) | 0.1633 | 0.1701 | 0.460 |
| lab 6 v86 real, 15 s windows (mean 12.6 s) | 0.0721 (22) | 0.0733 | 0.0723 | 0.806 |
| lab 6 v87 shuffled, 15 s windows | 0.1608 (5) | 0.1719 | 0.1783 | 0.427 |

Rules (PLAN.md, proposed before the runs; the user had not fixed them):
- real best < 0.0721, mean < 0.0733, final < 0.0723: **YES** on all three (-0.0023 / -0.0023 / -0.0020). Small: one
  backend seed per arm, seed noise at full scale not measured.
- gap shuffled - real (best) > 0.0887: **NO**, 0.0821 (-0.0066). Mean-gap 0.0923 (lab 6 0.0986), final-gap 0.0998
  (lab 6 0.1060): lower on every measure.
- leak check: not run yet.

Reading: 1.65x the audio per fingerprint lowered the real EER a little (-0.0023) and the rates-only control more
(0.1608 -> 0.1519, -0.0089). Real / shuffled best 0.45 -> 0.46: the weights' share relative to the control is about the
same. Real still improves until about epoch 28 and is flat after (0.0700-0.0705 over ep 26-39); shuffled peaks at ep 5
and overfits, as in lab 6. 0.70x training rows (441k vs 635k) worked against the 30 s run. Test clips are longer than
lab 6's, so the EER drop is partly the easier test, not only a better fingerprint.

Checkpoints: v92's `best_*.pt` cannot be fetched by the CLI (latest only = v93); the leak check needs a way to get it
(per-version output API, or a rerun) before step 9.

## 2026-11-22 — leak check on 30 s windows: CLEAN (user: "leak check")

Checkpoints fetched per version with `ApiListKernelSessionOutputRequest(version_label="v92"/"v93")` (the CLI's
`<slug>/<N>` form returns the latest only); v92's history says best ep 28, 0.0698 = the real run. Data: the 21 vox1 npz of
`outputs_w6_flat/` (bytes = the uploaded files). `leak_check.py --data outputs_w6_flat --join F_sparse24_s1,F_sparse24_s2
--real v92_... --shuffled v93_...` (CPU, 7 min) -> `results/leak_check_w6.json`, log `results/logs/leak_check_w6.log`.
33,055 rows, 1,251 speakers, chance 0.162.
- A. shard decoding on held-out speakers: input rates 0.174, hidden rates 0.173, weights 0.171, input+hidden 0.172,
  embeddings 0.165 (real and shuffled) -> weights not above the input's own level, embeddings at chance: no session
  signature.
- B. re-scoring reproduces Kaggle (real 0.0698, shuffled 0.1517 vs 0.1519). Real: all 0.0698, same-shard impostors 0.0706,
  cross-shard 0.0696; shuffled 0.1517 / 0.1536 / 0.1514 -> cross-shard pairs are not easier: no leak. Per shard (real)
  0.065-0.077.
So the 30 s system's 0.0698 stands as clean. `leak_data/` (gitignored, 2 checkpoints, 18 MB) kept until the user says.

## 2026-11-22 — option B launched, unattended (user: "ok push option B, can you do it without me watching")

2 more backend seeds (1235, 1236; v86 / v92 used 1234) for the 15 s and the 30 s systems, settings otherwise = v86 / v92.
- 15 s data = dataset version 29 (8.85 GB, lab 6's upload; version 30 = 30 s). Kernel metadata cannot pin a version
  (`/versions/29` refused at push), and kagglehub's in-Kaggle attach refuses new versions in pushed sessions (test
  `fp-dataset-pin-test` v1 ERROR). Working path (`fp-dataset-pin-test-http` v1): `DISABLE_KAGGLE_CACHE=true` ->
  kagglehub downloads the public dataset over HTTP (6.42 GB zip, 178 s), then **every one of the 114 file sizes is checked
  against `kernels/dataset_v29_sizes.json`** (listed by the API), else the notebook stops. `build_ann_notebook.py
  --data-version 29`; unpinned builds unchanged (diff = label only).
- `option_b.py push` + `watch` (nohup, log `results/logs/option_b_run.log`, state `kernels/option_b.json`): never
  cancels; when all have ended, pulls each log per version (also v86 and v92 as seed 1234) -> `results/option_b.json`.
- Pushed 16:46-16:50: phlongquan `ann-backend-triplet-fingerprints` v8 (15 s, seed 1235), v9 (15 s, 1236); qphulong
  v94 (30 s, 1235), v95 (30 s, 1236). All QUEUED at 16:51.

## 2026-11-22 evening — option B paused (Kaggle queue trouble)

No option B run finished. Pushed and cancelled by the user while queued (or just started):
phlongquan v8/v9 (15 s, seeds 1235/1236, data v29: queued 16:46–19:50, never started);
qphulong v94/v95, v96/v97 (30 s, seeds 1235/1236: cancelled in queue); v98 queued, v99 started and reached ep 0
(EER 0.1244; v92 ep 0 was 0.1275) before being cancelled. All recorded in kernels/option_b_cancelled.json.
State reset (kernels/option_b.json empty): to resume, `option_b.py push && option_b.py watch` relaunches all 4 runs
unchanged (needs the user's go).

### 2026-11-22 20:54 — option B 30 s retry, cancelled again in queue
Repushed only the 30 s runs (`option_b.py push w6`, new name filter): qphulong v100 (seed 1235), v101 (seed 1236). Both stuck in QUEUED; user cancelled them. Added to kernels/option_b_cancelled.json, state reset to `{}`. No option B results yet. Resume: `option_b.py push w6 && option_b.py watch` (30 s only) or `option_b.py push && option_b.py watch` (all 4), on the user's go.

### 2026-11-23 10:41 — option B result: seed noise, 15 s vs 30 s
Runs: 15 s (dataset v29, size check 114/114 OK) phlongquan v10 (seed 1235), v11 (1236) + lab 6 v86 (1234);
30 s (dataset v30 = current latest) qphulong v102 (1235), v103 (1236) + v92 (1234). Same settings otherwise, 40 epochs, all COMPLETE.

| vox1 EER | 15 s (1234 / 1235 / 1236) | mean ± sd | 30 s (1234 / 1235 / 1236) | mean ± sd | diff |
|---|---|---|---|---|---|
| best epoch | 0.0721 / 0.0715 / 0.0717 | 0.0718 ± 0.0003 | 0.0698 / 0.0701 / 0.0690 | 0.0696 ± 0.0006 | 0.0021 (3.0 %) |
| mean ep 10-39 | 0.0733 / 0.0730 / 0.0732 | 0.0732 ± 0.0001 | 0.0710 / 0.0712 / 0.0704 | 0.0709 ± 0.0004 | 0.0023 (3.1 %) |
| final (ep 39) | 0.0723 / 0.0718 / 0.0721 | 0.0721 ± 0.0003 | 0.0703 / 0.0707 / 0.0699 | 0.0703 ± 0.0004 | 0.0018 (2.5 %) |

- Backend seed noise is small: sd 0.0003-0.0006 on best EER (range ≤ 0.0011).
- 30 s beats 15 s on every metric with no overlap: worst 30 s seed (0.0701) < best 15 s seed (0.0715).
  Welch t 5.7 (best), 9.2 (mean 10-39); exact permutation p = 1/20 = 0.05 one-sided (the minimum possible with 3 vs 3).
- Caveat: seeds vary only the backend; each system has one fingerprint dataset (one STDP run), so this is backend noise, not STDP-run noise.
- Logs: results/logs/backend_<run>_<owner>_v<N>.log; numbers: results/option_b.json.

## 2026-11-23 — lab_08 CLOSED (user: "commit, clean up and close lab 8 30s fullscale")

Verdict: **POSITIVE on EER, gap rule missed.** Best system is now F_sparse24x3 on 30 s windows (w6 k2), full scale.

| vox1 EER | best | mean ep 10-39 | final | shuffled best | gap |
|---|---|---|---|---|---|
| **30 s windows, real (v92; 3 backend seeds 0.0696 ± 0.0006)** | **0.0698** | **0.0710** | **0.0703** | 0.1519 (v93) | 0.0821 |
| 15 s windows, real (lab 6 v86; 3 seeds 0.0718 ± 0.0003) | 0.0721 | 0.0733 | 0.0723 | 0.1608 (v87) | 0.0887 |

- Rules (proposed before the runs): beat 0.0721 / 0.0733 / 0.0723: YES on all three. Gap > 0.0887: NO (0.0821).
  Leak check: CLEAN. As in lab 6, the improvement is accepted and the gap rule lets slide: the shuffled control
  improves too (0.1608 -> 0.1519), real / shuffled stays about the same (0.45 -> 0.46).
- Option B: across 3 backend seeds the 30 s and 15 s sets do not overlap on best, mean ep 10-39 or final
  (permutation p = 1/20, the minimum for 3 vs 3). The gain is small (about 3 %).
- Limits: one STDP run (one fingerprint dataset) per system, so STDP-run variation is not measured; windows are
  about 21 s of speech on average, not 30 (48 % full); test-clip length is part of the gain and is not separated.
- Open (for later, user decides): ablations of the best system; STDP-run repeats; whether still longer windows help.

Cleanup: deleted the local fingerprint npz (outputs_w6/**/*.npz and the hard-linked outputs_w6_flat/, 5.8 GB;
all 114 files checked equal in size to Kaggle dataset qphulong/vox1and2-fingerprints-tripletstdp v30 first),
leak_data/ (v92/v93 checkpoints, 17 MB), __pycache__, two empty logs of the cancelled v100/v101.
Kept: outputs_w6/ calibration + summary JSON and fullscale.py per wave (2.6 MB), outputs_smoke_w6/ (5 MB), results/.
New: kernels/dataset_v30_sizes.json, so v30 can be pinned later with `build_ann_notebook.py --data-version 30`.

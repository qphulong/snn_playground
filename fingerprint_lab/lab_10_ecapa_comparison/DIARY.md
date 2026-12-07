# lab_10_ecapa_comparison diary

## 2026-11-30 — lab opened

User: "use input co-activation for C2, open lab 10". The professor asked for ECAPA on the same protocol as the SNN and
"how much SNN is smaller than ECAPA"; the user chose a full comparison lab instead of a single run.

Agreed in discussion (PLAN.md):
- Arms S (lab_09 B, 0.0679), C1 (shuffled, 0.1508, have), C2 (same backend on input co-activation, no SNN),
  E1 (ECAPA C=1024 mel), E2 (ECAPA on our cochlea input), E3 (small ECAPA, backprop weights = our backend's).
- Metrics: accuracy (EER, minDCF, VoxCeleb1-O, length curve), size by kind (backprop / no labels / fixed), compute per
  stage per s of audio, wall time, training cost, labels needed; structural rows for 2-stage vs end-to-end.
- Weight counts include backprop weights for both systems (user).
- C2 definition = lab_07's C0 (rates + zero-lag co-activation, all pairs). Framing as recorded 2026-11-14: C2 says
  which encoding the same backend finds easier to use, not which holds more information.

Code copied (README). Open questions in PLAN.md section D; nothing runs before the user answers them.

## 2026-11-30 — preparation up to the real pushes (user: "freely prepare everything, even smoke push, but stop at real push")

Protocol defaults chosen by me (PLAN.md section D, each easy to change): ECAPA trains on S's rows with S's per-epoch
sampling, 40 epochs, batch 256, its own recipe inside (2 s crops, SpecAugment, Adam x 0.97); our augmentation; each
training row stores one third of its window (the window's 3 thirds over its clean + 2 corrupted rows; disk ~110 GB
instead of ~330 GB); C2 on the full B data; E3 C = 184; no length curve or Vox1-O in this lab.

**Step 1, complexity, local** (`complexity.py` -> `results/complexity.json`; this CPU, 1 thread, 8 vox1 30 s windows):

| | S (3 SNNs + backend) | E1 ECAPA C=1024 | E3 ECAPA small (C 184) |
|---|---|---|---|
| backprop weights | 634,881 (backend only) | 15,444,544 | 652,879 |
| no-label (STDP) weights | 5,760 | 0 | 0 |
| AAM classifier (training only) | 1,564,672 (256-d) | 1,173,504 (192-d) | 1,173,504 |
| fixed | routing 5,760 + inhibition 1,656 + cochlea 1,344 coefficients + ZCA 420 | mel filterbank | mel filterbank |
| front end, MAC per s of audio | 23.2 M (cochlea 20.5 M) | 3.3 M | 3.3 M |
| encoder, per s of audio | 1.13 M SNN events (2 passes: 0.25 M in->hid, 0.07 M inhibition, 0.50 M STDP updates, 0.30 M neuron updates) | 1,403 M MAC | 51 M MAC |
| backend, MAC per embedding | 2.14 M | (in encoder) | (in encoder) |
| wall time per 30 s window, 1 thread | decode 0.33 + cochlea 0.90 + rest of encoder 0.66 + SNN 0.43 + backend 0.005 = 2.32 s | decode 0.33 + mel 0.02 + ECAPA 1.29 = 1.64 s | 0.43 s |

Input 1,766 spikes/s, hidden (all 72) 1,525 spikes/s. The SNN step does ~1,200x fewer operations than ECAPA C=1024's
encoder, but our front end costs ~7x the mel's, and on one CPU thread S is slower per window (2.32 vs 1.64 s): the
unoptimised cochlea + encoder (1.56 s) dominate. Analytic counts are stated in the json.

**S with minDCF** (`s_rescore.py` -> `results/s_rescore.json`; lab_09 vox1 fingerprints from dataset v32, 21 files,
sizes match; best checkpoints v113 / phlongquan v14 / v15): EER reproduces Kaggle exactly (0.0676 / 0.0680 / 0.0681,
0.0679 ± 0.0003); **minDCF p 0.01 0.528 ± 0.004, p 0.05 0.367 ± 0.003**; rank-1 0.839-0.841.

**Code (local checks all pass):**
- `features10.py`: one pass per lab_09 row (same rows, seeds, babble pool, corruption): cochlea once, then C0 from
  P2_s0's input layer (1 frozen pass, 10 ms bins) in fingerprint npz format (weights (N, 4, 20, 80), in_idx = the
  SNN's), and zca / log-mel frames (lab_02_ceiling layout). Checks: input spike counts identical to lab_09's
  fullscale.py on the same 6 vox1 windows; zca and mel frames identical to lab_02_ceiling features.py; C0 symmetric,
  diagonal 1; thirds 0/1/2 once per window. Local time 0.78x lab_09's extraction on the same 80 windows.
- `ann_backend.py`: `--version C0` (family F), minDCF in verify (checked against a direct threshold sweep), seed in
  the output tag. Local CPU run on C0 data: 0.64M weights, 80 tokens x 161 features.
- `ecapa10.py`: E1 / E2 / E3, S's per-session epoch sampling (ann_backend.window_table / epoch_rows), whole-window
  eval, minDCF, cost record, resume (tested: epoch, optimiser, LR continue).
- builders: `build_features_notebook.py`, `build_ecapa_notebook.py`, `build_ann_notebook.py` (--dataset /
  --kernel-sources); `make_schedule.py` (= lab_09's 72 rows, est = lab_09 real hours x 0.85), `launch.py` (features
  notebooks), `fetch10.py`, `verify10.py`, `flatten10.py`, `prepare_gpu_round.py`.

**Kaggle smokes** (user allowed smoke pushes; all qphulong; kernels/PUSH_LOG.md):
- `l10feat-vox2-s31-smoke` v1 (40 windows x 3): OK. Census 5,548 windows / 2,389 sessions; 120 rows, 0 failed,
  20.0 Hz input; 2.9 s/row/worker (lab_09 on this shard 3.7) -> schedule factor 0.85 holds.
- `l10feat-vox1-s07-smoke` v1 (40 windows): OK. Output identical to the local run (C0, in_counts, zca exact; mel
  differs by 1 quantisation step in 0.0003% of values, torch version).
- `l10-ecapa-smoke` v1 (T4, 300 steps each on the smoke rows): all 3 arms run. C=1024 batch 256: 440-480 ms/step,
  5.6 GB GPU, no data wait; small: 80 ms/step, 1.0 GB. GPU embedding of a 30 s window (batch 32): 10 ms (C=1024),
  1.5 ms (small). -> full epoch ~13 min train + ~6 min eval (C=1024), ~3 min (small). Smoke EER 0.5 (1 training
  speaker, meaningless); minDCF printed 99 there (NaN embeddings) -> now NaN.
- `ann-backend-triplet-fingerprints` v114 (C2 backend smoke): sat QUEUED for a GPU, then status CANCEL_ACKNOWLEDGED
  (stopped, not by me; no output). Not re-pushed. The C2 backend itself is tested locally on CPU; the real run reads the
  uploaded dataset like lab_09's backends, so only the smoke-only kernel-output path is untested.
- C2 backend smoke re-pushed (user): v115 and v116's first attempt stopped by the user in the queue; v116 ran but
  found only the vox2 npz (smoke data link bug, fixed cb914a4); **v117 COMPLETE**: C0 files linked (vox2 120 rows, vox1
  40), 0.64M weights, 80 tokens x 161 features, 2 epochs, EER / minDCF printed (smoke values meaningless: 1 training
  speaker), output best_C0_s1234.pt + history (seed in the tag), peak RAM 1.6 GB. All smokes passed.

Ready-to-push list with costs: PLAN.md section F. Nothing real pushed.

## 2026-11-30 — feature wave 1 launched (user: "launch feature wave 1")
`make_schedule.py --wave w1 --start 21:35`, `launch.py --schedule kernels/schedule_L10_w1.json` (log
`kernels/launch_L10_w1.log`): 38 pushes 21:35-22:12 (local time), one per minute, none late, no halt. Notebooks = each
account's prepare-fingerprint notebook (qphulong v133-137, ..., jselena v97-101, longquanph v66-68).
`watch_sessions.py --log kernels/launch_L10_w1.log` (`results/logs/watch_w1_start.txt`): **38 / 38 RUNNING, ok**, 0 failed
rows so far; remaining-time estimates at 15-25 min in: vox2 parts 1.9-4.2 h, vox1 shards 0.1-0.9 h (within the schedule's
estimates). Next: download + verify after it finishes; wave 2 on the user's go.

## 2026-12-01 — wave 1 finished (37 / 38), first half downloaded and verified
Checked 08:17: 37 sessions finished with all 15 output files. quanphulong03 v106 (vox2 shard16 1/3) printed "done"
after 3.57 h (52 / 52 chunks, 15,507 rows, 0 failed), then went silent (no heartbeat) while Kaggle still shows
RUNNING and lists no output files; at 09:37 it was 707 min up, still the same. 12 h limit ~09:45.
Disk: the real free space is the Windows C: drive (58 GB; the WSL disk lives on it), not WSL's 777 GB. Wave 1 outputs
= 56.1 GB (`fetch10.py --list`, real sizes now). User: download half and verify. `fetch10.py --rows 1-20` (vox2
shards 1-20 without 16, 19 sessions, 29 GB in outputs_w1/) -> `verify10.py`: **19 folders ALL OK**
(results/logs/fetch_w1_rows1-20.log, verify_w1_rows1-20.log). C: now 41 GB free. Rows 21-38 (18 sessions, ~25 GB)
still on Kaggle.
Shard16 (v106): stopped by Kaggle's 12 h limit (CANCEL_ACKNOWLEDGED) and its output was saved (15 files, 1.5 GB).
User: download + verify -> `fetch10.py --rows 16-16`, `verify10.py outputs_w1/*`: **20 folders ALL OK** (rows 1-20 of
wave 1 complete locally; results/logs/verify_w1_rows1-20_with16.log). No re-push needed. C: 40 GB free.
Flattened (user: "flatten so i can upload in 1 go"): `flatten10.py outputs_w1/* --dest upload --one lab10-features-w1a`
(new --one: C0 + mel + zca in one folder, hard links, no extra disk): 220 files (20 parts x 11), 32.2 GB, no credentials.
Upload 1 / 4 (user, web UI, old files deleted): `qphulong/vox1and2-fingerprints-tripletstdp` **v33** = the 220 files of
upload/lab10-features-w1a (vox2 shards 1-20 part 1, 32.2 GB); checked: names and byte sizes identical to local, nothing
extra. lab_09 fingerprints stay in v32. Plan (user): 4 uploads (2 per wave), upload 1 replaces, uploads 2-4 append.
Wave 1 second half (user go): local batch 1 deleted; `fetch10.py --rows 21-38` (vox2 shards 21-31 + vox1 dev_01-07,
18 sessions) -> `verify10.py`: **18 folders ALL OK** (incl. vox1 / vox2 speakers disjoint). Flattened to
upload/lab10-features-w1b (--one, metadata file removed) for upload 2 (append).
Upload 2 / 4 (user, append): dataset **v34** = 418 files, 57.6 GB: all 198 batch-2 files with identical byte sizes + the
220 of v33 kept; 38 fp_C0 npz (= all wave-1 sessions), 77 vox1 files, nothing from lab_09. Wave 1 complete on Kaggle.

## 2026-12-01 — feature wave 2 launched (user: "delete the local files and launch feature wave 2")
Local batch 2 deleted (C: 41 GB free). `make_schedule.py --wave w2 --start 19:15`, `launch.py` (log
`kernels/launch_L10_w2.log`): 34 pushes 19:15-19:48, none late, no errors. `watch_sessions.py`
(`results/logs/watch_w2_start.txt`, 10-33 min in): **34 / 34 RUNNING, ok**, every session producing chunks, 0 failed rows.
2026-12-02 08:11: wave 2 all 34 finished (15 files each, 52.6 GB; rows 1-17 25.7 GB, 18-34 26.9 GB). User: download first
half + verify -> `fetch10.py --schedule kernels/schedule_L10_w2.json --rows 1-17` (vox2 shards 1-15 part 2, 17 sessions)
-> `verify10.py`: **17 folders ALL OK** (results/logs/verify_w2_rows1-17.log). C: 41 GB free.
Flattened to upload/lab10-features-w2a (187 files = 17 x 11, 25.7 GB, metadata removed) for upload 3 (append).
Upload 3 / 4 (user, append): dataset **v35** = 605 files, 83.2 GB: all 187 batch-3 files, byte sizes identical; 418 of v34 kept (55 fp_C0 = 38 + 17).
Wave 2 second half (user go): local batch 3 deleted; `fetch10.py --rows 18-34` (17 sessions) -> `verify10.py`:
**17 folders ALL OK**. Coverage: dataset v35 + this batch = exactly lab_09's 72 parts (none missing, none extra).
Flattened to upload/lab10-features-w2b for upload 4 (append).
Upload 4 / 4 (user, append): dataset **v36** (public) = **792 files, 110.2 GB**: all 187 batch-4 files, byte sizes identical;
all 72 lab_09 parts present (none missing / extra), 72 fp_C0 npz, 10 frame files per part. Feature data complete on
Kaggle. Next: GPU builders -> this dataset (not the 3 lab10-* names), then GPU round 1 on the user's go.
GPU builders -> the one dataset (user: "do 1 and 2"; local batch 4 deleted): build_ecapa_notebook DATASETS (mel80, zca80)
and prepare_gpu_round C2 now mount qphulong/vox1and2-fingerprints-tripletstdp (v36). Rounds 1 and 2 rebuilt (not pushed).
Dry run of the notebooks' data cells on an empty copy of v36's 792 file names: E1 / E2 find 65 train parts + 7 eval
shards with every per-part file; C2 finds 65 vox2 + 7 vox1 fp_C0 npz.

## 2026-12-02 19:35 — GPU round 1 pushed (user go)
8 pushes, 8 accounts, notebook `ann-backend-triplet-fingerprints` (public; new on 6 accounts = v1, qphulong v118, phlongquan v17), data = dataset v36.
E1 mel80 c1024 seeds 1234/1235/1236 on qphulong/phlongquan/phulongquan02; E2 zca80 c1024 same seeds on quanphulong03/selenajexin/jexinselena; E3 small 3 seeds on jselena; C2 (C0, per-session-epoch 2) 3 seeds on longquanph. Stop at 11.5 h.
Check at +3 min: 5 running (4 found 65 train parts + 7 eval shards and are loading frames), 3 queued (selenajexin, jselena, longquanph).
20:15 — selenajexin, jselena, longquanph stayed QUEUED 35 min (never got a GPU); user stopped them, re-pushed (v2 each, `prepare_gpu_round.py --only`). All 3 RUNNING within 1 min and reading v36 (65 train parts, 7 eval shards). All 8 round-1 sessions now running.

## 2026-12-03 09:36 — GPU round 1 ended: 8/8 COMPLETE (read from session logs; outputs not downloaded yet)
Best vox1 EER over epochs (evaluated on vox1 itself, as for S), seeds 1234 / 1235 / 1236:
- **C2 finished**: 0.0626 / 0.0622 / 0.0625 (ep 33/31/29; mean 0.0624 ± 0.0002; rank1 0.861-0.863; 0.64M params, 80 x 161 input). **C2 beats S** (0.0676 / 0.0680 / 0.0681), no overlap, gap 0.0055. "S vs C2: encoding easier to use than the raw input" (PLAN) is NOT supported.
- **E3**: 0.0328 / 0.0328 finished (40 ep); s1236 stopped after ep 11 (best 0.0461 so far). ~7.5 min/epoch -> ~5 h per seed, not 2.2 h.
- **E1** (partial): 0.0186 (30 ep) / 0.0184 (32 ep) / 0.0192 (30 ep). **E2** (partial): 0.0262 (31) / 0.0254 (33) / 0.0259 (29). ~20-23 min/epoch including eval (eval 5-6 min).
- Round 2 needs 7 resumes: 6 x E1/E2 and E3 s1236 (28 epochs, ~3.5 h). prepare_gpu_round.py round 2 skips E3 (arch filter) -> must be added before the push. Remaining E1/E2 epochs 7-11 -> ~2.5-4.2 h each.
- `--only` rebuilt the notebooks of the other 5 accounts locally (label text only, never pushed); restored to the pushed copies.

## 2026-12-03 — round 1 downloaded and verified; E3 s1236 resumed (user go)
- `fetch_gpu10.py` -> `outputs_gpu_r1/` (git-ignored), 48 files 1.68 GB, every size = Kaggle's. `verify_gpu10.py`: 12 runs, 0 problems (code identical to this folder, weights finite, epochs contiguous, best = min EER of the history, ckpt history = json history, scores in the session log, resume state present).
- C2 minDCF p 0.01: 0.4951 / 0.4921 / 0.4981; p 0.05: 0.3413 / 0.3397 / 0.3434 (S: 0.528 ± 0.004 / 0.367 ± 0.003). C2 ahead of S on minDCF too.
- E3 finished seeds minDCF p 0.01 0.3184 / 0.3198, p 0.05 0.2013 / 0.2036.
- E3 s1236: jselena/l10-ecapa-cont v1 (private), pushed 09:45, resumed from epoch 12 of 40. `prepare_gpu_round.py` round 2 now includes it; `--only` no longer rebuilds other accounts.
- Round 2 for E1/E2: best_<tag>.pt of a resume only holds a NEW best; if none, the round 1 best is the one to keep.

## 2026-12-03 — is C2 a fair match to S? Yes on everything checked; two caveats
- Same: train 1,101,324 rows (734,216 augmented), 367,108 windows, 150,480 sessions, 6112 speakers, 441,344 rows/epoch; eval 33,055 rows, 1251 speakers, 22,496 sessions (session logs). Per-part row counts = lab_09 for all 72 parts (verify10 ALL OK). fullscale.py, snnfp/, calibration/exc_p2 byte-identical to lab_09 (same windows, corruption and noise seeds, cochlea, input layer). ann_backend.py differs only by minDCF, the C0 version name and the seed in the file tag. All run args equal except version / join / data path / stop-at. Seeds 1234-1236 both.
- Not checked: label-by-label equality of C0 rows vs lab_09 rows (the C0 files are only on Kaggle); counts + identical enumeration code only.
- Input shape: C2 80 tokens x 161 (0.64M params), S 72 x 161 (0.63M). C2's 80x80 is symmetric: 3,160 distinct values + 80 rates (own rate is a repeat). S: 5,760 weights + 80 + 72 rates.
- Not from epoch picking: mean ep 10-39 C2 0.0643/0.0640/0.0641 vs S 0.0695/0.0696/0.0698; final C2 0.0628/0.0624/0.0627 vs S 0.0678/0.0681/0.0682; seed 1234 C2 is ahead at every epoch looked at (0, 5, 10, 20, 30, 39).
- Caveats: (1) C0 is mean- and variance-normalised per neuron over the whole row (offline), S's weights are not -> C2 is not a plain "SNN minus STDP" ablation. (2) C0 uses all 80 x 80 pairs; S has 72 sparse-routed hidden neurons. C2 was not tuned; S was tuned over the earlier labs.
- lab_07's 5 s screen: nonlinear reader trio 0.1988 < C0 all 0.2098, lda the reverse; that lab stopped C0 as outside the claim. At full scale / 30 s C2 is ahead.

## 2026-12-03 13:55 — E3 finished (3 seeds), round 1 closed except the E1/E2 resumes
- jselena/l10-ecapa-cont v1 COMPLETE (3.46 h); `outputs_gpu_cont/jselena/` 5 files, sizes = Kaggle's, verify_gpu10 0 problems. Resume clean: epochs 0-11 identical to round 1, LR schedule identical to seed 1234's, loss/EER curve in line with the other seeds from ep 12 on.
- **E3 (40 ep, 0.653M backprop weights): EER 0.0328 / 0.0328 / 0.0340 = 0.0332 ± 0.0007; minDCF p 0.01 0.3225 ± 0.0060, p 0.05 0.2048 ± 0.0043; rank1 0.968** (best ep 38/39/39 = still falling slowly at the end of the cosine schedule). No overlap with S (0.0676-0.0681): E3 wins by 0.0347.

## 2026-12-06 22:30 — GPU round 2 pushed (user: "ok push them")
- `prepare_gpu_round.py --round 2 --push --only qphulong phlongquan phulongquan02 quanphulong03 selenajexin jexinselena`: 6 x <account>/l10-ecapa-cont v1 (private), code@7861625. E1 seeds 1234/1235/1236 on qphulong/phlongquan/phulongquan02, E2 seeds 1234/1235/1236 on quanphulong03/selenajexin/jexinselena; each resumes ckpt_<tag>.pt from its account's ann-backend-triplet-fingerprints round 1 output. Grep guard passed.
- 22:31: phlongquan RUNNING (resume path found, frames 70.2 GB built); other 5 QUEUED 1 min after push.
- 22:38: user stopped the 5 queued sessions in the web UI (CLI has no cancel; SDK cancel needs a session id the API doesn't return). Re-pushed `--only qphulong phulongquan02 quanphulong03 selenajexin jexinselena` -> v2 each.
- 22:40: phlongquan v1 resumed "epoch 32 done" (7 epochs left), 464 ms/step ~13.3 min/epoch train; phulongquan02 v2 RUNNING; qphulong, quanphulong03, selenajexin, jexinselena v2 QUEUED.
- 22:44: user stopped the 4 still-queued v2 sessions (CANCEL_ACKNOWLEDGED); re-pushed `--only qphulong quanphulong03 selenajexin jexinselena` -> v3. 22:45: qphulong v3 and selenajexin v3 RUNNING, quanphulong03 and jexinselena v3 QUEUED; phlongquan v1 at ep 32 step 688, phulongquan02 v2 running.
- 22:48: user stopped quanphulong03 + jexinselena v3 (queued); re-pushed -> v4. 22:49: ALL 6 RUNNING (phlongquan v1, phulongquan02 v2, qphulong v3, selenajexin v3, quanphulong03 v4, jexinselena v4). selenajexin (E2) 726 ms/step, 206 ms waiting for data -> ~20.8 min/epoch train.

## 2026-12-07 08:49 — GPU round 2 all 6 COMPLETE (from logs; not yet downloaded/verified)
- Resumed after: E1 s1234 ep 30, s1235 ep 32, s1236 ep 30; E2 s1234 ep 31, s1235 ep 33, s1236 ep 29. All ran to epoch 39 (last runs ended ~02:35 local).
- **E1 (C=1024, mel): EER 0.0174 (ep 39) / 0.0176 (38) / 0.0175 (38) = 0.0175 ± 0.0001; minDCF p0.01 0.170 / 0.175 / 0.170; rank1 0.990.**
- **E2 (C=1024, zca80): EER 0.0246 (39) / 0.0239 (38) / 0.0247 (38) = 0.0244 ± 0.0004; minDCF p0.01 0.253 / 0.242 / 0.249; rank1 0.978.**
- Every run beat its round 1 best, so each round 2 output holds a new best_<tag>.pt. E1 vs E2 no overlap.
- Downloaded (user go): `fetch_gpu10.py --out outputs_gpu_cont --slug l10-ecapa-cont --versions qphulong=3 phlongquan=1 phulongquan02=2 quanphulong03=4 selenajexin=3 jexinselena=4` -> 30 files, 1.58 GB, every size = Kaggle's. `verify_gpu10.py outputs_gpu_cont <logs>` (incl. jselena E3): 7 runs, 0 problems; each at epoch 40 with sched last_epoch 40, 6112 speakers; best/mindcf match the log lines above.
- Resume check: round 1 history (29-33 epochs) is an exact prefix of each round 2 history (40). Args identical except stop_at and resume; qphulong also differs in the dataset mount path (/kaggle/input/<slug> in round 1 vs /kaggle/input/datasets/qphulong/<slug>) — same dataset v36, Kaggle's mount layout.
- Final files for E1/E2 = outputs_gpu_cont/<account>/ (round 2 best beat round 1 in all 6).

## 2026-12-07 — lab_10 final table (all arms done, verified; mean ± sd over seeds 1234-1236, best epoch on vox1)
| arm | EER | minDCF p0.01 | minDCF p0.05 | rank1 | backprop weights | no-label weights | GPU training |
|---|---|---|---|---|---|---|---|
| E1 ECAPA C1024 mel | 0.0175 ± 0.0001 | 0.172 ± 0.003 | 0.104 ± 0.001 | 0.990 | 15.4M | 0 | 9.9-11.0 h/seed |
| E2 ECAPA C1024 zca80 | 0.0244 ± 0.0004 | 0.248 ± 0.005 | 0.152 ± 0.003 | 0.978 | 15.4M | 0 | 10.1-11.1 h/seed |
| E3 ECAPA C184 mel | 0.0332 ± 0.0007 | 0.323 ± 0.006 | 0.205 ± 0.004 | 0.968 | 0.65M | 0 | 3.9-4.0 h/seed |
| C2 backend on C0 | 0.0624 ± 0.0002 | 0.495 ± 0.003 | 0.342 ± 0.002 | 0.862 | 0.64M | 0 | ~74 s train/epoch |
| S backend on STDP | 0.0679 ± 0.0003 | 0.528 ± 0.004 | 0.367 ± 0.003 | 0.84 | 0.63M | 5,760 | same backend |
| C1 S shuffled (1 seed) | 0.1508 | – | – | – | 0.63M | – | – |
Ratios: E2/E1 EER 1.39 (input cost); S/E2 2.78 (same input, encoder + reader); S/C2 1.09; S/E3 2.05. All adjacent pairs no overlap.
C1 wording fix: C1 keeps each clip's own rates (shuffles only weights across speakers) -> it is "rates without matching weights", not "no speaker info"; PLAN.md overstated.

## 2026-12-07 — cochlea cost: option B parked for a future lab (user)
- Current cochlea (`snnfp/encoders.py`): 64 ERB gammatone IIR channels on every 16 kHz sample, float64 (20.5 M MAC/s), then only 25 ms / 10 ms frame power pooled to 20 bands is kept -> most per-sample work is discarded.
- **Option B (not done here, may try in another lab):** compute the same cochleagram from an FFT power spectrum x gammatone/ERB weight matrix (as mel is computed), ~mel cost (~3.3 M MAC/s vs 20.5 M). Output is close but NOT identical to the IIR filterbank -> needs re-extraction and re-running S (and C2 / E2) to show EER is kept. Out of scope for lab_10.
- (Option A = same maths, faster code — running-sum frame power instead of the ~600 MB (64, frames, 400) gather, faster filtering, channel parallelism — identical output, only changes wall time; not started, user's call.)

## 2026-12-07 — E4 added (user): ECAPA small on zca80 (S's input at E3's size)
- Why: S vs E4 = same input, same backprop-weight budget -> isolates STDP whole-clip code vs end-to-end frame-order training; E3 vs E4 = input cost at small size.
- `prepare_gpu_round.py --round 4`: jselena s1234, longquanph s1235, selenajexin s1236, one seed per account in a NEW private notebook l10-ecapa-e4 (no earlier output overwritten). ~4-5 h each; GPU left this week 26-30 h per account (API timeUsed matches the web UI; its "totalTimeAllowed 21600 s" is NOT the weekly 30 h quota — my earlier misread).
- Local CPU check: small_arch on zca80 -> C 184, 652,879 backprop weights (= E3); Transform zca80 (B, T, 20) -> (B, 80, T), embeddings (B, 192) finite.
- Smoke (allowed without go): qphulong/l10-ecapa-smoke v2, `--input zca80 --arch small --seed 1234 --smoke` on the REAL dataset v36 (300 steps x 2 epochs + full vox1 eval). Real push waits for the user's go.
- Smoke qphulong/l10-ecapa-smoke v2 COMPLETE (0.13 h): real v36 zca frames found (65 train parts, 1,101,324 rows; 7 eval shards, 33,055 rows; 6112 speakers, 441,344 rows/epoch = E2/S); C 184, 652,879 backprop weights; GPU peak 1.1 GB; 2 x 300 steps: EER 0.1613 -> 0.1448 (smoke values, only show it learns), minDCF/rank1/cost record written. Speed: cold cache 592 ms/step (506 waiting for data), warm 86-88 ms/step -> data-bound like E3 (E3 real: ~6 min train/epoch, 3.9 GPU h/seed); E4 estimate 4-6 h/seed. Ready for the real push (user's go).
- 11:07 E4 real push (user: "push E4 now"): `prepare_gpu_round.py --round 4 --push` -> jselena / longquanph / selenajexin l10-ecapa-e4 v1 (seeds 1234 / 1235 / 1236), code@2d8ea5a; all 3 RUNNING within 1 min, loading frames.

## 2026-12-07 — option A done: faster cochlea code, identical output (local only)
- `cochlea_fast.py` (snnfp/ untouched, stays = lab_09): gammatone filterbank as one numba loop (all 64 channels x 4 biquads per sample, channels innermost for SIMD, lfilter's direct-form-II-transposed arithmetic in its order, float64) with 25 ms / 10 ms frame power accumulated inside the loop as 2.5 ms block sums of squares -> the (64, N) filter output and the (64, 3001, 400) ~614 MB gather of encoders._frame_power are never built. Rest (20 bands, dB, ZCA, ON/OFF, 1 ms) = encoders' own functions.
- Exactness (3 windows, scratch): filterbank BIT-IDENTICAL; frame power rel diff <= 4e-15 (summation order); drive identical on 2/3 windows, 2 of 1.2 M values differ by 7e-12 on the 3rd; fingerprints of all 3 networks (weights, in / hid counts) identical on all 3.
- `complexity.py` now also times cochlea_fast and checks every window -> results/complexity.json `S.option_a`. Re-run (8 vox1 30 s windows, 1 thread): **drive identical on 8/8 (max abs diff 0), fingerprints identical 8/8. cochlea + rest of encoder 1.12 s -> 0.13 s (8.6x); S total per 30 s window 1.84 -> 0.85 s** (decode 0.31 + encoder 0.13 + current/SNN 0.40 + backend 0.015). Same re-run: E1 1.52 s (ECAPA 1.18), E3 0.40 s. (The re-run's original-code times are lower than the 2026-11-30 run: 1.84 vs 2.32 s, same machine, machine load.)
- Operation counts unchanged (same maths): front end 23.2 M MAC/s vs mel 3.3 M. Only wall time changes. No accuracy number changes.

## 2026-12-07 14:30 — E4 COMPLETE (3 seeds; from logs, not yet downloaded / verified)
- jselena / longquanph / selenajexin l10-ecapa-e4 v1, ~2.2 h each (2.5 min train + 0.8 min eval per epoch; far below my 4-6 h estimate).
- **E4 (ECAPA small C 184 on zca80, 0.653M backprop weights): EER 0.0413 (ep 39) / 0.0408 (39) / 0.0404 (38) = 0.0408 ± 0.0005; minDCF p0.01 0.404 / 0.397 / 0.392; rank1 0.945.** Still falling slowly at ep 39 (as E3).
- S 0.0679 / E4 0.0408 = 1.66x (same input, same backprop size); E4 / E3 = 1.23x (input cost at small size; full size E2 / E1 = 1.39x); C2 0.0624 vs E4 = 1.53x. All no overlap.
- Downloaded (user go): `fetch_gpu10.py --out outputs_gpu_e4 --slug l10-ecapa-e4 --versions jselena=1 longquanph=1 selenajexin=1` -> 15 files, 0.08 GB, sizes = Kaggle's (git-ignored). `verify_gpu10.py outputs_gpu_e4 <logs>`: 3 runs, 0 problems (40 epochs, sched last_epoch 40, 6112 speakers; best / minDCF p0.05 0.261 / 0.256 / 0.254 / rank1 match the logs).
- Same recipe as E3: arch_kw identical (C 184, 652,879 backprop weights), args differ ONLY in --input (mel80 -> zca80) besides stop_at. Training GPU time 1.68-1.72 h per seed (E3: 3.9 h incl. sharing one session for 3 seeds).

## 2026-12-07 — lab_10 final table incl. E4 (all verified; mean ± sd seeds 1234-1236, best epoch on vox1)
| arm | input | backprop W | EER | minDCF p0.01 | minDCF p0.05 | rank1 | GPU train h/seed | s per 30 s window, 1 CPU thread |
|---|---|---|---|---|---|---|---|---|
| E1 ECAPA C1024 | mel | 15.4M | 0.0175 ± 0.0001 | 0.172 | 0.104 | 0.990 | 9.9-11.0 | 1.52 |
| E2 ECAPA C1024 | zca80 | 15.4M | 0.0244 ± 0.0004 | 0.248 | 0.152 | 0.978 | 10.1-11.1 | ~1.6 (parts sum, not run) |
| E3 ECAPA C184 | mel | 0.65M | 0.0332 ± 0.0007 | 0.323 | 0.205 | 0.968 | ~1.3 (3.9 h / 3-seed session) | 0.40 |
| E4 ECAPA C184 | zca80 | 0.65M | 0.0408 ± 0.0005 | 0.398 ± 0.006 | 0.257 ± 0.004 | 0.945 | 1.7 | ~0.5 (parts sum, not run) |
| C2 backend on C0 | zca80 drive | 0.64M | 0.0624 ± 0.0002 | 0.495 | 0.342 | 0.862 | <1 | not measured |
| S backend on STDP | zca80 drive | 0.63M (+5,760 STDP) | 0.0679 ± 0.0003 | 0.528 | 0.367 | 0.84 | <1 | 0.85 (option A; 1.84 orig. code) |
| C1 S shuffled (1 seed) | | 0.63M | 0.1508 | – | – | – | | |
EER ratios: C1/S 2.22; S/C2 1.09; S/E4 1.66; C2/E4 1.53; E4/E3 1.23; E2/E1 1.39; E4/E2 1.67; E3/E1 1.90; S/E2 2.78; S/E1 3.88. All adjacent arms: no seed overlap.
Gap S -> E1 (3.88x) along S -> E4 -> E2 -> E1: encoding/reading method at equal input + size 1.66 x capacity 1.67 x input 1.39 (= 3.85). Via E3 instead: 1.66 x input 1.23 x capacity 1.90. Order-dependent split; each factor 1.2-1.9.

## 2026-12-07 — lab_10 CLOSED (user: "clean up and close lab 10")
**Verdict: POSITIVE on the main claim, with an honest size for the gap to ECAPA.**
- STDP weights carry speaker identity: S 0.0679 vs C1 (weights of another speaker) 0.1508 (2.2x).
- STDP ~ offline input co-activation C0 (C2 0.0624, 1.09x better) — consistent with STDP being a function of its input; STDP is local / online / spiking, C0 is offline.
- Same input (zca80) + same backprop budget (0.65M): end-to-end ECAPA small E4 0.0408 is 1.66x better than S; C2 shares most of it (1.53x) -> the cost is the label-free WHOLE-CLIP summary read by the backend, not STDP and not the cochlea.
- Gap S -> full ECAPA mel (3.88x) = method 1.66 x capacity 1.67 x input 1.39 (order-dependent; each factor 1.2-1.9).
- CPU per 30 s window (1 thread, option A): S 0.85 s vs E1 1.52 s, E3 0.40 s; SNN stage ~1,200x fewer operations than ECAPA C1024 (not hardware-measured).
- Paper sentence: label-free, local STDP turns speech into a compact speaker code (6.8% EER, on par with an offline co-activation statistic at 6.2%); at equal input and trained-weight budget an end-to-end supervised network is 1.66x better, a gap from whole-clip summarising rather than from STDP or the auditory front end.
- Caveats: best epoch chosen on the test set (all arms); E3/E4 still improving slightly at ep 39; ECAPA trained on thirds of 30 s windows, S/C2 on full windows (test identical); C1 keeps each clip's own rates; C0 normalised over the whole clip (offline); efficiency not hardware-measured.
- Open leads (future labs, user's call): reader that uses the fingerprint over time instead of one whole-clip summary (targets the 1.66x); option B FFT gammatone cochleagram (~mel cost, needs re-extraction).
- Cleanup: deleted local `s_data/vox1/` (21 npz, 404 MB = lab_09 vox1 fingerprints, on Kaggle dataset v32; result kept in results/s_rescore.json) and `__pycache__/`. KEPT (git-ignored): `outputs_gpu_r1/` 1.6 GB, `outputs_gpu_cont/` 1.5 GB (E1/E2 final + E3), `outputs_gpu_e4/` 74 MB, `s_data/backend/` 26 MB, logs. Kaggle: notebooks l10-ecapa-cont / l10-ecapa-e4 / l10-ecapa-smoke stay private; dataset qphulong/vox1and2-fingerprints-tripletstdp v36 unchanged. `snnfp/` checked byte-identical to lab_09; no credentials in tracked files.
- Cleanup 2 (user: "delete 1 and 2"): deleted superseded round 1 E1/E2 outputs (`outputs_gpu_r1/` qphulong, phlongquan, phulongquan02, quanphulong03, selenajexin, jexinselena; round 2 beat each, round 1 history = prefix) and round 1 E3 s1236 best/history (superseded by outputs_gpu_cont/jselena); deleted every resume checkpoint `ckpt_*.pt` (optimiser state, no run will resume). ~2.8 GB freed. KEPT per final run: best_*.pt + history_*.json + code copies — E1/E2 + E3 s1236 in outputs_gpu_cont/, E3 s1234/s1235 (jselena) + C2 (longquanph) in outputs_gpu_r1/, E4 in outputs_gpu_e4/; total outputs ~0.4 GB. All deleted files remain in the Kaggle notebook output versions.

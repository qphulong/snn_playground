# lab_11 plan: F_sparse24x3 on mel vs on the cochlea (2026-12-07)

Opened by the user ("open lab 11, write the plan ... prepare and wait for my go first"), after lab_10.
Every local overnight run, Kaggle push, launch, download and upload needs the user's go.

## Why

The user's argument: the gammatone cochlea was chosen for its physical meaning, but in our encoder it is reduced to
25 ms / 10 ms frame power in 20 bands, in dB, ZCA-whitened, ON/OFF — the fine timing a cochlea gives is gone before
the spikes. What is left is a spectrogram on an ERB scale, close to a mel spectrogram. So with F_sparse24x3 the front end
may not matter, and mel is ~7x cheaper (3.3 M vs 23.2 M MAC/s, lab_10) and is ECAPA's own input.
lab_10 evidence: for ECAPA, mel beats the cochlea 1.23x (small) / 1.39x (full). For S it is untested.
Earlier hint: the encoding search (2026-09) found cochleagram_zca20 tied MFCC, but on the old network at small scale.

Claim discipline: this changes only the input; STDP stays a function of its input. Nothing here is framed as STDP
learning more than input statistics.

## What changes, what does not

Only the "20-band power per 25 ms / 10 ms frame" stage. Everything after it is the same code: dB, minus the clip's 99th
percentile, ZCA across bands (calibrated on the SAME 64 clips, 2 s crops, from that front end's own bands), ON/OFF at
|z| = 3, linear upsampling to 1 ms, sustained + onset neurons (80 inputs), encoder gains rate-matched to the same Round 1
target rates, network F_sparse24 x 3 routings, 2 passes, snapmean of pass 2.

| arm | front end (20 bands per frame) |
|---|---|
| Z   | cochlea (today): 64 gammatone IIR channels, rectangular 25 ms frame power, 64 -> 20 band means; exc fixed at lab_08's = the lab_08_pass_protocol P2 trio |
| Zc  | the same cochlea, exc calibrated to 20 Hz hidden at 2 passes (the rule every other arm gets) — the reference |
| M20 | mel, 20 bands: torchaudio MelSpectrogram as the ECAPA fbank (n_fft 512, hamming 400, hop 160, 20-7600 Hz, power, htk) with n_mels 20 |
| M80p | ECAPA's exact 80-band mel power, 80 -> 20 band means (shows "the same input as ECAPA") |
| G   | option B: the same windowed FFT power, weighted by each gammatone channel's own |H(f)|^2, 64 -> 20 (cochlea bands, mel-like cost) |

Frame centres are identical for all (sample 160 k, 1 + N // 160 frames). G vs M20 = band scale/shape at equal compute;
Z vs G = IIR time-domain filterbank vs FFT computation of nearly the same bands.

**Rate matching (my default, to confirm):** the same Round 1 target rates set the encoder gains (calibrate_zca), then
`calib_in.py` sets in_gain so the mean input-layer rate on the 8 calibration clips equals the cochlea's at the screen's
in_gain (bisection); the hidden layer gets exc calibrated to 20 Hz on the same 8 clips. So input ~20 Hz, hidden 20 Hz in
every arm; only the input pattern differs.

## Phase 1 — screen (local, ~4-5 h, no Kaggle)

Screen = lab_08_pass_protocol's: 6,000 clips (VoxCeleb1 dev split, results/split.json), 30 s-type clips joined from up to
6 utterances of a session (cache_j6x8000), 2-pass F_sparse24 per routing seed 0/1/2, joined as a trio (join_heads.py),
readers lda + mlp (3 seeds) on clean test clips. Reference numbers (lab_08_pass_protocol, results/reference_lab08pp/):
joinP2 0.1402 mlp / 0.1363 lda.

`run_screen.sh` (idempotent, heartbeat results/logs/heartbeat.log), in this order:
1. cochlea 30 s cache, then Z trio — **must reproduce lab_08_pass_protocol's P2 jsons** (pipeline check)
2. mel20 cache, in_gain match, M20 trio (the main arm)
3. Zc trio
4. gtfft20 cache + G trio; mel80p cache + M80p trio
5. C0 control per front end (input co-activation, no STDP; same readers) — does a front end change the input
   statistic and the trio alike?
6. `summary.py` -> results/summary.md

Disk: ~10 GB per 30 s cache (float16), 4 caches ~40 GB (777 GB free). CPU: 4 cores, everything sequential.

**Rule** (trio join vs Zc, both readers, as earlier labs):
- WIN: >= 0.01 better on mlp AND lda -> phase 2 (full scale) proposed.
- TIE: within 0.005 on both -> mel is as good and ~7x cheaper: phase 2 is the user's call (cost / paper argument:
  "STDP fingerprint works on the standard front end"; S then shares ECAPA's input, removing the input factor).
- LOSS: >= 0.01 worse on both -> the cochlea stays; lab closes.
- mixed -> report, user decides.
Z must reproduce P2 exactly (or within float noise); if not, stop and investigate before reading any arm.

## Phase 2 — full scale (agreed with the user 2026-12-08; screen result: M20 better on both readers, every seed)

Front end: mel20 (M20). Seed check on new routings dropped by the user (3/3 routing seeds already agree).
Code: `full/` = lab_10's full-scale code (lab_09-identical extraction) + the lab_11 mel functions in snnfp/encoders.py
(cochlea path unchanged, checked bit for bit against lab_10's code). Versions P2M_s0/1/2 = P2_s0/1/2 (same network,
2 passes); the front end is carried by the calibration json (zca.front = "mel20").

Arms (vox1 EER, 3 backend seeds each unless noted; compare with S 0.0679 ± 0.0003):
| arm | what |
|---|---|
| S-mel | F_sparse24x3 2-pass fingerprint on mel20, every 30 s vox2 window + 2 augmented copies (lab_09 B rows) |
| C1-mel | S-mel backend with shuffled fingerprints (shuffled control) |
| C2-mel | input co-activation of the mel input spikes (lab_10 C2 definition), written in the same extraction pass |
| leak check | lab_09 / lab_10 leak_check.py on S-mel |
| seed 1237 | S (cochlea) backend, ECAPA E3 and ECAPA E1 with training seed 1237 (lab_10 had 1234-1236) |
Not redone: E2, E4 (side questions, answered in lab_10).

Calibration (full scale, on vox2 shard01 as lab_01/09 — not on disk locally, so it runs once in a Kaggle CPU calibration
kernel and the jsons are shipped fixed, lab_03 lesson): mel ZCA + encoder gains on the same 64 clips (8 s), in_gain to
input 20 Hz (the cochlea's B_hz20_in20 rule), exc per routing to hidden 20 Hz at 2 passes on 30 s windows. The same
kernel recomputes the cochlea's constants with the same code as a check.

Steps (HISTORY; superseded by "Phase 2 — agreed plan v3" below):
1. Write phase 2 into this PLAN.
2. Port mel into the full-scale code, cochlea path byte-identical (checked against lab_09 / lab_10 code).
3. Full-scale calibration for mel: gains, input gain and excitation per routing.
4. Local check on a few windows: rates and finite fingerprints.
5. Smoke push (allowed without go).
6. Extraction wave (go): S-mel fingerprints plus C2-mel features in the same pass.
   REDO (user, 2026-12-08): ONE wave of 38 whole-part sessions (31 vox2 shards + 7 vox1 parts, split 1/1), kernels/schedule_L11_one.json. The first run (two waves, 72 split sessions copied from lab_10) is discarded.
   Ready: `python launch.py --schedule kernels/schedule_L11_one.json` (set times with make_schedule11.py --start); fetch: `python fetch11.py --schedule kernels/schedule_L11_one.json --log kernels/launch_L11_one.log --out outputs_one`; `python verify11.py outputs_one/*`; `python flatten11.py outputs_one/* --dest upload` (38 x (4 npz + 10 frame files) = 532 files).
   RE-SCOPED (user, 2026-12-08): lab_11 = lab_10 re-run fresh with the SNN on mel. Arms S-mel, C1-mel, C2-mel, E1,
   E2-mel, E3, E4-mel, 3 seeds each; the wave also writes the ECAPA frames (fullscale.py --ecapa, vox2 --thirds), ~120 GB.
   GPU: `python prepare_gpu11.py --wave 1|2|3 [--push]` (was --round) (push = user's go). No seed-1237 cochlea reruns.
7b. Upload (user): a new dataset version with ONLY these files (old files removed).
7. Download and verify (go), then the user uploads the dataset.
8. Backend smoke (allowed without go).
9. S-mel, C1-mel shuffled and C2-mel, 3 seeds each (go).
10. Seed 1237 runs (go): S backend, ECAPA E3 and ECAPA E1. These can run during the extraction.
11. Leak check on S-mel.
12. Final table, in chat and in DIARY.md.

## Phase 2 — agreed plan v3 (user, 2026-12-08): lab_10 re-run fresh, the SNN on mel; 5 extraction waves

lab_11 = a completely new run of lab_10 with the SNN on mel instead of the cochlea. The dataset
qphulong/vox1and2-fingerprints-tripletstdp gets a fresh version holding ONLY lab_11's files. The frames are
precomputed (end-to-end on the GPU would mean decoding, augmenting and computing log-mel for ~1.1 M rows per epoch on
4 CPU cores, ~20-58 h per epoch, and rebuilding the augmentation in the loader; agreed with the user).

### Arms (3 seeds each: 1234, 1235, 1236)
| arm | what | reads | wave |
|---|---|---|---|
| S-mel | F_sparse24x3 2-pass fingerprints (3 networks joined) -> ann backend | fp_P2M_s0/1/2 | snn |
| C1-mel | S-mel with shuffled weights (control) | fp_P2M_s0/1/2 | snn |
| C2-mel | input co-activation, no STDP (control) | fp_C0M | snn |
| E1 | ECAPA C1024 on log-mel 80 | mel frames + labels | mel0, mel1, mel2 |
| E2-mel | ECAPA C1024 on the mel SNN input (zca80) | zca frames + labels | zca |
| E3 | ECAPA C184 (backend size) on log-mel 80 | mel frames + labels | mel0, mel1, mel2 |
| E4-mel | ECAPA C184 on the mel SNN input = the fair same-input / same-size test vs S-mel | zca frames + labels | zca |

### A. Prep (local; no go needed) — DONE 2026-12-08
1. `fullscale.py --wave snn|zca|mel0|mel1|mel2` (and `all` = the one-pass layout). Every wave runs the same rows and
   augmentation; checked locally (`test_waves11.py`): the 5 waves together = the one-pass run byte for byte.
2. ECAPA loader: no code change; a window's clean / #aug1 / #aug2 rows sit in 3 prefixes and are matched by label
   (ann_backend.window_table). Checked (`test_loader11.py`): same rows, frames, speaker codes and epoch draws as the
   one-pass layout. `build_ecapa_notebook.py` globs: mel80 `vox2_*-mel?__` (93) + `vox1_*-mel0__` (7); zca80
   `vox2_*-zca__` (31) + `vox1_*-zca__` (7).
3. `fetch11.py / verify11.py / flatten11.py --wave W`. verify of wave snn writes kernels/l11_rows_ref.json (per part:
   rows, per copy the label / aug_kind hashes); later waves are checked against it label for label, the thirds rule is
   recomputed per row, mel frame counts = zca's (+-1 per row). `prepare_gpu11.py` rounds re-ordered (below).
4. Kaggle smokes of every wave type (vox2 shard 31 x 5 waves, vox1 dev_07 x 3 waves, 30 windows): timings set
   `make_schedule11.py` FACTOR.

### B. Extraction: 5 waves, one push per shard (lab_10 wave-1 order / accounts, split 1/1)
| wave | writes | size | feeds | pushes |
|---|---|---|---|---|
| 1 snn | fp_P2M_s0/1/2 + fp_C0M | ~30 GB | S, C1, C2 | 38 (go) |
| 2 zca | zca frames, every row | ~18 GB | E2-mel, E4-mel | 38 (go) |
| 3a mel0 | log-mel, clean rows + all of vox1 | ~26 GB | E1, E3 | 38 (go) |
| 3b mel1 | log-mel, #aug1 rows | ~24 GB | E1, E3 | 31 (go; vox1 has no #aug rows) |
| 3c mel2 | log-mel, #aug2 rows | ~24 GB | E1, E3 | 31 (go) |

Per wave W:
```
python make_schedule11.py --wave W --start HH:MM:SS                       # -> kernels/schedule_L11_W.json
python launch.py --wave W --schedule kernels/schedule_L11_W.json > kernels/launch_L11_W.log      # (go)
python fetch11.py --wave W --schedule kernels/schedule_L11_W.json --log kernels/launch_L11_W.log --out outputs_W   # (go)
python verify11.py --wave W outputs_W/*                                   # snn first: writes the row reference
python flatten11.py --wave W outputs_W/* --dest upload                    # -> upload/lab11-W/
```
then the user uploads upload/lab11-W/ (wave snn: a NEW version with every old file deleted; later waves add files),
then the local copy is deleted (keep the vox1 snn npz for the leak check). Local disk <= ~30 GB at a time.

### C. GPU — 2 synchronized waves (user, 2026-12-10; replaces rounds R1-R4) (`prepare_gpu11.py --wave N [--push]`; push = the user's go)
Data: main dataset (snn npz, zca, mel0) + `qphulong/snn-lab-11-temp-dataset` (mel1, mel2: adding them to the main
dataset gave a Kaggle internal server error); E1 / E3 notebooks mount both (fake-mount check: mel80 93+7, zca80 31+7).
| wave | account | runs | ~h |
|---|---|---|---|
| G1 | qphulong / phlongquan / phulongquan02 | E1 s1234 / s1235 / s1236, session 1 | 11.5 |
| G1 | quanphulong03 / selenajexin / jexinselena | E2-mel s1234 / s1235 / s1236, session 1 | 11.5 |
| G1 | longquanph | S-mel + C2-mel + C1-mel (shuffled) x3 (one notebook, 9 runs) -> leak check locally | ~8 |
| G1 | jselena | E3 s1234 + s1235 | ~10 |
| G2 | qphulong | E1 s1234 resume + E3 s1236 fresh (l11-ecapa-cont) | ~8.5 |
| G2 | quanphulong03 | E2-mel s1234 resume + E4-mel s1236 fresh (l11-ecapa-cont) | ~8.5 |
| G2 | other 4 big accounts | E1 / E2-mel resume (l11-ecapa-cont) | ~3.5 |
| G2 | longquanph / jselena | E4-mel s1234 / s1235 (l11-ecapa-e4) | ~5 |
| G3 | only if needed | a 3rd E1 / E2-mel session resuming from l11-ecapa-cont | |
~20 h end to end. History: the R1-R4 round plan (R1 backends, R2 E1/E2/E3, R3 resumes + E4) was replaced before any GPU push.

### D. End
Table of the 7 arms on mel next to lab_10's cochlea values, with the S-mel -> E1 gap split into method x capacity x
input; in chat and DIARY.md.

## Decisions for the user (my defaults in brackets)
1. Rate matching as above [yes]. Alternative: keep the cochlea's in_gain for every front end (rates differ by ~1-2 %).
2. Arms [all five; M20 the main one]. M80p and G are cheap extras (~45 min each).
3. Rule thresholds [0.01 win / 0.005 tie, as lab_06-08].
4. Phase 2 trigger [WIN, or TIE if the user wants the cheaper front end].

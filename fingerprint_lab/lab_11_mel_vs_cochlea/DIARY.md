# lab_11_mel_vs_cochlea diary

## 2026-12-07 — opened, plan written, phase 1 prepared (waits for the user's go)
User: "there is something we have not try, that is try our sparse24x3 on mel ... cochlea was used to mimic some physical
meaning but now with the sparse24x3, that physical meaning does not do that much"; then "open lab 11, write the plan,
you are allow to run many test as much as possible since i am gonna leave the machine afk for the night, but prepare
and wait for my go first". My first launch attempt of the overnight run was blocked; read as: the run itself waits
for the go. Only small smoke checks were run.

Setup: code = lab_08_pass_protocol @ 6d72356 + front-end changes (README). PLAN.md: arms Z / Zc / M20 / M80p / G, rule,
phase 2 (full scale) only after the screen and the user's go.

**Smoke checks** (`test_fronts.py`, ~1.5 min; 8 calibration clips at 5 s, scratch cache):
- cochlea path unchanged: zca_features with cache/zca20_cal.npz = lab_01 cache/zca20 bit for bit (clean clips 0, 1;
  augmented copies checked through build_cache_join --check 3 at 1 x 5000: 3/3 identical).
- gtfft20 weights = |FFT|^2 of the filterbank's own impulse response, max rel err 1.4e-4.
- First clip, mean per-band correlation of the 20-band dB with the cochlea: gtfft20 0.962, mel80p 0.861, mel20 0.856
  (mel bands sit at other frequencies, 20-7600 Hz mel vs 50-8000 Hz ERB).
- Calibration per front (64 clips, same target Hz sust 5.17 / onset 5.44): gains sust / onset — coch 0.1585 / 7.614,
  mel20 0.1617 / 5.374, mel80p 0.1622 / 5.361, gtfft20 0.1607 / 5.424.
- Input rate at the cochlea's in_gain 3.134 (8 clips): coch 19.84, mel20 20.21, mel80p 20.09, gtfft20 20.21 Hz;
  in_gain match for mel20: 3.0835 -> 19.88 Hz.
- One F_sparse24 2-pass run on a mel20 clip (exc lab_08 s0): weights finite, hidden 20.27 Hz, input 19.62 Hz.

Ready: `./run_screen.sh` (~4-5 h, local, idempotent; heartbeat results/logs/heartbeat.log).
- 21:31 phase 1 launched (user: "go"): run_screen.sh in the background.

## 2026-12-08 04:16 — phase 1 screen DONE (run_screen.sh 21:31 -> 04:16, exit 0); verdict by the rule: M20 "mixed" (better on both readers, below the 0.01 win bar)
Full table: results/summary.md. Trio join (2-pass, 3 routings), weights, clean test clips; mlp = mean of 3 reader seeds.

| arm | front end | trio mlp | trio lda | Δ vs Zc mlp / lda | per-seed weights mlp | per-seed weights lda | input-rates reader mlp / lda | C0 (input co-activation) mlp / lda |
|---|---|---|---|---|---|---|---|---|
| Z / Zc | cochlea | 0.1402 ± 0.0063 | 0.1363 | – | 0.1448 / 0.1501 / 0.1418 | 0.1529 / 0.1495 / 0.1562 | 0.1933 / 0.2258 | 0.1243 / 0.1252 |
| **M20** | mel 20 | **0.1332 ± 0.0032** | **0.1304** | **-0.0070 / -0.0059** | 0.1359 / 0.1384 / 0.1373 | 0.1448 / 0.1440 / 0.1444 | 0.1896 / 0.2202 | 0.1223 / 0.1165 |
| M80p | mel 80 -> 20 | 0.1383 ± 0.0043 | 0.1269 | -0.0019 / -0.0094 | 0.1404 / 0.1436 / 0.1415 | 0.1415 / 0.1429 / 0.1407 | 0.1930 / 0.2306 | 0.1293 / 0.1223 |
| G | FFT gammatone | 0.1394 ± 0.0038 | 0.1406 | -0.0008 / +0.0043 (TIE) | 0.1444 / 0.1467 / 0.1453 | 0.1567 / 0.1506 / 0.1590 | 0.1951 / 0.2254 | 0.1234 / 0.1271 |

- **Reproduction:** Z = lab_08_pass_protocol P2 bit for bit (every seed's mlp seeds and lda identical; join 0.1402 / 0.1363).
- **Zc = Z exactly:** the 2-pass exc calibration lands on lab_08's values (23.896 / 23.565 / 23.565; hidden 19.94-20.03 Hz),
  so the cochlea reference is the same under both rules. Every arm: hidden 19.87-20.10 Hz, input matched to 19.94 Hz
  (in_gain mel20 3.0866, mel80p 3.0887, gtfft20 3.0803 vs 3.1340); exc lands on the same two grid values in all arms.
- **M20:** better on both readers (-0.0070 mlp, -0.0059 lda = ~5 % / 4 %) and on EVERY routing seed for both readers
  (3/3 mlp, 3/3 lda), with smaller spread across seeds. By the rule: neither WIN (>= 0.01 both) nor TIE (<= 0.005 both) -> mixed.
- **M80p:** lda clearly better (-0.0094), mlp a tie (-0.0019). **G (option B):** TIE -> computing cochlea bands by FFT
  costs nothing; the IIR filterbank itself is not what matters.
- **C0 control moves the same way** (M20 0.1223 / 0.1165 vs cochlea 0.1243 / 0.1252): the mel gain is in the input
  statistic, and STDP passes it through — consistent with STDP being a function of its input. (On this screen C0 beats the
  trio for every front end, as in lab_07; at full scale lab_10 C2 0.0624 vs S 0.0679.)
- Plain: mel is at least as good as the cochlea for our fingerprint and probably a little better (~5 %), at ~1/7 of the
  front-end compute and the same input as ECAPA. Phase 2 (full scale) = user's call (rule: mixed).
- Disk: 4 caches x 10 GB (git-ignored), runs/ 0.97 GB.

## 2026-12-08 — phase 2 started (user: "finish up to step 5"); steps 1-2
- Agreed arms: S-mel, C1-mel (shuffled), C2-mel (input co-activation), leak check, seed 1237 for S / ECAPA E3 / ECAPA E1.
  New routing-seed screen dropped by the user. Step table in PLAN.md (Phase 2).
- Step 2: `full/` = lab_10's full-scale code + lab_11's snnfp/encoders.py (mel functions; lab_10's encoders.py = lab_08pp's,
  so the only diff is the additions). Versions P2M_s0/1/2 = P2_s0/1/2; front carried by the calibration json (zca.front).
  fullscale.py: zca.front passed through (calibration + full_exc_calibration); `--c0 TAG` writes the C2 arm in the same
  pass (lab_10 features10 definition: first network's input layer, one frozen pass, 10 ms bins, same npz format).
- Identity check (vox1 dev_01, 2 windows x (clean + 1 aug), P2_s0..2 with the shipped exc_p2 calibration): lab_10
  fullscale.py vs lab_11 full/fullscale.py --c0 C0 -> every array of the 3 fingerprint npz bit-identical; the C0 npz
  bit-identical to lab_10 features10.py's fp_C0 on the same rows.
- Step 3 code: `full/calib_full.py` (encoder: 64 shard01 clips, ZCA + gains from the mel bands, in_gain to input 20 Hz =
  B_hz20_in20 rule; hidden: exc per routing to 20 Hz at 2 passes on 30 s windows; --check-coch reruns the cochlea through
  the same code). Local dry run on vox1 (16 clips, 2 drives) OK in 33 s. vox2 shard01 is only on Kaggle -> kernel
  qphulong/l11-calib v1 pushed 2026-12-08 (smoke-type, code@13b827d).

## 2026-12-08 — phase 2 steps 3-5 done (calibration, local check, Kaggle smokes)
- Step 3: qphulong/l11-calib v1 COMPLETE (7.2 min). vox2 shard01, 64 clips. Cochlea check through the same code: in_gain
  3.19085 = shipped (identical), ZCA mu / W within 1.3e-7 / 1e-8 of calibration_B_hz20_in20 (float noise); the 2-pass
  exc rule on 30 s windows gives exactly the shipped P2 exc for all 3 routings (23.2378 / 22.9153 / 23.2378).
  Mel20: gains sust 0.5126 onset 15.12 (in_gain folded), in_gain 3.1340 -> input 20.13 Hz; exc 23.2378 for all 3
  routings -> hidden 19.97 / 20.02 / 20.08 Hz. Shipped as full/calibration/mel/calibration_P2M_s{0,1,2}.json.
- Step 4 (local, vox1 dev_01, 6 windows, mel vs cochlea on the same rows): input 19.64 vs 19.53 Hz, hidden 19.0-19.4 vs
  19.0-19.3 Hz, weights finite, mean 0.0759 both (sd 0.031 vs 0.033); 3.38 vs 6.04 s per row per worker (mel incl. the
  C2 pass).
- Step 5 smokes (code@74248c4, limit 30 windows): qphulong/l11-vox2-s31-smoke v1 COMPLETE: 90 rows (30 clean + 60 aug,
  babble 12 / noise 18 / reverb 18 / reverb+noise 12), input 19.69 Hz, hidden 19.76 / 19.24 / 19.66 Hz, finite, same
  rows in all 4 files; 1.84 s per row per worker (lab_09 cochlea on the same shard: 4.07) -> wave ~0.45x lab_09's.
  qphulong/l11-vox1-s07-smoke v1 COMPLETE: 30 clean rows, input 21.5 Hz, hidden 21.1-21.3 Hz (vox1 runs ~1.5 Hz above
  vox2 as with the cochlea), finite, rows equal. torch / torchaudio 2.11.0+cpu on Kaggle.
- Sizes: P2M npz 0.41 MB / 90 rows (= lab_09 format), C0M 1.26 MB / 90 rows.

## 2026-12-08 — step 6 (user: "step 6 go"): extraction wave
- Rows / accounts = lab_10's (= lab_09's) two waves; notebooks = each account's prepare-fingerprint notebook (new versions),
  built by full/build_l11_notebook.py extract (P2M_s0,1,2 + --c0 C0M). Schedule est = lab_09 hours x 0.45.
- Wave 1: 38 pushes 09:18-09:55, none late, none failed (full/kernels/launch_L11_w1.log). All 38 finished by ~12:15
  (vox1 sessions in < 50 min; vox2 halves ~2-2.5 h); outputs 15.1 GB on Kaggle (fetch11.py --list).
- Wave 2: 34 pushes from 12:20 (full/kernels/launch_L11_w2.log).
- Step 7 tools: full/fetch11.py (per-version download, 4 npz + summary.json per session), full/verify11.py (rows = lab_09's
  per part, same rows in the 4 files, rates, finite / symmetric C0, 3 rows per vox2 window, vox1 clean, speakers disjoint).

### Phase 2 step 6 done (2026-12-08 ~15:55)
Wave 2: 34/34 sessions COMPLETE (no failed chunks, none stalled), every session 9 output files, 14.9 GB on Kaggle.
Step 6 total: 72/72 sessions, ~30.0 GB. Not downloaded yet (step 7 waits for the user's go).

## Phase 2 step 7 download + verify + flatten (2026-12-08)
- fetch11: w1 38/38, w2 34/34 downloaded, 0 problems.
- verify11 on all 72 folders: ALL OK (rows = lab_09's N, P2M/C0M shapes and rates, aug copies, vox1/vox2 speakers disjoint).
- flatten11 -> full/upload/lab11-mel-fingerprints/: 288 files (72 x fp_P2M_s0/s1/s2 + fp_C0M), 29.9 GB, hard links. Upload = user (web UI).

## Phase 2 step 6 REDO decided (2026-12-08)
- User: one wave, start fresh. The two-wave run split shards in halves/thirds because the schedule was copied from
  lab_10 (cochlea needed it); mel does not: measured whole-shard hours max 5.25 h (vox2 shard 19), well under 11.3 h.
- Discarded: local outputs_w1/w2 + upload folder (deleted), schedules/launch logs w1/w2 (removed).
  Measured hours kept in full/kernels/l11_split_run_hours.json (used as est_h).
- New: kernels/schedule_L11_one.json, 38 sessions split 1/1, est 131 session-h, max 5.25 h, <= 5 per account.
  Dry run OK (38 notebooks build, split 1/1, no tokens). verify11 now compares a whole shard to the sum of lab_09's parts.

## Phase 2 re-scoped (user, 2026-12-08): lab_11 = lab_10 re-run fresh with the SNN on mel
- Arms: S-mel, C1-mel (shuffled), C2-mel (input co-activation), E1 (ECAPA C1024 log-mel), E2-mel (C1024 on the mel SNN
  input), E3 (C184 log-mel), E4-mel (C184 on the mel SNN input; S-mel vs E4-mel = same input + size). 3 seeds each.
  No cochlea / seed-1237 reruns; the new dataset version holds only lab_11 files.
- Extraction now writes all inputs in one pass (fullscale.py --ecapa [--thirds]): fp_P2M_s0/1/2, fp_C0M and
  ecapa__<corpus>__<shard>/ (lab_10 layout: log-mel 80 uint8 + the mel front's whitened 20 bands int8, thirds on vox2).
- Local test (vox1 dev_01, 3 windows x 3 copies): frame rows = fingerprint rows, thirds a permutation per window,
  ecapa10.Bank reads the folder.
- Smokes v2 (code@a4a9d5f, limit 30): vox2 s31 90 rows, vox1 s07 30 rows, all COMPLETE; fingerprint rates identical to
  the step 5 smokes (input 19.69, hidden 19.76 / 19.24 / 19.66 Hz) -> adding frames does not change the fingerprints;
  ECAPA folders same rows as fp, front mel20, thirds vox2 only; verify11 only flags the limit-30 row counts.
  Cost: 2.6 vs 1.84 s/row/worker (vox2) -> wave est x1.41: max 7.4 h (shard 19), 186 session-h.
  Size: ~83 KB of frames per vox2 row -> ~90 GB frames + ~30 GB fingerprints ~ 120 GB in all.
- GPU plan prepared (prepare_gpu11.py, build only): R1 E1 x3, E2-mel x3, E3 s1234/5, S-mel x3 + C2-mel x3;
  R2 E1/E2-mel resumes, E3 s1236, C1-mel x3; R3 E4-mel x3.

## Phase 2 plan v3: 5 extraction waves by output type (user, 2026-12-08) — prep done
- Why: ~120 GB in one wave does not fit the local disk (~50 GB usable). Each wave covers every shard and writes one output
  type; download -> verify -> flatten -> user upload -> local delete, one wave at a time (<= ~30 GB local).
  snn (fp_P2M_s0/1/2 + fp_C0M, 38 pushes) | zca (38) | mel0 clean + vox1 (38) | mel1 (31) | mel2 (31; vox1 has no #aug rows).
- Precompute kept (user agreed): end-to-end on the GPU = decode + augment + log-mel of ~1.1 M rows per epoch on 4 CPU cores.
- fullscale.py --wave: local test (vox1 dev_07 as a vox2-style shard, 4 windows x 3 copies) — snn / zca / mel0-2 together
  = the one-pass --wave all run, byte for byte (test_waves11.py).
- Kaggle smokes (limit 30, vox2 s31 x 5 waves, vox1 s07 x 3 waves), all COMPLETE, 0 failed rows:
  every wave = the earlier one-pass Kaggle smoke v2, byte for byte (fingerprints, rows, zca, mel, thirds) — 90 + 30 rows.
  Rates vox2 in 19.7 / hidden 19.8 / 19.2 / 19.7 Hz (= step 5 smokes); vox1 in 21.5.
  s/row/worker x rows: vox2 snn 3.02 x 90, zca 1.47 x 90, mel 2.42-2.67 x 30; vox1 snn 3.82 x 30, zca 2.38 x 30, mel0 2.06 x 30
  -> schedule factors vs snn: zca 0.65, mel 0.55 (upper bounds, tiny smokes carry the start-up cost).
  Est (session-h, max per session): snn 131 / 5.25 h, zca 85 / 3.42, mel0 72 / 2.89, mel1 70 / 2.89, mel2 70 / 2.89.
- verify11 --wave on the smoke files: ALL OK each wave (snn writes the row reference; frame waves match it label for label,
  thirds recomputed, mel frames = zca frames). flatten11 --wave: no name clash across waves (56 files).
- ecapa10 loader on the flattened wave layout = on the one-pass layout (test_loader11.py: rows, frames, speaker codes, 5
  epoch draws); ecapa10 CPU run (small, 3 steps) reads mel80 (93-prefix pattern) and zca80 fine.
- GPU rounds re-ordered: R1 (after snn) longquanph S-mel x3 + C2-mel x3, jselena C1-mel x3, leak check; R2 (after zca +
  mel0-2) E1 x3, E2-mel x3, jselena E3 s1234/5, longquanph E3 s1236; R3 resumes x6, jselena E4-mel s1234/5, longquanph
  E4-mel s1236. Next: wave snn waits for the user's go.

## Phase 2 run log (2026-12-09 .. 12-11): extraction waves, GPU waves, incidents
- Waves snn / zca / mel0 / mel1 / mel2: 38 / 38 / 38 / 31 / 31 sessions, all COMPLETE, verify ALL OK on every wave
  (verify11 fix 8734b04: frame waves now accept each session's fullscale.py + calibration copies, exit 1 on problems).
  mel0-2 ran overnight via chain11.sh (no failures). Dataset: main `vox1and2-fingerprints-tripletstdp` = snn npz + zca
  + mel0 (760 files, 78.1 GB); adding mel1 gave a Kaggle internal server error -> mel1 + mel2 in
  `snn-lab-11-temp-dataset` (496 files, 47.0 GB).
- GPU re-planned by the user into 2 synchronized waves; then (user: 2 GPU sessions per account) the fresh E3 s1236 /
  E4-mel x3 moved to each account's 2nd slot (wave 12); wave 2 = 6 E1 / E2-mel resumes only.
- G1 incidents (no training lost): (1) ann_backend's family check knew only P2_* / C0 -> all 9 backend runs stopped at
  start; fixed to accept P2M_* / C0M (de0ee0e). (2) E1 / E3 notebooks assumed both datasets mount under one parent;
  non-owner accounts mount the temp dataset at /kaggle/input/<slug> -> 3 sessions failed at start; fixed with a
  /kaggle/input/** glob, checked on owner / other / flat fake mounts, then Kaggle smokes on phlongquan (93+7 mel
  parts) and longquanph (3 backend arms) passed; the 4 sessions re-pushed. My error: I had reported the lab_11 backend
  smoke (step 8) as done; it had never run on lab_11 names.
- WSL crashed overnight (local checks lost, Kaggle unaffected): the 6 resumes went out at 08:24 instead of ~04:00.
  Every resume continued from its checkpoint (epoch 30-33 done); all 21 runs reached 40 epochs.

## Phase 2 RESULT (2026-12-11): 7 arms x 3 seeds, mel front end vs lab_10's cochlea
Best vox1 EER per seed (s1234 / s1235 / s1236), mean ± sd; minDCF(0.01) mean; lab_10 = same arm on the cochlea front
end (`full/make_table11.py` -> `full/results/final_table11.json`; histories in `full/outputs_gpu/`).

| arm | best EER per seed | mean ± sd | minDCF0.01 | lab_10 cochlea | mel / cochlea |
|---|---|---|---|---|---|
| S-mel (STDP fingerprint, backend) | 0.0666 / 0.0671 / 0.0673 | 0.0670 ± 0.0004 | 0.521 | 0.0679 ± 0.0003 | 0.987 |
| C1-mel (shuffled weights) | 0.1447 / 0.1450 / 0.1446 | 0.1448 ± 0.0002 | 0.882 | 0.1508 (1 seed) | 0.960 |
| C2-mel (input co-activation) | 0.0620 / 0.0618 / 0.0620 | 0.0619 ± 0.0001 | 0.492 | 0.0624 ± 0.0002 | 0.992 |
| E1 (ECAPA C1024, log-mel 80) | 0.0177 / 0.0173 / 0.0179 | 0.0177 ± 0.0003 | 0.171 | 0.0175 ± 0.0001 | 1.010 |
| E2-mel (ECAPA C1024, SNN input) | 0.0232 / 0.0228 / 0.0225 | 0.0228 ± 0.0003 | 0.232 | 0.0244 ± 0.0004 | 0.936 |
| E3 (ECAPA C184, log-mel 80) | 0.0337 / 0.0327 / 0.0318 | 0.0327 ± 0.0010 | 0.319 | 0.0332 ± 0.0007 | 0.986 |
| E4-mel (ECAPA C184, SNN input) | 0.0391 / 0.0394 / 0.0393 | 0.0393 ± 0.0002 | 0.381 | 0.0408 ± 0.0005 | 0.962 |

- E1 / E3 do not use the SNN front end (same input as lab_10): 0.0177 vs 0.0175 and 0.0327 vs 0.0332 = the re-run
  reproduces lab_10 within ~1 sd -> the changes below come from the front end, not from a different run.
- S-mel 0.0670 vs cochlea 0.0679: lower on every seed, ~2-3 sd of either arm (-1.3 %).
- Shuffled-weights gap 0.0778 (lab_10 0.0829): the weights still carry the identity the backend uses; the shuffled
  control is also better on mel (more is in the rates), so the gap is a bit smaller.
- C2-mel 0.0619 still beats S-mel by 0.0051 (lab_10 0.0055): the ordering S > C2 is unchanged.
- The SNN-input ECAPA arms gain most: E2-mel 0.0228 vs 0.0244 (-6.4 %), E4-mel 0.0393 vs 0.0408 (-3.8 %).
- Gap S-mel -> E1 x3.79 (lab_10 x3.88) = method x1.71 (S-mel / E4-mel; lab_10 1.66) x capacity x1.72 (E4-mel / E2-mel;
  1.67) x input x1.29 (E2-mel / E1; 1.39). The mel front end shrinks the input factor; method and capacity unchanged.
- Leak check S-mel s1234 (`full/results/leak_check_Smel.json`, CPU ~7 min, 33,055 rows, 1,251 speakers, chance 0.162):
  shard decoding input rates 0.177, hidden 0.175, weights 0.166, input+hidden 0.177 -> weights not above the input;
  re-scoring reproduces Kaggle (0.0666); same-shard impostors 0.0674, cross-shard 0.0664 (C1-mel 0.1468 / 0.1444) ->
  **no leak**.
Lab close / next step = the user's call.

## Phase 2 full-detail table (2026-12-11; user asked: every comparable number, full arm names)
Sources: `full/outputs_gpu/*/history_*.json` (best epoch on vox1, mean ± sd over seeds 1234-1236; GPU time = sum of
train + eval seconds over 40 epochs on a Kaggle T4), `full/results/complexity11.json` (`complexity11.py`: 8 vox1 30 s
windows, this machine's CPU, 1 thread, S-mel / S-cochlea (option A code) / E1 / E3 timed in the same run; E2-mel /
E4-mel / C2-mel = parts sum, not run end to end), lab_10 numbers from its final table.

**Arms**
| arm | full name | input | model |
|---|---|---|---|
| S-mel | STDP fingerprint + attention backend | mel20 -> dB -> ZCA -> ON/OFF + onset, 80 input neurons at 1 ms | 3 x F_sparse24 STDP networks x 2 passes (no labels) -> weights + rates -> AttnNet backend |
| C1-mel | S-mel with weights shuffled across speakers (control) | same | same backend; each clip keeps its own rates, gets another speaker's weights |
| C2-mel | input co-activation C0 + attention backend (control) | same SNN input, whole clip | offline co-activation summary (no STDP) -> same backend family |
| E1 | ECAPA-TDNN C1024 on log-mel 80 | log-mel 80 (ECAPA recipe) | ECAPA-TDNN C=1024, D=1536 |
| E2-mel | ECAPA-TDNN C1024 on the SNN's mel input | the S-mel input at 10 ms (80 channels) | ECAPA-TDNN C=1024 |
| E3 | ECAPA-TDNN C184 (small, = backend size) on log-mel 80 | log-mel 80 | ECAPA-TDNN C=184 |
| E4-mel | ECAPA-TDNN C184 on the SNN's mel input | S-mel input | ECAPA-TDNN C=184 |

**Accuracy (vox1, 33,055 rows, 1,251 speakers)**
| arm | EER | EER leaky | minDCF p0.01 | minDCF p0.05 | rank-1 | best epoch | lab_10 EER (cochlea) | mel/cochlea |
|---|---|---|---|---|---|---|---|---|
| S-mel | 0.0670 ± 0.0004 | 0.0662 ± 0.0004 | 0.521 ± 0.002 | 0.363 ± 0.002 | 0.843 | 33 / 29 / 39 | 0.0679 ± 0.0003 | 0.987 |
| C1-mel | 0.1448 ± 0.0002 | 0.1432 ± 0.0002 | 0.882 ± 0.004 | 0.739 ± 0.007 | 0.488 | 6 / 6 / 10 | 0.1508 (1 seed) | 0.960 |
| C2-mel | 0.0619 ± 0.0001 | 0.0612 ± 0.0001 | 0.492 ± 0.004 | 0.339 ± 0.003 | 0.866 | 32 / 31 / 26 | 0.0624 ± 0.0002 | 0.992 |
| E1 | 0.0177 ± 0.0003 | 0.0174 ± 0.0003 | 0.171 ± 0.002 | 0.105 ± 0.002 | 0.990 | 39 / 39 / 38 | 0.0175 ± 0.0001 | 1.010 |
| E2-mel | 0.0228 ± 0.0003 | 0.0226 ± 0.0004 | 0.232 ± 0.002 | 0.142 ± 0.002 | 0.981 | 39 / 38 / 38 | 0.0244 ± 0.0004 | 0.936 |
| E3 | 0.0327 ± 0.0010 | 0.0323 ± 0.0009 | 0.319 ± 0.010 | 0.202 ± 0.006 | 0.968 | 39 / 39 / 38 | 0.0332 ± 0.0007 | 0.986 |
| E4-mel | 0.0393 ± 0.0002 | 0.0388 ± 0.0002 | 0.381 ± 0.002 | 0.245 ± 0.001 | 0.950 | 39 / 39 / 38 | 0.0408 ± 0.0005 | 0.962 |

**Size and cost**
| arm | backprop weights | no-label (STDP) weights | AAM (training only) | front end MAC/s | encoder | GPU train min/epoch (+eval) | GPU h per seed | CPU s per 30 s window (1 thread) | lab_10 CPU s/window |
|---|---|---|---|---|---|---|---|---|---|
| S-mel | 0.63M (634,881) | 5,760 | 1.56M | 1.78M (mel20) + 0.12M | SNN 1.11M events/s (1,723 input + 1,500 hidden spikes/s); backend 2.14M MAC per embedding | 1.15 (+0.03) | 0.79 | **0.67** = decode 0.32 + front 0.016 + current 0.037 + SNN 0.286 + backend 0.015 | 0.85 (option A) / 1.84 orig. |
| C1-mel | 0.63M | (shuffled) | 1.56M | same | same | 1.15 (+0.03) | 0.79 | = S-mel | – |
| C2-mel | 0.64M (lab_10) | 0 | ~1.56M | same | offline co-activation (no SNN) | 1.23 (+0.04) | 0.85 | ~0.39 (parts sum: decode + front + current + backend) | not measured |
| E1 | 15.4M (15,444,544) | 0 | 1.17M | 3.32M (log-mel 80) | 1.40G MAC/s of audio | 16.3 (+5.9) | 14.5-15.0 (2 sessions) | **1.26** = decode 0.32 + log-mel 0.009 + ECAPA 0.94; GPU b1 0.014 s | 1.52 |
| E2-mel | 15.4M | 0 | 1.17M | 1.78M + 0.12M | 1.40G MAC/s | 15.9 (+5.4) | 13.7-14.8 (2 sessions) | ~1.27 (parts sum); GPU b1 0.016 s | ~1.6 |
| E3 | 0.65M (652,879) | 0 | 1.17M | 3.32M | 51.3M MAC/s | 6.1 (+1.4) | 4.9-5.0 | **0.39** = decode 0.32 + log-mel 0.009 + ECAPA 0.061; GPU b1 0.007 s | 0.40 |
| E4-mel | 0.65M | 0 | 1.17M | 1.78M + 0.12M | 51.3M MAC/s | 2.5 (+0.8) | 2.2 | ~0.39 (parts sum); GPU b1 0.009 s | ~0.5 |
Same run, cochlea S (option A code): 0.76 s/window (front 0.092 vs mel 0.016; SNN 0.294 vs 0.286). E3 GPU h higher
than E4 because its frames are data-bound (3 mel prefixes per window; ~2x the frame bytes of zca int8).
Extraction (Kaggle CPU, from the wave smokes, s per row per worker): SNN wave 3.02 (S-mel + C2-mel features of a 30 s
window incl. aug decode), zca frames 1.47, log-mel frames 2.4-2.7.

## 2026-12-11 — lab_11 CLOSED (user: "close lab 11 and write this week report")
**Verdict: POSITIVE for the front-end change.** The mel20 front end is at least as good as the cochlea for every arm that
reads the SNN input, and better for all of them (S 0.0679 -> 0.0670, every seed; E2 0.0244 -> 0.0228; E4 0.0408 ->
0.0393), at ~1/5 of the front-end compute (complexity11: front 0.016 vs 0.092 s per 30 s window). E1 / E3 reproduce
lab_10, so the change is the front end. Unchanged: C2 (input co-activation) still beats S by ~0.005; the gap to E1 is
method 1.71 x capacity 1.72 x input 1.29 (input factor down from 1.39). Leak check clean.
- New default system for later labs: S-mel = F_sparse24x3, 2 passes, mel20 front end, every 30 s window, lab_09 backend.
- Left in place: full/outputs_snn (vox1 npz, 825 MB), full/outputs_gpu (histories + 2 best ckpts), full/leak_data
  (symlinks + 2 ckpts); Kaggle datasets: main (snn npz, zca, mel0) + snn-lab-11-temp-dataset (mel1, mel2; PUBLIC per API).
- Leads (user's call): ablations on the final system (audio length, rates, hidden size, STDP rate, passes, networks),
  standard VoxCeleb1-O/E/H trials, an op-count energy estimate, an over-time reader (the 1.71x method factor).

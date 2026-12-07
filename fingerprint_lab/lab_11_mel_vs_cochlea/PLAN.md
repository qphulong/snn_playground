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

## Phase 2 — full scale (Kaggle, only if phase 1 passes AND the user says go)

Same protocol as lab_09 B (every 30 s vox2 window, 2 augmented copies, 2-pass trio, vox1 eval, 3 backend seeds),
only the front end changes; compare with S 0.0679 ± 0.0003 (and shuffled control C1, leak check).
Work: port the chosen front end into the full-scale code (lab_10 snnfp copy: new functions only, cochlea path unchanged),
full-scale calibration (encoder gains + exc per routing on the full-scale calibration clips, as lab_09), local check on
a few windows, Kaggle smokes (allowed), then the extraction wave (lab_09: ~72 CPU sessions in 2 waves of ~7-9 h; the
mel front end makes the encoder ~8x cheaper, so sessions are shorter), dataset upload by the user, backend 3 seeds,
shuffled control, leak check. Each push / download / upload: user's go.
Option: if E-arm comparison wanted, S-mel can be put next to lab_10 E1/E3 (same mel input) directly.

## Decisions for the user (my defaults in brackets)
1. Rate matching as above [yes]. Alternative: keep the cochlea's in_gain for every front end (rates differ by ~1-2 %).
2. Arms [all five; M20 the main one]. M80p and G are cheap extras (~45 min each).
3. Rule thresholds [0.01 win / 0.005 tie, as lab_06-08].
4. Phase 2 trigger [WIN, or TIE if the user wants the cheaper front end].

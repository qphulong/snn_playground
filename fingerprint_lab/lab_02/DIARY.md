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

## 2026-10-24 — Experiment 2: a second STDP layer on top of L1 (negative)

**Question.** Does a second tonotopic STDP layer, trained on the frozen L1's spikes, add speaker
identity to the fingerprint (the first step of the pyramid; deeper only if two layers help)?

**Setup.** Code c3a8fc6. `B2_hz20` = L1 exactly B_hz20_in20, then: L1 frozen at its final weights,
one more pass (fresh state) records its spike raster, and two heads are trained on that raster for
8 passes (state reset each pass, weights averaged over passes 5-8, same neuron model, triplet STDP,
lateral inhibitory STDP and weight budget as L1): `l2x4` = 10 bands x 4 per band (40 neurons, 448
synapses), `l2x2` = 10 x 2 (20 neurons, 224); radius 3 L1 bands (each L2 neuron hears 14 of 20
input bands). Each head's drive calibrated to 20 Hz on the 8 training clips' L1 rasters
(exc_scale 2.231 / 2.266). Control `B_hz20_in20_r8`: one layer, radius 8 (hears 15 bands, no
depth). Local screen of Entry 0/1 (lab_01) on Kaggle CPU: qphulong `fp-rate-screen` v13
(B2_hz20, 35 min) and phlongquan v13 (r8, 11 min); readers lda + mlp (3 seeds), no frame reader.
Decision rule fixed before the run: continue if L1 + L2 beats L1 by >= 0.01 EER and beats the
wide layer, or if L2's weights alone clearly carry identity.

**Results** (EER, mlp mean of 3 seeds; replicate noise 0.002-0.004):

| fingerprint | mlp | sd | lda |
|---|---|---|---|
| L1 full (= B_hz20_in20, identical to the digit) | 0.234 | 0.001 | 0.306 |
| L1 weights only | 0.234 | 0.002 | 0.332 |
| input rates only | 0.237 | 0.001 | 0.295 |
| l2x4 weights only | 0.460 | 0.001 | 0.475 |
| l2x2 weights only | 0.464 | 0.001 | 0.477 |
| L1 + l2x4 weights | 0.247 | 0.001 | 0.362 |
| L1 + l2x2 weights | 0.239 | 0.003 | 0.364 |
| all rates incl. l2x4 | 0.240 | 0.003 | 0.323 |
| everything, l2x4 | 0.245 | 0.003 | 0.331 |
| everything, l2x2 | 0.238 | 0.002 | 0.332 |
| control: one layer R 8 (full / weights) | 0.233 / 0.235 | 0.003 / 0.002 | 0.305 / 0.332 |

**Findings.**
- **L2's weights carry almost no speaker identity** (0.46 vs chance 0.5; L1's weights 0.234), and
  adding them makes the fingerprint worse (+0.004 to +0.013): the reader fits their noise.
- **Both heads were healthy**: 20.0 Hz, 0% silent, 0% dead units. Not a firing problem.
- **L2's weights barely depend on the clip.** Raw-weight AUC same-session vs other speaker: L1
  0.992, L2 0.588; same speaker vs other speaker: L1 0.769, L2 0.528. On the 600-clip local test
  the L2 weights moved as far from their initial values as L1's (mean |w - w0| / w0 0.23 vs 0.21)
  but varied 4.6x less across clips (sd / mean 0.089 vs 0.409): they learn the same generic shape
  for every clip. Likely reason (not tested): inhibition, adaptive thresholds and the 20 Hz
  calibration make L1's output statistically alike for every clip, so L2 has little
  speaker-specific timing to learn from.
- **Wider reach does not help either**: radius 8 ties radius 5 on every reader (as r3-r10 in lab_01).
- Decision rule: neither condition holds -> this two-layer version stops here (negative result).
- Monitoring: heartbeat lines appear in Kaggle's log every 5 min while long commands run, and
  `watch_sessions.py` read both live logs; both sessions were healthy throughout.

**Next (user decides).** Write up as negative, or one cheap test of the "evened out" explanation
(L2 also hearing the input layer, or a faster L2 learning rate), or another architecture.

## 2026-10-24 — Experiment 2 at full scale: B2_hz20 extraction (data only, no backend yet)

The user asked for a full-scale run anyway, to make sure the negative screen holds with all data.
Same protocol as lab_01's B_hz20_in20 (k=8 clips/session, vox2 31 shards aug=1, vox1 7 dev aug=0),
variant `B2_hz20` (L1 = B_hz20_in20 + heads l2x4, l2x2). Calibration shipped as
`calibration/calibration_B2_hz20.json` (L1 constants equal B_hz20_in20's; l2_scales l2x4 2.2798,
l2x2 2.3196).

- **Smoke** (qphulong `snnfp-vox2-s31-k8-b2smoke` v1): verify OK, heads 19.7 Hz, 0.283 s/fp (same
  speed as hz20: the L2 heads are cheap).
- **Launch** 38 sessions 11:43-11:54 local (`kernels/schedule_B2.json`, `kernels/launch_B2.log`).
  35 finished (vox2 1.8-5.0 h, vox1 about 1.6 h). Three (phulongquan02 v61 s11, jexinselena v53 s26,
  v57 s30) sat RUNNING with an empty log and no outputs for 5.5 h: they never started. Stopped by the
  user, relaunched 17:50 (v66, v58, v59), all completed in about 4.7 h. Lesson: check every session's
  log about 10 min after launch; a session that has not printed its heartbeat by then has not started.
- **Verification** (`verify_outputs.py`, all 38): ALL OK. vox2 1,562,018 rows (781,009 clean x 2),
  6,112 speakers; vox1 116,855 rows, 1,251 speakers, picks identical to local. L1 19.85-20.44 Hz,
  input 20.31-20.98 Hz, l2x4 19.53-20.06 Hz, l2x2 19.55-20.08 Hz, 0% silent everywhere; calibration
  identical in 38 copies.
- **L1 is bit-identical** to the existing B_hz20_in20 data (vox1 dev_07: weights, in/hid counts, T_ms).
  So the L2 heads are the only difference, and `--stack l1` on this data reproduces the L1 baseline.
- Uploaded by the user as a new version of `qphulong/vox1and2-fingerprints-tripletstdp` (38 files,
  9.50 GB, names and sizes identical to local). That version holds only B2 files. Local npz deleted.

**Next.** Backend runs (`ann_backend.py --version B2_hz20 --stack ...`): l2x4 real vs shuffled
weights, and L1 + l2x4 vs L1 (v64 0.163).

## 2026-10-25 — Experiment 2 backend at full scale: L2 adds nothing (negative, confirmed)

Attention backend, 40 epochs, settings = lab_01 v64, on the B2_hz20 dataset (L1 bit-identical to
B_hz20_in20). Smokes first (qphulong v65, phlongquan v1: peak RAM 8.9 / 8.0 GB, 4.2 / 2.9 min per
epoch, all four code paths ran). Full runs pushed 08:40, all finished (2.2-3.3 h), no stalls.
Histories + logs in `results/ann_B2/`. Single seed each.

| run | best (epoch) | mean ep10-39 | final | rank1 |
|---|---|---|---|---|
| L1 alone, real (lab_01 v64) | 0.1630 (33) | 0.1667 | 0.1653 | 0.402 |
| L1 alone, shuffled (lab_01 v63) | 0.1830 (33) | 0.1852 | 0.1852 | 0.356 |
| L1 + l2x4, real (qphulong v66) | 0.1634 (33) | 0.1672 | 0.1656 | 0.402 |
| L1 + l2x4, shuffled (qphulong v67) | 0.1839 (33) | 0.1860 | 0.1861 | 0.357 |
| L1 + l2x2, real (phlongquan v2) | 0.1635 (33) | 0.1673 | 0.1658 | 0.402 |
| L1 + l2x2, shuffled (phlongquan v3) | 0.1839 (24) | 0.1856 | 0.1863 | 0.355 |

- **Adding L2 does not help.** Per epoch, L1+l2x4 is 0.0005 worse than L1 alone (better on 8/40
  epochs), L1+l2x2 0.0006 worse (12/40). Below single-seed noise, and the sign is against L2.
- **The weight gap is unchanged:** real - shuffled, mean ep10-39, 0.0187 (l2x4), 0.0183 (l2x2) vs
  0.0185 for L1 alone; real better on 39-40/40 epochs in every pair. So all the weight identity
  is L1's; L2's weights add none (as the screen found: L2 weights alone 0.46).
- The shuffle permutes L1 and L2 weights together, so this measures the weights jointly. An
  L2-only shuffle was not run; with L1+L2 = L1 to 0.0005, it would not change the conclusion.
- Conclusion: the screen's negative result holds at full scale. Next step is the user's call.

## 2026-10-25 — Experiment 3 prepared: delay taps on L1 (nothing run yet)

Idea: every input -> L1 pair gets D synapses ("taps"); tap k delivers the spike d_k ms later and has
its own weight. STDP rule, time constants and the per-neuron weight cap unchanged (the cap is
shared by the taps, so they compete). The weight image becomes (D * 4, 11, 40): which lag of each
band mattered, not only how much. zca20 is framed at 25 ms / 10 ms, so the taps are 0/20/40/80 ms
(formant movement, onsets), not pitch periods. Biology: conduction delays and multiple contacts
exist but differ by ~1-20 ms; tens of ms usually come from slow synapses (NMDA) or chains. A
fast/slow-synapse version was considered and deferred: with pair/triplet STDP both taps share the
same spike times and would learn the same weight unless the rule changes too (two changes at once).

- Kernel (`snnfp/network.py`): `delays` parameter; tap k of input i = virtual pre neuron k*n_in + i,
  fed from a ring buffer of the last max(d)+1 steps (Brian2 on_pre delay semantics: the whole on_pre
  pathway runs at arrival). `test_delays.py`: delays=(0,) is bit-identical to the committed network
  (reset, continuous, stacked raster); one tap at 1/7/40 ms == the raster shifted by that much; 4 taps
  give (16, 11, 40) weights that differ between taps.
- Cost (local, uncalibrated): 0.21-0.25 s/clip vs 0.13 s (about 1.7x).
- Version `B_dly4_hz20` = B_hz20_in20 + delays (0, 20, 40, 80), in/hidden recalibrated to 20/20 Hz.
- `evaluate.py`: controls `tapsum.weights`, `tapsum.full` (taps summed back to one weight per pair:
  keeps strength, loses lag) and tap-sum convergence.
- `step0_lags.py` (step 0, local, no STDP): input spikes at 10 ms bins (checked identical to the
  screen's), lagged correlations C_d between inputs <= 5 bands apart. Pass rule fixed before the run:
  mlp EER(rates + C0 + C20/40/80) <= EER(rates + C0) - 0.01.
- `pyramid_design.html`: experiment 2 result, and an experiment 3 section (timing diagram, the JS
  model with taps, per-tap weight images, weight share per tap, plan).

Screen decision rule (agreed 2026-10-25): tapped weights beat no-tap weights 0.234 by >= 0.01
mlp AND beat their own tap sum by >= 0.01. Open: full-scale data size (~4x) if it passes.

## 2026-10-25 — Experiment 3, step 0: the input's 20-80 ms timing adds no identity (no pass)

`step0_lags.py`, local (6000 screen clips, input spikes of B_hz20_in20 at 10 ms bins, 49 s; readers
3 min each). `results/step0_lags.json`.

| features | lda | mlp (3 seeds) |
|---|---|---|
| input rates (= screen `input` 0.2366) | 0.2952 | 0.2364 ± 0.0007 |
| rates + zero-lag co-activation C0 | 0.2137 | 0.2296 ± 0.0045 |
| rates + C0 + lags 20/40/80 ms | 0.2058 | 0.2303 ± 0.0022 |
| lags 20/40/80 ms alone | 0.2210 | 0.2417 ± 0.0064 |

- Sanity: rates reproduce the screen's input control (0.2364 vs 0.2366).
- **Lags add nothing over C0 under the mlp** (+0.0007, rule needed -0.01) -> no pass. Under lda they
  add 0.008 (about 2 noise SDs, unpaired). The lags alone do carry identity (0.242 mlp), but it is
  the same identity C0 already holds: correlations at 20-80 ms mostly repeat the zero-lag pattern
  (the 25 ms / 10 ms framing smooths the input in time).
- By the agreed rule the delay-tap screen is not run (user decides).
- **Side finding:** a plain statistic of the input spikes, rates + zero-lag co-activation, scores
  0.2296 mlp / 0.2137 lda, against the SNN fingerprint's screen 0.2342 mlp (full) / 0.306 lda. On the
  screen the STDP fingerprint does not beat this non-learned input feature (C0 has 3040 dims vs the
  weights' 1760). Single screen split; not yet checked at full scale.

## 2026-10-25 — Experiment 3 screen: delay taps do not help (negative, direct)

Run anyway after the step 0 no-pass, to test the taps directly (user's call). qphulong
`fp-rate-screen` v14 (code e4df2c5), 41 min. Calibration: input 19.86 Hz at in_gain 3.134,
exc_scale 2.011 -> hidden 20.01 Hz (no taps: 2.394); screen 20.45 Hz, 0% silent; 0.624 s/clip/worker
on Kaggle (no taps 0.267: about 2.3x).

| control (mlp, 3 seeds) | no taps (B_hz20_in20) | 4 taps (B_dly4_hz20) |
|---|---|---|
| full | 0.2342 ± 0.0007 | 0.2337 ± 0.0013 |
| weights | 0.2343 ± 0.0016 | 0.2344 ± 0.0012 |
| rates | 0.2375 | 0.2387 |
| taps summed: weights / full | - | 0.2324 ± 0.0023 / 0.2334 ± 0.0015 |
| lda weights / full | 0.3316 / 0.3060 | 0.3283 / 0.3077 |
| session AUC (raw weights) | 0.992 | 0.991 (summed 0.991) |

- Decision rule (agreed): tapped weights must beat 0.2343 by >= 0.01 AND beat their tap sum by
  >= 0.01. Tapped weights 0.2344 (+0.0001), and the tap sum is slightly better (0.2324) -> **fail on
  both**. The extra time dimension adds nothing; the reader does as well or better with the lags
  summed away.
- **Why: the taps hardly learned different lags.** Mean share of a pair's weight per tap (0/20/40/80
  ms): 25.3 / 25.1 / 24.8 / 24.7 % (equal = 25 %), the same for every input type; clip to clip a tap's
  share moves 1.9 points, while the pair's total weight moves 41 % (sd/mean, 1228 pairs present in
  every clip). The four taps are near copies of one weight. Matches step 0: the 25 ms / 10 ms framed
  input carries no extra timing at these lags for STDP to pick out. (The page's toy clip did split
  32/29/25/14 %; its synthetic syllables are sharper than real zca20 input.)
- Experiment 3 closes negative with both the indirect (step 0) and the direct (screen) test. The
  remaining lever for timing would be the input encoding (finer than 10 ms frames), not the network.

## 2026-10-25 — Starting weights are forgotten: per-clip STDP is a fixed function of the clip

After a literature search (STDP on short frames: Dong et al. 2018, Tavanaei & Maida 2017 learn a
shared filter bank across a dataset and use activity, not weights; no per-utterance-weight work,
almost no STDP speaker work), a "learned shared start + per-clip adaptation" (GMM-UBM-like) idea
was proposed. The user expected the start to be forgotten if it is in range; `init_test.py` tests
it (B_hz20_in20, screen calibration, 15 test sessions x 2 clean clips, 32 s local,
`results/init_test.json`). Distances between fingerprints (snapmean weights), relative to
different-speaker distance:

| pair | distance | cosine |
|---|---|---|
| same clip, only the noise seed differs | 0.079 | 0.993 |
| same clip, 3 random starts (in range, at the cap) | 0.077-0.079 | 0.993 |
| same clip, start = mean of 50 training clips | 0.079 | 0.993 |
| same clip, start = another speaker's learned weights | 0.078 | 0.993 |
| same clip, low start (default x 0.3, below the cap) | 0.228 | 0.913 |
| same session, other clip | 0.511 | 0.694 |
| different speakers | 1.000 | -0.064 |

- **In range, the start is erased** to the noise floor (starts as far apart as two speakers end
  0.078 apart). Already after pass 1 the gap between starts is at its plateau (end-of-pass weights,
  0.23-0.25 for every pass 1-8).
- **Out of range it is not:** below the cap the column normalisation never acts (it only scales
  down), so the total weight stays low and the result differs (0.228 = 3x noise).
- So a learned shared start cannot add information: per-clip STDP maps clip -> weights with no
  memory of where it began. Consistent with step 0 (rates + zero-lag co-activation of the input tie
  the STDP weights): the weights behave like a fixed statistic of the clip's input.

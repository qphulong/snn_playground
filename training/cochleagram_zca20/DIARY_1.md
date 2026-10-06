# Result diary — SNN architecture sweep on `cochleagram_zca20`

One entry per round. Written before the next round is proposed, so the history survives even if
the conversation does not.

Phase 2 of `../fingerprint_arch_search/` (`PLAN.md`, Phase 2): run the STDP weight-channel control
on the Phase 1 winning encoding, and find which SNN architecture gives the best fingerprint.
How to run: `RUNNING.md`.

---

## The story so far (plain summary, updated 2026-10-05)

**Before this directory.** The old system (gammatone encoder → STDP network → CNN reader), trained
on the **big** setting (all of VoxCeleb2: ~145.6k recordings from 5994 speakers, full-length
clips), showed that the STDP **weights help identify speakers** beyond plain firing rates
(+0.021 EER, and only when the weights belong to the clip: shuffled weights don't help). That is
the paper's main positive result.

**What we did here.**
1. The encoding search (`../fingerprint_arch_search/`) found a better sound encoder,
   `cochleagram_zca20`: as good as MFCC, but each neuron keeps its frequency band.
2. We put it in the STDP network and compared 10 network designs on a **small, cheap** setting
   (VoxCeleb1, 800 training speakers, ~6400 recordings, only 2 s each). The hidden layer went
   almost silent on the new input, so its drive was calibrated to 5 Hz (Round 0).
3. The first reader (Round 1's big CNN) memorised the small training set; we rebuilt the reader
   with a dev set and small models (Rounds 1–2).

**What we found (Rounds 3–4).**
- The new encoder is **much better** than the old one on the same clips (EER ~0.28–0.31 vs
  ~0.37–0.43).
- But on the small setting, **nothing the STDP network learns adds speaker information**: the
  input neurons' firing rates alone are the best fingerprint. The weights do carry identity by
  themselves, but it is the same information the rates already have.
- **The old system behaves the same on the small setting** (weights add nothing, Round 4a). So
  the new encoder did not break anything: the weight effect is simply **not recognisable at
  small scale**. Either it needs big data / long clips to exist, or the small test is too noisy
  to see it (seed-to-seed spread there reached ±0.027, larger than the 0.021 effect).
- Among the 10 designs, only the **receptive-field width** matters for how much identity the
  weights carry (wider is better: `r5` best). Inhibition and the triplet rule make no difference.

**What it means.** The old big-scale result still stands, but it can only be tested at big scale,
so small quick tests cannot choose the network design for it. The old result itself was
measured with one seed and without a dev set, so it should be re-checked with the stricter
backend before the paper relies on it.

**Next (agreed direction, 2026-10-05):** full-scale runs for both the old system and the
cochleagram system, considering data augmentation. Plan details in the latest round below.

---

## Round 0 — where we start (2026-10-04, nothing run on Kaggle yet)

**The question.** On `cochleagram_zca20` input, (1) which SNN architecture gives the lowest
fingerprint EER, and (2) do the STDP weights still carry speaker identity beyond firing rates
(gap = `ratesonly` − `full` > 0, `wshuf` ≈ `ratesonly`)?

**Reference numbers carried in:**

| what | EER | where |
|---|---|---|
| `cochleagram_zca20` input rates only, LDA (VoxCeleb1 2 s, same split) | 0.3260 | `../fingerprint_arch_search/DIARY.md` Round 5 |
| `cochleagram_zca20` input rates only, MLP (5 seeds) | 0.3335 | same |
| `mfcc` input rates only, LDA / MLP | 0.3280 / 0.3302 | same |
| Old pipeline, full fingerprint, plateau mean (gammatone, VoxCeleb2 → 1, 80 ep) | 0.2381 | `../fingerprint_arch_search/DIARY.md` Round 1 |
| Old pipeline, weight-channel gap | +0.0212 ± 0.0007, 65/65, d = 3.98 | same |

⚠️ The old-pipeline rows are **not comparable** in level: full VoxCeleb2 training (~145.6k clips, 5994 speakers) and
full-length clips vs here 8000 VoxCeleb1 clips of 2 s. Only the gap's sign and its relative size
carry over. The input-rate rows are the same clips and split, but a different reader (LDA/MLP on
rates vs CNN on the fingerprint image).

**Protocol (fixed for every round unless stated):**
- Data: VoxCeleb1, Phase 1 split (seed 1234): 1000 train speakers / 8000 clips, 251 test speakers /
  1004 clips, disjoint, 1 utterance per session, first 2 s. Same calibration clips and per-clip
  noise as Phase 1, so input spikes = Round 5 `cochleagram_zca20` spikes exactly.
- SNN: old triplet-STDP extractor (`be_ann_w_fingerprints/prepare_fingerprints.ipynb`), 8 epochs per
  clip, weights averaged from epoch 4. No heterosynaptic-LTD term (the reference notebook has none).
- Backend: old `FingerprintCNN` + AAMSoftmax, fixed across variants, input `(9, O, H)`; 40 epochs,
  seed 1234, controls paired epoch-for-epoch; no tonotopic roll augmentation.
- Ranking metric: session-free EER, **mean over the plateau e15–39** (n = 25). Best epoch is
  selected on the test set and reported only for reference.
- One seed per run (screening). Two seeds for anything that goes into the paper.

**Variants (one factor each vs `base`):**

| variant | change | image `(4, O, H)` |
|---|---|---|
| `base` | 4 hidden per band (80), R = 3, no wrap, triplet STDP, gated lateral inhibition | (4, 7, 80) |
| `r1` / `r2` / `r5` | R = 1 / 2 / 5 (kernel is 0 at d = R, so `r1` = own band only) | (4, 3/5/11, 80) |
| `h40` / `h160` | 2 / 8 hidden per band | (4, 7, 40/160) |
| `pair` | pair STDP only (A3pre = A3post = 0) | (4, 7, 80) |
| `noinh` | no hidden→hidden inhibition | (4, 7, 80) |
| `typesplit` | hidden slot k receives only input type k | (4, 7, 80) |
| `wrap` | old network's circular band distance | (4, 7, 80) |

**Found while building (local smoke tests, 2026-10-04):**
- **With the old excitatory cap (`NORM_LIMIT_EXC` 1.0455) the hidden layer is almost silent.**
  `base`: 0.02 Hz, 96% of hidden neurons silent (3 clips). Every variant was silent except those
  with few inputs per hidden neuron (`r1` 35% silent, `typesplit` 39%), where each input gets a
  larger share of the same weight budget.
  Raising the cap fixes it: ×2 → 2.0 Hz / 5% silent, ×3 → 5.2 Hz / 0%, ×4 → 8.0 Hz.
  Likely mechanism (not tested): ZCA removes the correlation between neighbouring bands, so input
  spikes no longer arrive together and sum to threshold; the gammatone input had neighbour
  r ≈ 0.51.
- **Decision (user, 2026-10-04): rate-match the hidden layer per variant.** `exc_scale` is
  calibrated on 8 training clips so mean final-epoch hidden rate = 5 Hz (same as the input
  layer). Smoke values: `base` 2.771, `typesplit` 2.344.
  ⚠️ This is a departure from the old network and a confound to state in the write-up: variants
  differ in drive strength by design, so firing level is equalised but not synaptic scale.
- `base`, 40 clips after calibration: hidden 5.47 Hz, 0.1% silent; input 5.13 Hz, 2.7% of input
  neurons silent per clip; **28% of connected weight cells are 0**, mostly depressed to 0 by
  STDP rather than masked for silence.
- Cost: 4.18 s per clip per worker locally → estimated ~2.6 h per variant. **Measured on Kaggle
  (2026-10-04, session 2): `pair` 3.5 h total (drive calibration 508 s + 5.37 s/clip/worker),
  `r1` ≈ 3.4 h → 3 variants per 12 h session, not 4.** ~90% of per-clip time is Brian2 overhead
  (per-step code-object dispatch + code objects rebuilt every `run()`), not the network maths.
- The first two Kaggle sessions (`base wrap typesplit noinh`, `pair r1 r2 r5`) were started before
  the time-budget guard existed; their 4th variant cannot finish before the 12 h kill.

**Open before Round 1:** none blocking. Run the Kaggle smoke (`SMOKE = True`) and check that every
variant calibrates to ≈ 5 Hz (watch for the calibration hitting its bracket edge, logged as
"outside [...]").

---

<!-- 2026-10-05 correction: Round 1 scale was earlier written as "~1M clips"; it is ~145.6k
     (full VoxCeleb2 dev, 1 utterance per session, 5994 speakers). Fixed in place below. -->

## Round 1 — first sweep, all 10 variants (2026-10-05)

**Run:** `ann_backend.ipynb` on Kaggle GPU, raw log in Appendix A (23 min for 30 runs,
~1 s/epoch). Fingerprints from 5 Kaggle prepare runs (2 variants each). Prepare-side tables were
not pasted back; `exc_scale` from the backend headers: base 2.611, h160 2.593, h40 2.640,
noinh 2.397, pair 2.644, r1 2.012, r2 2.445, r5 2.738, typesplit 2.193, wrap 2.647
(calibrated hidden rate 5.0 Hz for all).

**Backend results** (session-free EER, plateau mean e15–39, n = 25; one seed):

| variant | full | ratesonly | wshuf | gap r−f | ± | f<r | d | p | w−f | best full |
|---|---|---|---|---|---|---|---|---|---|---|
| typesplit | **0.3540** | 0.3584 | 0.3560 | +0.0044 | 0.0012 | 19/25 | 0.73 | 1e-3 | +0.0021 | 0.3141 e04 |
| h160 | 0.3588 | 0.3559 | 0.3644 | −0.0029 | 0.0016 | 7/25 | −0.37 | 0.08 | +0.0056 | 0.3227 e07 |
| base | 0.3589 | 0.3634 | 0.3609 | +0.0045 | 0.0008 | 22/25 | 1.09 | 1e-5 | +0.0020 | 0.3212 e08 |
| r5 | 0.3598 | 0.3556 | 0.3583 | −0.0042 | 0.0010 | 4/25 | −0.82 | 4e-4 | −0.0015 | 0.3197 e08 |
| pair | 0.3600 | 0.3601 | 0.3633 | +0.0002 | 0.0008 | 12/25 | 0.04 | 0.83 | +0.0033 | 0.3167 e07 |
| r1 | 0.3602 | 0.3651 | 0.3665 | +0.0049 | 0.0009 | 22/25 | 1.14 | 7e-6 | +0.0064 | 0.3194 e08 |
| wrap | 0.3609 | 0.3630 | 0.3606 | +0.0021 | 0.0008 | 16/25 | 0.52 | 0.02 | −0.0004 | 0.3252 e07 |
| noinh | 0.3628 | 0.3534 | 0.3594 | −0.0094 | 0.0011 | 1/25 | −1.67 | 1e-8 | −0.0034 | 0.3267 e05 |
| r2 | 0.3632 | 0.3627 | 0.3614 | −0.0005 | 0.0008 | 11/25 | −0.12 | 0.55 | −0.0017 | 0.3214 e09 |
| h40 | 0.3654 | 0.3520 | 0.3582 | −0.0134 | 0.0014 | 2/25 | −1.87 | 2e-9 | −0.0073 | 0.3181 e07 |

Same runs, early window e3–9 (computed from the log, before overfitting sets in):

| variant | full | ratesonly | wshuf | gap r−f |
|---|---|---|---|---|
| base | 0.3239 | 0.3284 | 0.3299 | +0.0045 |
| pair | 0.3236 | 0.3284 | 0.3323 | +0.0048 |
| r5 | 0.3253 | 0.3262 | 0.3307 | +0.0009 |
| typesplit | 0.3262 | 0.3345 | 0.3377 | +0.0083 |
| r2 | 0.3295 | 0.3302 | 0.3298 | +0.0007 |
| h40 | 0.3306 | 0.3266 | 0.3281 | −0.0040 |
| wrap | 0.3324 | 0.3314 | 0.3325 | −0.0009 |
| r1 | 0.3328 | 0.3343 | 0.3299 | +0.0016 |
| h160 | 0.3341 | 0.3317 | 0.3406 | −0.0024 |
| noinh | 0.3341 | 0.3266 | 0.3290 | −0.0074 |

**Reading:**
- **The backend overfits within ~8 epochs, so the pre-registered plateau (e15–39) measures
  overfitting, not fingerprint quality.** Every run has the same shape: EER bottoms out at
  e4–9 (~0.32), then rises to ~0.36 while train loss collapses (base/full: 4.7 at e9 → 0.05 at
  e39) and R@1 halves (0.07 → 0.03). 8000 clips / 1000 speakers (8 per speaker) cannot support the
  ~2–3M-parameter CNN that Round 1 trained on ~145.6k VoxCeleb2 clips. `PLATEAU_FROM = 15` was carried
  over from that regime; it was the wrong window for this data (my protocol error).
- **The SNN fingerprint does not beat its own input.** Best-epoch `full` (0.314–0.327, selected on
  the test set, so optimistic) only matches input rates read by LDA (0.326) or a small MLP
  (0.3335) in Phase 1. Plateau `full` (0.354–0.365) is clearly worse. Even `ratesonly` read by this
  CNN (plateau 0.352–0.365) is worse than the Phase 1 MLP on rates: the reader, not the
  fingerprint, sets the level here.
- **No robust weight-channel effect.** Gaps are ±0.005–0.013 with both signs (positive: base, r1,
  typesplit; negative: h40, noinh, r5), vs Round 1's +0.021 at 65/65. `wshuf` mostly ties
  `ratesonly`. The paired ± is an epoch-wise SE inside one run; run-to-run noise is unmeasured
  here (Phase 1 MLP seed SD was ±0.007), so gaps of this size are plausibly noise. Same picture in
  the early window (largest: typesplit +0.0083).
- **Variants are not separable.** Plateau `full` spans 0.354–0.365 (0.011) and the early window
  0.324–0.334 (0.011); the order changes between windows (typesplit 1st → 4th, base 3rd → 1st).
  With one seed and seed noise ~0.007, no architecture wins. typesplit is the only one in the top
  four of both windows with a positive gap in both — weak, worth carrying forward, not a result.
- Caveat on the hidden-rate matching: all variants were forced to 5 Hz with `exc_scale` 2.0–2.7,
  so a variant's "natural" activity level is not part of the comparison (by design).

**Decision:** (proposed) don't rank architectures on this run. Fix the reader first, then re-read
the same 10 npzs (no new extraction needed).

**Changed for next round:** (proposed, user to choose)
- Reader matched to 8000 clips: a small model (e.g. MLP or a 1–2-block CNN, ~10× fewer
  parameters), stronger regularisation, ~12 epochs with the plateau/early-stopping window set
  where EER is still flat (e.g. e4–11).
- An **input-rate-only** control in the same backend (rates of the 80 input neurons only), so every
  row answers "does the SNN beat its input?" with the same reader.
- 2–3 seeds per (variant, control) to measure run-to-run noise; at ~1 s/epoch this is cheap.
- Longer term, if the weight effect needs Round 1's data scale: full VoxCeleb2 extraction is
  infeasible with Brian2 (3.5 h per 9000 clips); it needs the numba port of the SNN.

---

## Round 2 — reader sweep (stage A of the new backend) (2026-10-05)

**Backend:** `ann_backend.ipynb` rewritten (Round 1 version in git `50bff74`). 200 of the 1000
train speakers held out as dev; best epoch = best dev EER; reported = test EER at that epoch; up to
30 epochs, patience 6. New control `inputonly` (input rates only). Same npzs as Round 1.
Stage A = 4 readers × {base, typesplit} × {full, ratesonly, inputonly} × 2 seeds, 48 runs, 8 min.

**Results** (test EER at best-dev epoch, mean ± SD over 2 seeds; dev in parentheses):

| reader | params | variant | full | ratesonly | inputonly | best ep |
|---|---|---|---|---|---|---|
| mlp | 0.72M | base | 0.3100±0.0046 (0.2991) | 0.2825±0.0016 (0.2754) | 0.2843±0.0029 (0.2750) | 25.0 |
| mlp | 0.72M | typesplit | 0.2934±0.0002 (0.2885) | 0.2825±0.0006 (0.2735) | 0.2843±0.0029 (0.2750) | 25.3 |
| mlp_small | 0.35M | base | 0.3095±0.0029 (0.2930) | 0.3081±0.0066 (0.2993) | 0.3194±0.0142 (0.3130) | 22.0 |
| mlp_small | 0.35M | typesplit | 0.2898±0.0005 (0.2862) | 0.3104±0.0015 (0.3019) | 0.3194±0.0142 (0.3130) | 21.0 |
| cnn_small | 0.34M | base | 0.4642±0.0056 (0.4627) | 0.4708±0.0047 (0.4621) | 0.4767±0.0001 (0.4726) | 0.2 |
| cnn_small | 0.34M | typesplit | 0.4650±0.0007 (0.4626) | 0.4665±0.0053 (0.4611) | 0.4724±0.0060 (0.4627) | 0.0 |
| cnn_old | 2.66M | base | 0.3178±0.0117 (0.3145) | 0.3228±0.0098 (0.3203) | 0.3176±0.0034 (0.3147) | 6.3 |
| cnn_old | 2.66M | typesplit | 0.3204±0.0070 (0.3101) | 0.3206±0.0065 (0.3150) | 0.3197±0.0061 (0.3133) | 7.0 |

Mean dev EER (selection): mlp 0.2811, mlp_small 0.3010, cnn_old 0.3147, cnn_small 0.4640 →
**READER = mlp**.

**Reading:**
- **The reader was the bottleneck.** `mlp` reaches 0.28 test EER vs Round 1's 0.32 (best epoch) /
  0.36 (plateau), and beats Phase 1's input-rate baselines (LDA 0.326, MLP 0.3335).
- **The best numbers use no SNN information.** With `mlp`, `inputonly` (80 input rates) = 0.2843
  and `ratesonly` (+ hidden rates) = 0.2825: the hidden layer adds nothing. `full` (+ STDP weights)
  is **worse**: base +0.0275, typesplit +0.0109 over `ratesonly`. The ~2240 weight features act
  as noise for this reader. `cnn_old` shows the same with smaller margins (all three controls
  0.318–0.323).
- **Sanity check passes:** `inputonly` is identical for base and typesplit (0.2843±0.0029, same
  dev), as it must be: the input spikes are the same in every variant.
- **typesplit's weights hurt less than base's** (full − ratesonly +0.011 vs +0.028; `mlp_small`:
  typesplit full is the best of its three controls). Small, 2 seeds; watch in stage B.
- **`cnn_small` failed to train** (best epoch 0, ~0.46 everywhere). Not a reader result; cause
  unknown (needs its epoch log: loss trajectory). Does not change the selection.
- **`mlp` hit the epoch cap** (best epoch ~25 of 30): early stopping never fired, so the cap and
  the cosine schedule, not dev, ended training.

**Decision:** (proposed) stage B with `READER = "mlp"`; raise `MAX_EPOCHS` 30 → 50 so dev early
stopping, not the cap, picks the epoch (a change vs stage A, same for all 10 variants).
Investigate `cnn_small` separately.

**Changed for next round:** (proposed) `MODE = "snn"`, `READER = "mlp"`, `MAX_EPOCHS = 50`.

---

## Round 3 — SNN sweep with the `mlp` reader (stage B) (2026-10-05)

**Run:** `ann_backend.ipynb`, `MODE = "snn"`, `READER = "mlp"`, 10 variants × {full, ratesonly,
wshuf, inputonly} × 3 seeds = 120 runs, 23 min. (Whether `MAX_EPOCHS` was raised to 50 was not
confirmed; assume the stage A setting, 30.)

**Results** (test EER at best-dev epoch, mean ± SD over 3 seeds; gaps paired per seed):

| variant | full | ratesonly | wshuf | inputonly | r−f | + | w−f | + | i−f | + |
|---|---|---|---|---|---|---|---|---|---|---|
| r1 | **0.2909±0.0052** | 0.2832±0.0044 | 0.2996±0.0065 | 0.2796±0.0023 | −0.0077 | 1/3 | +0.0087 | 3/3 | −0.0113 | 0/3 |
| typesplit | 0.2948±0.0024 | 0.2811±0.0025 | 0.3061±0.0019 | 0.2808±0.0063 | −0.0137 | 0/3 | +0.0113 | 3/3 | −0.0140 | 0/3 |
| h40 | 0.3047±0.0072 | 0.2844±0.0017 | 0.3171±0.0046 | 0.2815±0.0022 | −0.0204 | 0/3 | +0.0123 | 3/3 | −0.0233 | 0/3 |
| r2 | 0.3050±0.0036 | 0.2854±0.0019 | 0.3116±0.0011 | 0.2802±0.0058 | −0.0196 | 0/3 | +0.0066 | 3/3 | −0.0248 | 0/3 |
| noinh | 0.3057±0.0044 | 0.2837±0.0039 | 0.3201±0.0020 | 0.2808±0.0063 | −0.0220 | 0/3 | +0.0144 | 3/3 | −0.0249 | 0/3 |
| wrap | 0.3072±0.0040 | 0.2804±0.0010 | 0.3270±0.0014 | 0.2808±0.0063 | −0.0268 | 0/3 | +0.0197 | 3/3 | −0.0264 | 0/3 |
| base | 0.3096±0.0033 | 0.2838±0.0025 | 0.3210±0.0022 | 0.2808±0.0063 | −0.0258 | 0/3 | +0.0114 | 3/3 | −0.0288 | 0/3 |
| pair | 0.3117±0.0033 | 0.2817±0.0014 | 0.3207±0.0041 | 0.2808±0.0063 | −0.0300 | 0/3 | +0.0090 | 3/3 | −0.0309 | 0/3 |
| r5 | 0.3120±0.0027 | 0.2856±0.0004 | 0.3274±0.0053 | 0.2822±0.0007 | −0.0264 | 0/3 | +0.0154 | 3/3 | −0.0298 | 0/3 |
| h160 | 0.3206±0.0043 | 0.2939±0.0045 | 0.3367±0.0034 | 0.2811±0.0023 | −0.0267 | 0/3 | +0.0161 | 3/3 | −0.0395 | 0/3 |

**Reading:**
- **Adding the STDP weights hurts in every variant.** r−f < 0 in 29/30 (variant, seed) pairs;
  i−f < 0 in 30/30. The best fingerprint uses no SNN-specific information: `inputonly` ≈ 0.28.
- **The hidden layer's rates add nothing.** `ratesonly` − `inputonly` is within ±0.004 for 9/10
  variants (h160: +0.013, worse).
- **But the weights still carry clip identity.** w−f > 0 in **30/30** pairs (+0.007 to +0.020):
  a clip's own weights consistently beat a donor speaker's. The information Round 1 found is
  present; for this reader at this data size its value is smaller than its cost.
- **The weight penalty scales with weight dimensionality** (connected cells): r1 960 → −0.008,
  typesplit 560 effective → −0.014, h40/r2 1120–1600 → −0.020, 2240-cell variants −0.022 to
  −0.030, r5/h160 3520–4480 → −0.027. Consistent with a reader that cannot exploit thousands of
  noisy features from ~6400 training clips. The `full` ranking (r1, typesplit first) therefore
  mostly reflects how few weight cells a variant has, not fingerprint quality.
- **Apparent contradiction with tonotopic_plasticity_bound / old Round 1** (there full beat
  rates-only by +0.021 and beat input-rate-only 0.222 vs 0.244). This run differs in five
  confounded factors at once: data scale (~6400 clips / 800 speakers vs ~145.6k clips / 5994 speakers), clip length (2 s vs full
  utterance, so ~4× less audio for STDP), encoding (zca20 vs gammatone), hidden-drive rate
  matching (exc_scale ~2.0–2.7), and reader (MLP vs large CNN). Not attributable yet.
  `inputonly` being identical (0.2808±0.0063) for 6 variants with identical input confirms the
  pipeline is deterministic where it should be.

**Decision:** (proposed) no SNN architecture beats its own input in this setting; don't tune
architectures further until the flip is attributed.

**Changed for next round:** (proposed, user to choose)
- **Attribution control:** extract the OLD pipeline (gammatone 192 input, R = 11, wrap, no
  rate matching) once on this same 2 s VoxCeleb1 split and read it with this backend + `mlp`.
  Negative r−f there too → scale / clip length; positive → zca20 or rate matching.
- Cheap: a `weightsonly` control (weights, rates neutral) to measure the weights' identity
  content alone.

---

## Round 4 — attribution control + `weightsonly` (2026-10-05)

**Question:** is Round 3's flip (weights hurt; tonotopic Round 1 had +0.021) caused by the zca20
pipeline (encoding / rate matching / geometry) or by the setting (2 s clips, ~6400 training
clips, reader)?

**Added:**
- Prepare variant `old`: Round 1's extractor exactly — gammatone 64 ch × {sust, onset, phase} =
  192 input, 192 hidden, R = 11, wrap, cap 1.0455, no rate matching — on the same 2 s split.
  Verified against `_fingerprint_core_2.py` formulas: identical synapses, initial weights,
  inhibitory connectivity/init, Jaccard, and (3, 23, 192) gather map. Input = `gamma_currents`
  with the sweep's label-seeded noise. Local smoke (5 clips): hidden ~1.1–1.6 Hz, ~34–60% of
  hidden neurons silent per clip, ~43–66% weight cells zero.
  The 10 zca20 variants' geometry is unchanged (checked identical).
- Backend control `weightsonly` (weights own, input + hidden rates neutral), now in `snn` mode.
- Backend `attrib` mode: {mlp, cnn_old} × {base, old} × {full, ratesonly, wshuf, inputonly,
  weightsonly} × 3 seeds.

**Confounds to keep in view:** `old` is not one factor vs `base` (encoding, geometry, rate
matching all differ) — it answers "zca20 pipeline vs setting", not which zca20 component.
`old` has ~13.2k weight cells vs 2.2k, so under `mlp` it also has ~5× more features (Round 3
showed the weight penalty grows with weight cells); `cnn_old` is included for that reason.
`old` is not rate matched (as in Round 1), so its hidden layer fires less than the zca20 variants.

---

### Round 4a — `attrib` results (2026-10-05)

60 runs, 28 min. Test EER at best-dev epoch, mean ± SD over 3 seeds; gaps paired per seed.

| reader | variant | full | ratesonly | wshuf | inputonly | weightsonly | r−f | + | w−f | + | i−f | + |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mlp | base | 0.3096±0.0033 | 0.2838±0.0025 | 0.3210±0.0022 | 0.2808±0.0063 | 0.3463±0.0056 | −0.0258 | 0/3 | +0.0114 | 3/3 | −0.0288 | 0/3 |
| mlp | old | 0.4324±0.0101 | 0.4324±0.0017 | 0.4592±0.0031 | 0.4120±0.0070 | 0.4420±0.0073 | +0.0001 | 2/3 | +0.0268 | 3/3 | −0.0204 | 0/3 |
| cnn_old | base | 0.3212±0.0102 | 0.3254±0.0083 | 0.3263±0.0097 | 0.3189±0.0033 | 0.3632±0.0074 | +0.0043 | 3/3 | +0.0052 | 1/3 | −0.0022 | 1/3 |
| cnn_old | old | 0.3724±0.0072 | 0.3758±0.0273 | 0.4449±0.0014 | 0.3796±0.0469 | 0.3944±0.0075 | +0.0033 | 1/3 | +0.0725 | 3/3 | +0.0072 | 1/3 |

**Reading:**
- **Reproducibility:** base/mlp equals Round 3's numbers to 4 decimals in all four shared controls.
- **Attribution: the setting, not zca20.** Round 1's own extractor and reader (`old` / `cnn_old`)
  give r−f = +0.003 (1/3 seeds, ratesonly SD 0.027): a tie, vs +0.0212 at 65/65 epochs in Round 1
  (full utterances, ~145.6k VoxCeleb2 training clips / 5994 speakers). With `mlp`, `old` ties too (+0.0001). The weight
  effect does not survive 2 s clips + ~6400 training clips for either pipeline, so zca20 / rate
  matching is not what removed it. Which setting factor (clip length vs training-set size) is
  untested.
- **Round 3's "weights hurt" is reader-specific.** Under `cnn_old`, base's weights are neutral
  (r−f +0.0043, 3/3 but tiny; i−f −0.0022). The penalty is the `mlp` reader's feature-count
  cost.
- **Weights carry identity, but largely redundant with rates.** weightsonly is well below chance
  (base 0.346 / 0.363, old 0.442 / 0.394) yet adds nothing on top of rates. And wshuf is WORSE
  than ratesonly (old/cnn_old 0.445 vs 0.376; base/mlp 0.321 vs 0.284): the reader relies on the
  weights being consistent with the rates, and a donor's weights mislead it. So **w−f > 0 here
  does not show information beyond rates**; redundant-but-consistent weights produce it too.
  This revises Round 3's reading of w−f (30/30). In Round 1, wshuf tied ratesonly and full beat
  both, which does indicate extra information; that pattern is absent here.
- **zca20 pipeline is far better overall** on the same clips: base 0.31–0.32 vs old 0.37–0.43,
  carried by the input rates (Phase 1 already had gamma input rates at LDA 0.38 vs zca20 0.326).
- Caveat: old/cnn_old has large seed SD in inputonly (±0.047) and ratesonly (±0.027): likely one
  unstable seed; its small gaps are ties.

**Decision:** (proposed) the weight-channel effect is a property of the Round 1 setting (long clips
and/or large training set), not of the encoding. Pending 4b (`snn` + weightsonly). To find which
setting factor matters, extract with longer clips and/or more training speakers; at Brian2's
~3.5 h per 9000 clips that needs the numba port first.

---

### Round 4b — `snn` with `weightsonly` (2026-10-05)

150 runs, 33 min, reader `mlp`. All four Round 3 columns reproduced to 4 decimals for all 10
variants; only `weightsonly` is new.

| variant | weightsonly | Round 3 `full` rank |
|---|---|---|
| r5 | **0.3309±0.0034** | 9 |
| noinh | 0.3429±0.0021 | 5 |
| h160 | 0.3456±0.0052 | 10 |
| base | 0.3463±0.0056 | 7 |
| wrap | 0.3464±0.0047 | 6 |
| h40 | 0.3478±0.0028 | 3 |
| pair | 0.3494±0.0066 | 8 |
| r2 | 0.3573±0.0047 | 4 |
| r1 | 0.4080±0.0055 | 1 |
| typesplit | 0.4221±0.0036 | 2 |

(inputonly ≈ 0.281 for every variant; chance 0.5.)

**Reading:**
- **The `full` ranking inverts the weights' own identity content.** r1 and typesplit rank 1–2 on
  `full` because they have the fewest weight cells (smallest mlp penalty), but their weights
  carry the least identity (0.408 / 0.422). `full` under `mlp` must not be used to choose an
  architecture.
- **Radius drives weight informativeness, cell count does not:** R = 1/2/3/5 → 0.408 / 0.357 /
  0.346 / 0.331, monotonic. h160 (2× base's cells) = base (0.3456 vs 0.3463). typesplit (1 type
  per hidden neuron) is worst: mixing input types into one hidden neuron helps the weights.
- **Inhibition and the triplet term are irrelevant here:** noinh, pair within ±0.003 of base.
- **No variant's weights reach its input:** best weightsonly (r5 0.331) vs inputonly 0.281,
  same reader.

**Decision:** (proposed) close the architecture sweep at this setting: no SNN architecture adds
identity beyond its input with 2 s clips and ~6400 training clips (Rounds 3–4), and the Round 1
extractor behaves the same here (4a). For a scale-up (longer clips and/or more training data,
where Round 1's effect appeared), carry **r5** (possibly wider R), chosen on weightsonly, not on
full. Scale-up needs the numba port of the SNN (Brian2: ~3.5 h per 9000 2 s clips).

---

<!-- ─────────────────────────────────────────────────────────────────────────────
TEMPLATE for each new round — copy below and fill in.

## Round N — <one-line summary of what was tested> (date)

**Variants:** <table — one factor changed per variant>

**Results** (plateau mean e15–39):
| variant | full | ratesonly | wshuf | gap r−f | ± | f<r | w−f | best full |
|---|---|---|---|---|---|---|---|---|

**Reading:**
- <what moved, what didn't, what that implies mechanistically>
- <is the difference bigger than run-to-run noise? (needs a second seed to know)>

**Decision:** <next round / promote / stop> — <why>

**Changed for next round:** <what and why>
────────────────────────────────────────────────────────────────────────────── -->

---

## Appendix A — Round 1 raw Kaggle log (was `round1_results.txt`)

Verbatim `ann_backend.ipynb` log of Round 1 (commit `50bff74` version of the notebook).

<details>
<summary>Show log (1267 lines)</summary>

```text
7.8s 1 0.00s - Debugger warning: It seems that frozen modules are being used, which may
7.8s 2 0.00s - make the debugger miss breakpoints. Please pass -Xfrozen_modules=off
7.8s 3 0.00s - to python to disable frozen modules.
7.8s 4 0.00s - Note: Debugging will proceed. Set PYDEVD_DISABLE_FILE_VALIDATION=1 to disable this validation.
8.4s 5 0.00s - Debugger warning: It seems that frozen modules are being used, which may
8.4s 6 0.00s - make the debugger miss breakpoints. Please pass -Xfrozen_modules=off
8.4s 7 0.00s - to python to disable frozen modules.
8.4s 8 0.00s - Note: Debugging will proceed. Set PYDEVD_DISABLE_FILE_VALIDATION=1 to disable this validation.
17.5s 9 device=cuda  AMP=True
17.5s 10 base       /kaggle/input/datasets/qphulong/cochleagram-zca20-fingerprints-for-snn-arch-sweep/fp_zca20_base.npz
17.5s 11 h160       /kaggle/input/datasets/qphulong/cochleagram-zca20-fingerprints-for-snn-arch-sweep/fp_zca20_h160.npz
17.5s 12 h40        /kaggle/input/datasets/qphulong/cochleagram-zca20-fingerprints-for-snn-arch-sweep/fp_zca20_h40.npz
17.5s 13 noinh      /kaggle/input/datasets/qphulong/cochleagram-zca20-fingerprints-for-snn-arch-sweep/fp_zca20_noinh.npz
17.5s 14 pair       /kaggle/input/datasets/qphulong/cochleagram-zca20-fingerprints-for-snn-arch-sweep/fp_zca20_pair.npz
17.5s 15 r1         /kaggle/input/datasets/qphulong/cochleagram-zca20-fingerprints-for-snn-arch-sweep/fp_zca20_r1.npz
17.5s 16 r2         /kaggle/input/datasets/qphulong/cochleagram-zca20-fingerprints-for-snn-arch-sweep/fp_zca20_r2.npz
17.5s 17 r5         /kaggle/input/datasets/qphulong/cochleagram-zca20-fingerprints-for-snn-arch-sweep/fp_zca20_r5.npz
17.5s 18 typesplit  /kaggle/input/datasets/qphulong/cochleagram-zca20-fingerprints-for-snn-arch-sweep/fp_zca20_typesplit.npz
17.5s 19 wrap       /kaggle/input/datasets/qphulong/cochleagram-zca20-fingerprints-for-snn-arch-sweep/fp_zca20_wrap.npz
18.5s 20 
18.5s 21 ===== base: image (4, 7, 80) | train 8000 / test 1004 | exc_scale 2.611 =====
28.6s 22 [base/full e00] loss=8.138 m=0.00 | EER=0.4183 r1=0.023 (4s)
29.7s 23 [base/full e01] loss=7.602 m=0.01 | EER=0.3544 r1=0.042 (1s)
30.8s 24 [base/full e02] loss=7.428 m=0.03 | EER=0.3491 r1=0.058 (1s)
31.9s 25 [base/full e03] loss=7.081 m=0.04 | EER=0.3232 r1=0.063 (1s)
33.0s 26 [base/full e04] loss=6.376 m=0.05 | EER=0.3241 r1=0.062 (1s)
34.0s 27 [base/full e05] loss=5.792 m=0.07 | EER=0.3261 r1=0.056 (1s)
35.1s 28 [base/full e06] loss=5.306 m=0.08 | EER=0.3216 r1=0.070 (1s)
36.2s 29 [base/full e07] loss=5.034 m=0.09 | EER=0.3234 r1=0.056 (1s)
37.2s 30 [base/full e08] loss=4.852 m=0.11 | EER=0.3212 r1=0.065 (1s)
38.3s 31 [base/full e09] loss=4.736 m=0.12 | EER=0.3274 r1=0.057 (1s)
39.4s 32 [base/full e10] loss=4.546 m=0.13 | EER=0.3349 r1=0.062 (1s)
40.5s 33 [base/full e11] loss=4.428 m=0.15 | EER=0.3354 r1=0.064 (1s)
41.6s 34 [base/full e12] loss=4.176 m=0.16 | EER=0.3381 r1=0.069 (1s)
42.7s 35 [base/full e13] loss=3.962 m=0.17 | EER=0.3380 r1=0.056 (1s)
43.8s 36 [base/full e14] loss=3.745 m=0.19 | EER=0.3338 r1=0.059 (1s)
44.9s 37 [base/full e15] loss=3.455 m=0.20 | EER=0.3366 r1=0.049 (1s)
45.9s 38 [base/full e16] loss=2.996 m=0.20 | EER=0.3440 r1=0.058 (1s)
47.1s 39 [base/full e17] loss=2.470 m=0.20 | EER=0.3554 r1=0.052 (1s)
48.2s 40 [base/full e18] loss=1.967 m=0.20 | EER=0.3552 r1=0.044 (1s)
49.3s 41 [base/full e19] loss=1.496 m=0.20 | EER=0.3552 r1=0.037 (1s)
50.4s 42 [base/full e20] loss=1.126 m=0.20 | EER=0.3545 r1=0.042 (1s)
51.5s 43 [base/full e21] loss=0.802 m=0.20 | EER=0.3637 r1=0.031 (1s)
52.6s 44 [base/full e22] loss=0.585 m=0.20 | EER=0.3598 r1=0.044 (1s)
53.6s 45 [base/full e23] loss=0.410 m=0.20 | EER=0.3586 r1=0.046 (1s)
54.7s 46 [base/full e24] loss=0.289 m=0.20 | EER=0.3611 r1=0.046 (1s)
55.8s 47 [base/full e25] loss=0.206 m=0.20 | EER=0.3627 r1=0.036 (1s)
56.9s 48 [base/full e26] loss=0.156 m=0.20 | EER=0.3599 r1=0.036 (1s)
58.0s 49 [base/full e27] loss=0.118 m=0.20 | EER=0.3621 r1=0.034 (1s)
59.1s 50 [base/full e28] loss=0.097 m=0.20 | EER=0.3616 r1=0.036 (1s)
60.2s 51 [base/full e29] loss=0.080 m=0.20 | EER=0.3652 r1=0.027 (1s)
61.3s 52 [base/full e30] loss=0.071 m=0.20 | EER=0.3657 r1=0.025 (1s)
62.4s 53 [base/full e31] loss=0.066 m=0.20 | EER=0.3600 r1=0.029 (1s)
63.5s 54 [base/full e32] loss=0.062 m=0.20 | EER=0.3593 r1=0.030 (1s)
64.6s 55 [base/full e33] loss=0.057 m=0.20 | EER=0.3619 r1=0.032 (1s)
65.8s 56 [base/full e34] loss=0.052 m=0.20 | EER=0.3613 r1=0.033 (1s)
66.9s 57 [base/full e35] loss=0.048 m=0.20 | EER=0.3632 r1=0.028 (1s)
68.0s 58 [base/full e36] loss=0.051 m=0.20 | EER=0.3600 r1=0.029 (1s)
69.1s 59 [base/full e37] loss=0.050 m=0.20 | EER=0.3612 r1=0.030 (1s)
70.2s 60 [base/full e38] loss=0.047 m=0.20 | EER=0.3625 r1=0.027 (1s)
71.4s 61 [base/full e39] loss=0.048 m=0.20 | EER=0.3614 r1=0.030 (1s)
72.5s 62 [base/ratesonly e00] loss=8.148 m=0.00 | EER=0.4155 r1=0.022 (1s)
73.7s 63 [base/ratesonly e01] loss=7.559 m=0.01 | EER=0.3659 r1=0.034 (1s)
74.8s 64 [base/ratesonly e02] loss=7.355 m=0.03 | EER=0.3497 r1=0.056 (1s)
75.9s 65 [base/ratesonly e03] loss=7.032 m=0.04 | EER=0.3318 r1=0.068 (1s)
77.0s 66 [base/ratesonly e04] loss=6.396 m=0.05 | EER=0.3366 r1=0.063 (1s)
78.1s 67 [base/ratesonly e05] loss=5.762 m=0.07 | EER=0.3253 r1=0.073 (1s)
79.2s 68 [base/ratesonly e06] loss=5.276 m=0.08 | EER=0.3254 r1=0.071 (1s)
80.3s 69 [base/ratesonly e07] loss=4.945 m=0.09 | EER=0.3266 r1=0.070 (1s)
81.4s 70 [base/ratesonly e08] loss=4.742 m=0.11 | EER=0.3258 r1=0.066 (1s)
82.5s 71 [base/ratesonly e09] loss=4.519 m=0.12 | EER=0.3272 r1=0.070 (1s)
83.5s 72 [base/ratesonly e10] loss=4.309 m=0.13 | EER=0.3320 r1=0.068 (1s)
84.6s 73 [base/ratesonly e11] loss=4.151 m=0.15 | EER=0.3321 r1=0.062 (1s)
85.7s 74 [base/ratesonly e12] loss=3.914 m=0.16 | EER=0.3467 r1=0.063 (1s)
86.8s 75 [base/ratesonly e13] loss=3.636 m=0.17 | EER=0.3367 r1=0.059 (1s)
87.8s 76 [base/ratesonly e14] loss=3.436 m=0.19 | EER=0.3473 r1=0.045 (1s)
88.9s 77 [base/ratesonly e15] loss=3.076 m=0.20 | EER=0.3374 r1=0.056 (1s)
90.0s 78 [base/ratesonly e16] loss=2.563 m=0.20 | EER=0.3388 r1=0.044 (1s)
91.1s 79 [base/ratesonly e17] loss=2.107 m=0.20 | EER=0.3553 r1=0.038 (1s)
92.2s 80 [base/ratesonly e18] loss=1.609 m=0.20 | EER=0.3579 r1=0.042 (1s)
93.3s 81 [base/ratesonly e19] loss=1.196 m=0.20 | EER=0.3574 r1=0.041 (1s)
94.4s 82 [base/ratesonly e20] loss=0.866 m=0.20 | EER=0.3642 r1=0.038 (1s)
95.5s 83 [base/ratesonly e21] loss=0.598 m=0.20 | EER=0.3607 r1=0.035 (1s)
96.6s 84 [base/ratesonly e22] loss=0.429 m=0.20 | EER=0.3610 r1=0.040 (1s)
97.8s 85 [base/ratesonly e23] loss=0.291 m=0.20 | EER=0.3619 r1=0.029 (1s)
98.9s 86 [base/ratesonly e24] loss=0.203 m=0.20 | EER=0.3623 r1=0.026 (1s)
100.1s 87 [base/ratesonly e25] loss=0.141 m=0.20 | EER=0.3686 r1=0.029 (1s)
101.2s 88 [base/ratesonly e26] loss=0.107 m=0.20 | EER=0.3658 r1=0.025 (1s)
102.3s 89 [base/ratesonly e27] loss=0.086 m=0.20 | EER=0.3645 r1=0.028 (1s)
103.4s 90 [base/ratesonly e28] loss=0.071 m=0.20 | EER=0.3731 r1=0.028 (1s)
104.5s 91 [base/ratesonly e29] loss=0.063 m=0.20 | EER=0.3706 r1=0.027 (1s)
105.7s 92 [base/ratesonly e30] loss=0.055 m=0.20 | EER=0.3686 r1=0.025 (1s)
106.8s 93 [base/ratesonly e31] loss=0.051 m=0.20 | EER=0.3699 r1=0.028 (1s)
108.0s 94 [base/ratesonly e32] loss=0.048 m=0.20 | EER=0.3684 r1=0.026 (1s)
109.1s 95 [base/ratesonly e33] loss=0.047 m=0.20 | EER=0.3658 r1=0.025 (1s)
110.2s 96 [base/ratesonly e34] loss=0.044 m=0.20 | EER=0.3699 r1=0.027 (1s)
111.4s 97 [base/ratesonly e35] loss=0.044 m=0.20 | EER=0.3685 r1=0.023 (1s)
112.5s 98 [base/ratesonly e36] loss=0.042 m=0.20 | EER=0.3659 r1=0.025 (1s)
113.6s 99 [base/ratesonly e37] loss=0.042 m=0.20 | EER=0.3698 r1=0.025 (1s)
114.7s 100 [base/ratesonly e38] loss=0.043 m=0.20 | EER=0.3691 r1=0.023 (1s)
115.8s 101 [base/ratesonly e39] loss=0.042 m=0.20 | EER=0.3692 r1=0.026 (1s)
117.0s 102 [base/wshuf e00] loss=8.155 m=0.00 | EER=0.4243 r1=0.022 (1s)
118.1s 103 [base/wshuf e01] loss=7.625 m=0.01 | EER=0.3666 r1=0.029 (1s)
119.2s 104 [base/wshuf e02] loss=7.419 m=0.03 | EER=0.3440 r1=0.054 (1s)
120.3s 105 [base/wshuf e03] loss=7.073 m=0.04 | EER=0.3348 r1=0.052 (1s)
121.5s 106 [base/wshuf e04] loss=6.380 m=0.05 | EER=0.3300 r1=0.059 (1s)
122.6s 107 [base/wshuf e05] loss=5.739 m=0.07 | EER=0.3280 r1=0.068 (1s)
123.7s 108 [base/wshuf e06] loss=5.243 m=0.08 | EER=0.3331 r1=0.062 (1s)
124.8s 109 [base/wshuf e07] loss=4.952 m=0.09 | EER=0.3299 r1=0.057 (1s)
125.9s 110 [base/wshuf e08] loss=4.692 m=0.11 | EER=0.3222 r1=0.063 (1s)
126.9s 111 [base/wshuf e09] loss=4.501 m=0.12 | EER=0.3313 r1=0.057 (1s)
128.0s 112 [base/wshuf e10] loss=4.268 m=0.13 | EER=0.3320 r1=0.048 (1s)
129.1s 113 [base/wshuf e11] loss=4.091 m=0.15 | EER=0.3359 r1=0.055 (1s)
130.2s 114 [base/wshuf e12] loss=3.746 m=0.16 | EER=0.3449 r1=0.051 (1s)
131.3s 115 [base/wshuf e13] loss=3.521 m=0.17 | EER=0.3439 r1=0.055 (1s)
132.4s 116 [base/wshuf e14] loss=3.299 m=0.19 | EER=0.3459 r1=0.045 (1s)
133.4s 117 [base/wshuf e15] loss=2.983 m=0.20 | EER=0.3563 r1=0.046 (1s)
134.5s 118 [base/wshuf e16] loss=2.497 m=0.20 | EER=0.3407 r1=0.044 (1s)
135.6s 119 [base/wshuf e17] loss=2.005 m=0.20 | EER=0.3486 r1=0.041 (1s)
136.7s 120 [base/wshuf e18] loss=1.563 m=0.20 | EER=0.3545 r1=0.037 (1s)
137.7s 121 [base/wshuf e19] loss=1.160 m=0.20 | EER=0.3558 r1=0.035 (1s)
138.8s 122 [base/wshuf e20] loss=0.817 m=0.20 | EER=0.3586 r1=0.032 (1s)
139.9s 123 [base/wshuf e21] loss=0.553 m=0.20 | EER=0.3526 r1=0.032 (1s)
140.9s 124 [base/wshuf e22] loss=0.379 m=0.20 | EER=0.3579 r1=0.035 (1s)
142.0s 125 [base/wshuf e23] loss=0.281 m=0.20 | EER=0.3606 r1=0.040 (1s)
143.1s 126 [base/wshuf e24] loss=0.206 m=0.20 | EER=0.3653 r1=0.037 (1s)
144.2s 127 [base/wshuf e25] loss=0.138 m=0.20 | EER=0.3631 r1=0.038 (1s)
145.2s 128 [base/wshuf e26] loss=0.111 m=0.20 | EER=0.3592 r1=0.039 (1s)
146.3s 129 [base/wshuf e27] loss=0.083 m=0.20 | EER=0.3657 r1=0.038 (1s)
147.4s 130 [base/wshuf e28] loss=0.071 m=0.20 | EER=0.3666 r1=0.034 (1s)
148.5s 131 [base/wshuf e29] loss=0.062 m=0.20 | EER=0.3646 r1=0.037 (1s)
149.6s 132 [base/wshuf e30] loss=0.052 m=0.20 | EER=0.3673 r1=0.035 (1s)
150.6s 133 [base/wshuf e31] loss=0.050 m=0.20 | EER=0.3665 r1=0.034 (1s)
151.8s 134 [base/wshuf e32] loss=0.050 m=0.20 | EER=0.3646 r1=0.034 (1s)
152.8s 135 [base/wshuf e33] loss=0.045 m=0.20 | EER=0.3639 r1=0.033 (1s)
154.0s 136 [base/wshuf e34] loss=0.041 m=0.20 | EER=0.3639 r1=0.035 (1s)
155.1s 137 [base/wshuf e35] loss=0.040 m=0.20 | EER=0.3640 r1=0.036 (1s)
156.2s 138 [base/wshuf e36] loss=0.039 m=0.20 | EER=0.3645 r1=0.033 (1s)
157.3s 139 [base/wshuf e37] loss=0.041 m=0.20 | EER=0.3667 r1=0.035 (1s)
158.4s 140 [base/wshuf e38] loss=0.038 m=0.20 | EER=0.3652 r1=0.035 (1s)
159.5s 141 [base/wshuf e39] loss=0.040 m=0.20 | EER=0.3656 r1=0.034 (1s)
160.5s 142 
160.5s 143 ===== h160: image (4, 7, 160) | train 8000 / test 1004 | exc_scale 2.593 =====
162.3s 144 [h160/full e00] loss=8.228 m=0.00 | EER=0.4509 r1=0.010 (2s)
163.8s 145 [h160/full e01] loss=7.941 m=0.01 | EER=0.4246 r1=0.026 (2s)
165.3s 146 [h160/full e02] loss=7.996 m=0.03 | EER=0.3793 r1=0.052 (1s)
166.8s 147 [h160/full e03] loss=7.701 m=0.04 | EER=0.3378 r1=0.060 (2s)
168.3s 148 [h160/full e04] loss=7.205 m=0.05 | EER=0.3466 r1=0.054 (2s)
169.8s 149 [h160/full e05] loss=6.610 m=0.07 | EER=0.3446 r1=0.055 (2s)
171.4s 150 [h160/full e06] loss=6.219 m=0.08 | EER=0.3284 r1=0.057 (2s)
172.9s 151 [h160/full e07] loss=5.954 m=0.09 | EER=0.3227 r1=0.065 (1s)
174.4s 152 [h160/full e08] loss=5.778 m=0.11 | EER=0.3301 r1=0.070 (2s)
175.9s 153 [h160/full e09] loss=5.682 m=0.12 | EER=0.3282 r1=0.058 (2s)
177.4s 154 [h160/full e10] loss=5.496 m=0.13 | EER=0.3259 r1=0.068 (2s)
178.9s 155 [h160/full e11] loss=5.430 m=0.15 | EER=0.3252 r1=0.065 (1s)
180.4s 156 [h160/full e12] loss=5.270 m=0.16 | EER=0.3301 r1=0.072 (1s)
182.0s 157 [h160/full e13] loss=5.235 m=0.17 | EER=0.3356 r1=0.051 (2s)
183.5s 158 [h160/full e14] loss=5.106 m=0.19 | EER=0.3409 r1=0.059 (1s)
184.9s 159 [h160/full e15] loss=4.886 m=0.20 | EER=0.3314 r1=0.047 (1s)
186.4s 160 [h160/full e16] loss=4.433 m=0.20 | EER=0.3425 r1=0.057 (2s)
188.0s 161 [h160/full e17] loss=3.946 m=0.20 | EER=0.3427 r1=0.054 (2s)
189.4s 162 [h160/full e18] loss=3.296 m=0.20 | EER=0.3373 r1=0.051 (1s)
191.0s 163 [h160/full e19] loss=2.817 m=0.20 | EER=0.3479 r1=0.050 (2s)
192.5s 164 [h160/full e20] loss=2.340 m=0.20 | EER=0.3440 r1=0.047 (2s)
194.0s 165 [h160/full e21] loss=1.842 m=0.20 | EER=0.3540 r1=0.050 (2s)
195.5s 166 [h160/full e22] loss=1.455 m=0.20 | EER=0.3592 r1=0.044 (2s)
197.1s 167 [h160/full e23] loss=1.133 m=0.20 | EER=0.3512 r1=0.047 (2s)
198.6s 168 [h160/full e24] loss=0.859 m=0.20 | EER=0.3624 r1=0.041 (2s)
200.1s 169 [h160/full e25] loss=0.594 m=0.20 | EER=0.3586 r1=0.049 (2s)
201.7s 170 [h160/full e26] loss=0.439 m=0.20 | EER=0.3566 r1=0.043 (2s)
203.2s 171 [h160/full e27] loss=0.324 m=0.20 | EER=0.3672 r1=0.045 (2s)
204.7s 172 [h160/full e28] loss=0.229 m=0.20 | EER=0.3605 r1=0.054 (2s)
206.2s 173 [h160/full e29] loss=0.187 m=0.20 | EER=0.3639 r1=0.039 (2s)
207.7s 174 [h160/full e30] loss=0.157 m=0.20 | EER=0.3646 r1=0.042 (2s)
209.3s 175 [h160/full e31] loss=0.135 m=0.20 | EER=0.3685 r1=0.043 (2s)
210.8s 176 [h160/full e32] loss=0.120 m=0.20 | EER=0.3678 r1=0.044 (2s)
212.3s 177 [h160/full e33] loss=0.105 m=0.20 | EER=0.3698 r1=0.045 (2s)
213.8s 178 [h160/full e34] loss=0.096 m=0.20 | EER=0.3709 r1=0.044 (2s)
215.4s 179 [h160/full e35] loss=0.090 m=0.20 | EER=0.3669 r1=0.047 (2s)
216.9s 180 [h160/full e36] loss=0.093 m=0.20 | EER=0.3704 r1=0.049 (2s)
218.4s 181 [h160/full e37] loss=0.093 m=0.20 | EER=0.3730 r1=0.046 (1s)
219.9s 182 [h160/full e38] loss=0.086 m=0.20 | EER=0.3692 r1=0.047 (1s)
221.4s 183 [h160/full e39] loss=0.089 m=0.20 | EER=0.3705 r1=0.046 (2s)
223.0s 184 [h160/ratesonly e00] loss=8.230 m=0.00 | EER=0.4555 r1=0.016 (2s)
224.5s 185 [h160/ratesonly e01] loss=7.916 m=0.01 | EER=0.4163 r1=0.031 (2s)
226.0s 186 [h160/ratesonly e02] loss=7.969 m=0.03 | EER=0.3819 r1=0.051 (1s)
227.5s 187 [h160/ratesonly e03] loss=7.730 m=0.04 | EER=0.3369 r1=0.054 (2s)
229.0s 188 [h160/ratesonly e04] loss=7.160 m=0.05 | EER=0.3552 r1=0.053 (2s)
230.6s 189 [h160/ratesonly e05] loss=6.607 m=0.07 | EER=0.3308 r1=0.059 (2s)
232.1s 190 [h160/ratesonly e06] loss=6.167 m=0.08 | EER=0.3247 r1=0.066 (2s)
233.6s 191 [h160/ratesonly e07] loss=5.928 m=0.09 | EER=0.3227 r1=0.052 (1s)
235.1s 192 [h160/ratesonly e08] loss=5.720 m=0.11 | EER=0.3240 r1=0.068 (2s)
236.6s 193 [h160/ratesonly e09] loss=5.553 m=0.12 | EER=0.3273 r1=0.069 (2s)
238.2s 194 [h160/ratesonly e10] loss=5.362 m=0.13 | EER=0.3315 r1=0.074 (2s)
239.7s 195 [h160/ratesonly e11] loss=5.331 m=0.15 | EER=0.3380 r1=0.075 (2s)
241.2s 196 [h160/ratesonly e12] loss=5.129 m=0.16 | EER=0.3450 r1=0.075 (2s)
242.7s 197 [h160/ratesonly e13] loss=5.025 m=0.17 | EER=0.3306 r1=0.064 (2s)
244.2s 198 [h160/ratesonly e14] loss=4.842 m=0.19 | EER=0.3348 r1=0.060 (2s)
245.7s 199 [h160/ratesonly e15] loss=4.647 m=0.20 | EER=0.3329 r1=0.065 (1s)
247.2s 200 [h160/ratesonly e16] loss=4.127 m=0.20 | EER=0.3379 r1=0.061 (2s)
248.7s 201 [h160/ratesonly e17] loss=3.604 m=0.20 | EER=0.3466 r1=0.054 (2s)
250.2s 202 [h160/ratesonly e18] loss=2.936 m=0.20 | EER=0.3502 r1=0.056 (1s)
251.7s 203 [h160/ratesonly e19] loss=2.524 m=0.20 | EER=0.3588 r1=0.049 (2s)
253.3s 204 [h160/ratesonly e20] loss=1.994 m=0.20 | EER=0.3599 r1=0.056 (2s)
254.8s 205 [h160/ratesonly e21] loss=1.557 m=0.20 | EER=0.3492 r1=0.043 (2s)
256.3s 206 [h160/ratesonly e22] loss=1.188 m=0.20 | EER=0.3586 r1=0.041 (1s)
257.8s 207 [h160/ratesonly e23] loss=0.886 m=0.20 | EER=0.3540 r1=0.036 (2s)
259.3s 208 [h160/ratesonly e24] loss=0.681 m=0.20 | EER=0.3560 r1=0.038 (2s)
260.9s 209 [h160/ratesonly e25] loss=0.469 m=0.20 | EER=0.3533 r1=0.029 (2s)
262.5s 210 [h160/ratesonly e26] loss=0.336 m=0.20 | EER=0.3558 r1=0.030 (2s)
264.0s 211 [h160/ratesonly e27] loss=0.244 m=0.20 | EER=0.3552 r1=0.033 (2s)
265.5s 212 [h160/ratesonly e28] loss=0.190 m=0.20 | EER=0.3565 r1=0.030 (2s)
267.0s 213 [h160/ratesonly e29] loss=0.153 m=0.20 | EER=0.3618 r1=0.029 (2s)
268.6s 214 [h160/ratesonly e30] loss=0.123 m=0.20 | EER=0.3683 r1=0.028 (2s)
270.1s 215 [h160/ratesonly e31] loss=0.115 m=0.20 | EER=0.3605 r1=0.032 (1s)
271.6s 216 [h160/ratesonly e32] loss=0.100 m=0.20 | EER=0.3614 r1=0.032 (2s)
273.1s 217 [h160/ratesonly e33] loss=0.089 m=0.20 | EER=0.3588 r1=0.030 (1s)
274.6s 218 [h160/ratesonly e34] loss=0.081 m=0.20 | EER=0.3612 r1=0.032 (2s)
276.1s 219 [h160/ratesonly e35] loss=0.080 m=0.20 | EER=0.3619 r1=0.032 (2s)
277.7s 220 [h160/ratesonly e36] loss=0.078 m=0.20 | EER=0.3606 r1=0.031 (2s)
279.2s 221 [h160/ratesonly e37] loss=0.080 m=0.20 | EER=0.3592 r1=0.034 (1s)
280.7s 222 [h160/ratesonly e38] loss=0.077 m=0.20 | EER=0.3597 r1=0.034 (2s)
282.2s 223 [h160/ratesonly e39] loss=0.077 m=0.20 | EER=0.3599 r1=0.033 (2s)
283.8s 224 [h160/wshuf e00] loss=8.239 m=0.00 | EER=0.4549 r1=0.012 (2s)
285.4s 225 [h160/wshuf e01] loss=7.963 m=0.01 | EER=0.4369 r1=0.019 (2s)
286.8s 226 [h160/wshuf e02] loss=8.064 m=0.03 | EER=0.3759 r1=0.042 (1s)
288.3s 227 [h160/wshuf e03] loss=7.748 m=0.04 | EER=0.3643 r1=0.044 (2s)
289.9s 228 [h160/wshuf e04] loss=7.227 m=0.05 | EER=0.3546 r1=0.055 (2s)
291.4s 229 [h160/wshuf e05] loss=6.630 m=0.07 | EER=0.3400 r1=0.056 (2s)
293.0s 230 [h160/wshuf e06] loss=6.231 m=0.08 | EER=0.3320 r1=0.057 (2s)
294.4s 231 [h160/wshuf e07] loss=5.974 m=0.09 | EER=0.3265 r1=0.055 (1s)
296.0s 232 [h160/wshuf e08] loss=5.748 m=0.11 | EER=0.3321 r1=0.077 (2s)
297.5s 233 [h160/wshuf e09] loss=5.581 m=0.12 | EER=0.3347 r1=0.056 (2s)
299.0s 234 [h160/wshuf e10] loss=5.424 m=0.13 | EER=0.3300 r1=0.056 (2s)
300.5s 235 [h160/wshuf e11] loss=5.391 m=0.15 | EER=0.3293 r1=0.048 (1s)
302.0s 236 [h160/wshuf e12] loss=5.171 m=0.16 | EER=0.3406 r1=0.058 (2s)
303.6s 237 [h160/wshuf e13] loss=5.053 m=0.17 | EER=0.3408 r1=0.065 (2s)
305.1s 238 [h160/wshuf e14] loss=4.862 m=0.19 | EER=0.3426 r1=0.060 (1s)
306.5s 239 [h160/wshuf e15] loss=4.586 m=0.20 | EER=0.3333 r1=0.063 (1s)
308.0s 240 [h160/wshuf e16] loss=4.099 m=0.20 | EER=0.3466 r1=0.048 (2s)
309.5s 241 [h160/wshuf e17] loss=3.598 m=0.20 | EER=0.3526 r1=0.044 (1s)
311.1s 242 [h160/wshuf e18] loss=2.969 m=0.20 | EER=0.3514 r1=0.049 (2s)
312.6s 243 [h160/wshuf e19] loss=2.472 m=0.20 | EER=0.3590 r1=0.040 (2s)
314.1s 244 [h160/wshuf e20] loss=1.986 m=0.20 | EER=0.3486 r1=0.052 (2s)
315.6s 245 [h160/wshuf e21] loss=1.526 m=0.20 | EER=0.3601 r1=0.036 (2s)
317.1s 246 [h160/wshuf e22] loss=1.192 m=0.20 | EER=0.3620 r1=0.048 (2s)
318.7s 247 [h160/wshuf e23] loss=0.870 m=0.20 | EER=0.3638 r1=0.044 (2s)
320.2s 248 [h160/wshuf e24] loss=0.647 m=0.20 | EER=0.3626 r1=0.044 (2s)
321.7s 249 [h160/wshuf e25] loss=0.430 m=0.20 | EER=0.3654 r1=0.036 (2s)
323.3s 250 [h160/wshuf e26] loss=0.321 m=0.20 | EER=0.3706 r1=0.049 (2s)
324.8s 251 [h160/wshuf e27] loss=0.228 m=0.20 | EER=0.3685 r1=0.037 (2s)
326.4s 252 [h160/wshuf e28] loss=0.174 m=0.20 | EER=0.3666 r1=0.044 (2s)
327.9s 253 [h160/wshuf e29] loss=0.144 m=0.20 | EER=0.3691 r1=0.039 (2s)
329.4s 254 [h160/wshuf e30] loss=0.118 m=0.20 | EER=0.3727 r1=0.041 (2s)
331.0s 255 [h160/wshuf e31] loss=0.104 m=0.20 | EER=0.3705 r1=0.038 (2s)
332.5s 256 [h160/wshuf e32] loss=0.096 m=0.20 | EER=0.3719 r1=0.039 (2s)
334.0s 257 [h160/wshuf e33] loss=0.084 m=0.20 | EER=0.3745 r1=0.037 (1s)
335.5s 258 [h160/wshuf e34] loss=0.078 m=0.20 | EER=0.3743 r1=0.036 (2s)
337.0s 259 [h160/wshuf e35] loss=0.072 m=0.20 | EER=0.3685 r1=0.038 (2s)
338.6s 260 [h160/wshuf e36] loss=0.075 m=0.20 | EER=0.3751 r1=0.038 (2s)
340.1s 261 [h160/wshuf e37] loss=0.072 m=0.20 | EER=0.3766 r1=0.039 (2s)
341.6s 262 [h160/wshuf e38] loss=0.073 m=0.20 | EER=0.3738 r1=0.038 (2s)
343.1s 263 [h160/wshuf e39] loss=0.071 m=0.20 | EER=0.3733 r1=0.036 (2s)
343.4s 264 
343.4s 265 ===== h40: image (4, 7, 40) | train 8000 / test 1004 | exc_scale 2.640 =====
344.6s 266 [h40/full e00] loss=8.044 m=0.00 | EER=0.3645 r1=0.038 (1s)
345.5s 267 [h40/full e01] loss=7.407 m=0.01 | EER=0.3228 r1=0.047 (1s)
346.4s 268 [h40/full e02] loss=7.202 m=0.03 | EER=0.3254 r1=0.055 (1s)
347.4s 269 [h40/full e03] loss=6.936 m=0.04 | EER=0.3452 r1=0.061 (1s)
348.4s 270 [h40/full e04] loss=6.391 m=0.05 | EER=0.3325 r1=0.069 (1s)
349.4s 271 [h40/full e05] loss=5.734 m=0.07 | EER=0.3278 r1=0.067 (1s)
350.4s 272 [h40/full e06] loss=5.302 m=0.08 | EER=0.3326 r1=0.069 (1s)
351.4s 273 [h40/full e07] loss=4.954 m=0.09 | EER=0.3181 r1=0.059 (1s)
352.3s 274 [h40/full e08] loss=4.789 m=0.11 | EER=0.3296 r1=0.057 (1s)
353.2s 275 [h40/full e09] loss=4.607 m=0.12 | EER=0.3286 r1=0.061 (1s)
354.2s 276 [h40/full e10] loss=4.395 m=0.13 | EER=0.3406 r1=0.059 (1s)
355.1s 277 [h40/full e11] loss=4.250 m=0.15 | EER=0.3350 r1=0.069 (1s)
356.0s 278 [h40/full e12] loss=4.000 m=0.16 | EER=0.3420 r1=0.062 (1s)
357.0s 279 [h40/full e13] loss=3.767 m=0.17 | EER=0.3472 r1=0.070 (1s)
358.0s 280 [h40/full e14] loss=3.527 m=0.19 | EER=0.3492 r1=0.063 (1s)
359.0s 281 [h40/full e15] loss=3.203 m=0.20 | EER=0.3440 r1=0.051 (1s)
359.9s 282 [h40/full e16] loss=2.693 m=0.20 | EER=0.3408 r1=0.043 (1s)
360.9s 283 [h40/full e17] loss=2.251 m=0.20 | EER=0.3611 r1=0.053 (1s)
361.9s 284 [h40/full e18] loss=1.711 m=0.20 | EER=0.3639 r1=0.047 (1s)
362.9s 285 [h40/full e19] loss=1.307 m=0.20 | EER=0.3556 r1=0.044 (1s)
363.8s 286 [h40/full e20] loss=0.942 m=0.20 | EER=0.3613 r1=0.053 (1s)
364.8s 287 [h40/full e21] loss=0.625 m=0.20 | EER=0.3636 r1=0.046 (1s)
365.8s 288 [h40/full e22] loss=0.438 m=0.20 | EER=0.3660 r1=0.051 (1s)
366.8s 289 [h40/full e23] loss=0.312 m=0.20 | EER=0.3699 r1=0.043 (1s)
367.7s 290 [h40/full e24] loss=0.220 m=0.20 | EER=0.3705 r1=0.046 (1s)
368.7s 291 [h40/full e25] loss=0.144 m=0.20 | EER=0.3639 r1=0.046 (1s)
369.6s 292 [h40/full e26] loss=0.116 m=0.20 | EER=0.3725 r1=0.038 (1s)
370.6s 293 [h40/full e27] loss=0.082 m=0.20 | EER=0.3712 r1=0.042 (1s)
371.6s 294 [h40/full e28] loss=0.070 m=0.20 | EER=0.3703 r1=0.051 (1s)
372.6s 295 [h40/full e29] loss=0.063 m=0.20 | EER=0.3664 r1=0.045 (1s)
373.5s 296 [h40/full e30] loss=0.052 m=0.20 | EER=0.3684 r1=0.051 (1s)
374.4s 297 [h40/full e31] loss=0.051 m=0.20 | EER=0.3665 r1=0.047 (1s)
375.4s 298 [h40/full e32] loss=0.045 m=0.20 | EER=0.3685 r1=0.051 (1s)
376.2s 299 [h40/full e33] loss=0.044 m=0.20 | EER=0.3692 r1=0.048 (1s)
377.2s 300 [h40/full e34] loss=0.040 m=0.20 | EER=0.3725 r1=0.046 (1s)
378.1s 301 [h40/full e35] loss=0.039 m=0.20 | EER=0.3713 r1=0.047 (1s)
379.0s 302 [h40/full e36] loss=0.039 m=0.20 | EER=0.3674 r1=0.047 (1s)
380.0s 303 [h40/full e37] loss=0.039 m=0.20 | EER=0.3698 r1=0.046 (1s)
381.0s 304 [h40/full e38] loss=0.038 m=0.20 | EER=0.3718 r1=0.046 (1s)
381.9s 305 [h40/full e39] loss=0.039 m=0.20 | EER=0.3692 r1=0.050 (1s)
382.9s 306 [h40/ratesonly e00] loss=8.001 m=0.00 | EER=0.3813 r1=0.040 (1s)
383.9s 307 [h40/ratesonly e01] loss=7.318 m=0.01 | EER=0.3213 r1=0.054 (1s)
384.8s 308 [h40/ratesonly e02] loss=7.102 m=0.03 | EER=0.3393 r1=0.047 (1s)
385.8s 309 [h40/ratesonly e03] loss=6.844 m=0.04 | EER=0.3333 r1=0.055 (1s)
386.7s 310 [h40/ratesonly e04] loss=6.340 m=0.05 | EER=0.3280 r1=0.057 (1s)
387.6s 311 [h40/ratesonly e05] loss=5.637 m=0.07 | EER=0.3297 r1=0.067 (1s)
388.6s 312 [h40/ratesonly e06] loss=5.209 m=0.08 | EER=0.3227 r1=0.071 (1s)
389.5s 313 [h40/ratesonly e07] loss=4.864 m=0.09 | EER=0.3247 r1=0.063 (1s)
390.4s 314 [h40/ratesonly e08] loss=4.647 m=0.11 | EER=0.3244 r1=0.058 (1s)
391.4s 315 [h40/ratesonly e09] loss=4.450 m=0.12 | EER=0.3235 r1=0.052 (1s)
392.4s 316 [h40/ratesonly e10] loss=4.186 m=0.13 | EER=0.3289 r1=0.063 (1s)
393.4s 317 [h40/ratesonly e11] loss=4.008 m=0.15 | EER=0.3249 r1=0.057 (1s)
394.3s 318 [h40/ratesonly e12] loss=3.700 m=0.16 | EER=0.3393 r1=0.060 (1s)
395.3s 319 [h40/ratesonly e13] loss=3.463 m=0.17 | EER=0.3354 r1=0.063 (1s)
396.2s 320 [h40/ratesonly e14] loss=3.190 m=0.19 | EER=0.3412 r1=0.061 (1s)
397.2s 321 [h40/ratesonly e15] loss=2.889 m=0.20 | EER=0.3466 r1=0.038 (1s)
398.1s 322 [h40/ratesonly e16] loss=2.403 m=0.20 | EER=0.3513 r1=0.044 (1s)
399.0s 323 [h40/ratesonly e17] loss=1.946 m=0.20 | EER=0.3448 r1=0.042 (1s)
400.0s 324 [h40/ratesonly e18] loss=1.435 m=0.20 | EER=0.3438 r1=0.046 (1s)
400.9s 325 [h40/ratesonly e19] loss=1.051 m=0.20 | EER=0.3499 r1=0.040 (1s)
401.9s 326 [h40/ratesonly e20] loss=0.704 m=0.20 | EER=0.3506 r1=0.037 (1s)
402.8s 327 [h40/ratesonly e21] loss=0.483 m=0.20 | EER=0.3525 r1=0.043 (1s)
403.8s 328 [h40/ratesonly e22] loss=0.326 m=0.20 | EER=0.3498 r1=0.044 (1s)
404.7s 329 [h40/ratesonly e23] loss=0.224 m=0.20 | EER=0.3489 r1=0.038 (1s)
405.7s 330 [h40/ratesonly e24] loss=0.162 m=0.20 | EER=0.3487 r1=0.039 (1s)
406.6s 331 [h40/ratesonly e25] loss=0.113 m=0.20 | EER=0.3493 r1=0.036 (1s)
407.6s 332 [h40/ratesonly e26] loss=0.088 m=0.20 | EER=0.3545 r1=0.036 (1s)
408.5s 333 [h40/ratesonly e27] loss=0.061 m=0.20 | EER=0.3541 r1=0.031 (1s)
409.5s 334 [h40/ratesonly e28] loss=0.057 m=0.20 | EER=0.3548 r1=0.035 (1s)
410.4s 335 [h40/ratesonly e29] loss=0.050 m=0.20 | EER=0.3518 r1=0.034 (1s)
411.4s 336 [h40/ratesonly e30] loss=0.047 m=0.20 | EER=0.3571 r1=0.032 (1s)
412.4s 337 [h40/ratesonly e31] loss=0.045 m=0.20 | EER=0.3574 r1=0.031 (1s)
413.4s 338 [h40/ratesonly e32] loss=0.039 m=0.20 | EER=0.3566 r1=0.031 (1s)
414.3s 339 [h40/ratesonly e33] loss=0.037 m=0.20 | EER=0.3521 r1=0.034 (1s)
415.3s 340 [h40/ratesonly e34] loss=0.036 m=0.20 | EER=0.3550 r1=0.030 (1s)
416.2s 341 [h40/ratesonly e35] loss=0.035 m=0.20 | EER=0.3543 r1=0.032 (1s)
417.2s 342 [h40/ratesonly e36] loss=0.035 m=0.20 | EER=0.3540 r1=0.032 (1s)
418.1s 343 [h40/ratesonly e37] loss=0.034 m=0.20 | EER=0.3552 r1=0.031 (1s)
419.0s 344 [h40/ratesonly e38] loss=0.035 m=0.20 | EER=0.3532 r1=0.032 (1s)
420.0s 345 [h40/ratesonly e39] loss=0.033 m=0.20 | EER=0.3535 r1=0.032 (1s)
421.1s 346 [h40/wshuf e00] loss=8.102 m=0.00 | EER=0.3592 r1=0.038 (1s)
422.0s 347 [h40/wshuf e01] loss=7.422 m=0.01 | EER=0.3308 r1=0.042 (1s)
423.0s 348 [h40/wshuf e02] loss=7.219 m=0.03 | EER=0.3405 r1=0.058 (1s)
424.0s 349 [h40/wshuf e03] loss=6.964 m=0.04 | EER=0.3287 r1=0.067 (1s)
425.0s 350 [h40/wshuf e04] loss=6.332 m=0.05 | EER=0.3378 r1=0.072 (1s)
425.9s 351 [h40/wshuf e05] loss=5.760 m=0.07 | EER=0.3298 r1=0.068 (1s)
426.9s 352 [h40/wshuf e06] loss=5.262 m=0.08 | EER=0.3261 r1=0.066 (1s)
427.8s 353 [h40/wshuf e07] loss=4.940 m=0.09 | EER=0.3265 r1=0.072 (1s)
428.7s 354 [h40/wshuf e08] loss=4.748 m=0.11 | EER=0.3234 r1=0.076 (1s)
429.7s 355 [h40/wshuf e09] loss=4.506 m=0.12 | EER=0.3245 r1=0.069 (1s)
430.7s 356 [h40/wshuf e10] loss=4.266 m=0.13 | EER=0.3313 r1=0.071 (1s)
431.7s 357 [h40/wshuf e11] loss=4.115 m=0.15 | EER=0.3413 r1=0.060 (1s)
432.6s 358 [h40/wshuf e12] loss=3.813 m=0.16 | EER=0.3379 r1=0.053 (1s)
433.5s 359 [h40/wshuf e13] loss=3.559 m=0.17 | EER=0.3338 r1=0.064 (1s)
434.5s 360 [h40/wshuf e14] loss=3.237 m=0.19 | EER=0.3338 r1=0.053 (1s)
435.5s 361 [h40/wshuf e15] loss=2.920 m=0.20 | EER=0.3472 r1=0.059 (1s)
436.4s 362 [h40/wshuf e16] loss=2.450 m=0.20 | EER=0.3471 r1=0.058 (1s)
437.4s 363 [h40/wshuf e17] loss=1.977 m=0.20 | EER=0.3559 r1=0.050 (1s)
438.3s 364 [h40/wshuf e18] loss=1.473 m=0.20 | EER=0.3525 r1=0.057 (1s)
439.3s 365 [h40/wshuf e19] loss=1.076 m=0.20 | EER=0.3473 r1=0.044 (1s)
440.2s 366 [h40/wshuf e20] loss=0.774 m=0.20 | EER=0.3606 r1=0.046 (1s)
441.2s 367 [h40/wshuf e21] loss=0.522 m=0.20 | EER=0.3599 r1=0.038 (1s)
442.2s 368 [h40/wshuf e22] loss=0.359 m=0.20 | EER=0.3592 r1=0.047 (1s)
443.1s 369 [h40/wshuf e23] loss=0.245 m=0.20 | EER=0.3618 r1=0.035 (1s)
444.1s 370 [h40/wshuf e24] loss=0.163 m=0.20 | EER=0.3586 r1=0.040 (1s)
445.1s 371 [h40/wshuf e25] loss=0.116 m=0.20 | EER=0.3588 r1=0.041 (1s)
446.1s 372 [h40/wshuf e26] loss=0.088 m=0.20 | EER=0.3598 r1=0.036 (1s)
447.0s 373 [h40/wshuf e27] loss=0.070 m=0.20 | EER=0.3599 r1=0.039 (1s)
448.0s 374 [h40/wshuf e28] loss=0.061 m=0.20 | EER=0.3613 r1=0.039 (1s)
449.0s 375 [h40/wshuf e29] loss=0.054 m=0.20 | EER=0.3599 r1=0.038 (1s)
449.9s 376 [h40/wshuf e30] loss=0.047 m=0.20 | EER=0.3566 r1=0.042 (1s)
450.9s 377 [h40/wshuf e31] loss=0.042 m=0.20 | EER=0.3638 r1=0.040 (1s)
451.9s 378 [h40/wshuf e32] loss=0.041 m=0.20 | EER=0.3590 r1=0.038 (1s)
452.9s 379 [h40/wshuf e33] loss=0.039 m=0.20 | EER=0.3604 r1=0.040 (1s)
453.9s 380 [h40/wshuf e34] loss=0.037 m=0.20 | EER=0.3612 r1=0.037 (1s)
454.8s 381 [h40/wshuf e35] loss=0.034 m=0.20 | EER=0.3603 r1=0.037 (1s)
455.8s 382 [h40/wshuf e36] loss=0.035 m=0.20 | EER=0.3596 r1=0.039 (1s)
456.7s 383 [h40/wshuf e37] loss=0.035 m=0.20 | EER=0.3615 r1=0.039 (1s)
457.7s 384 [h40/wshuf e38] loss=0.033 m=0.20 | EER=0.3624 r1=0.034 (1s)
458.7s 385 [h40/wshuf e39] loss=0.034 m=0.20 | EER=0.3593 r1=0.039 (1s)
459.1s 386 
459.1s 387 ===== noinh: image (4, 7, 80) | train 8000 / test 1004 | exc_scale 2.397 =====
460.3s 388 [noinh/full e00] loss=8.161 m=0.00 | EER=0.4050 r1=0.021 (1s)
461.4s 389 [noinh/full e01] loss=7.586 m=0.01 | EER=0.3600 r1=0.039 (1s)
462.5s 390 [noinh/full e02] loss=7.410 m=0.03 | EER=0.3448 r1=0.053 (1s)
463.5s 391 [noinh/full e03] loss=7.107 m=0.04 | EER=0.3367 r1=0.058 (1s)
464.6s 392 [noinh/full e04] loss=6.395 m=0.05 | EER=0.3378 r1=0.062 (1s)
465.7s 393 [noinh/full e05] loss=5.811 m=0.07 | EER=0.3267 r1=0.068 (1s)
466.8s 394 [noinh/full e06] loss=5.361 m=0.08 | EER=0.3406 r1=0.063 (1s)
467.9s 395 [noinh/full e07] loss=5.053 m=0.09 | EER=0.3301 r1=0.067 (1s)
469.0s 396 [noinh/full e08] loss=4.868 m=0.11 | EER=0.3367 r1=0.067 (1s)
470.1s 397 [noinh/full e09] loss=4.699 m=0.12 | EER=0.3299 r1=0.065 (1s)
471.2s 398 [noinh/full e10] loss=4.536 m=0.13 | EER=0.3307 r1=0.067 (1s)
472.2s 399 [noinh/full e11] loss=4.433 m=0.15 | EER=0.3382 r1=0.063 (1s)
473.3s 400 [noinh/full e12] loss=4.195 m=0.16 | EER=0.3326 r1=0.070 (1s)
474.4s 401 [noinh/full e13] loss=3.928 m=0.17 | EER=0.3391 r1=0.064 (1s)
475.5s 402 [noinh/full e14] loss=3.757 m=0.19 | EER=0.3294 r1=0.057 (1s)
476.5s 403 [noinh/full e15] loss=3.460 m=0.20 | EER=0.3507 r1=0.046 (1s)
477.7s 404 [noinh/full e16] loss=3.010 m=0.20 | EER=0.3586 r1=0.039 (1s)
478.7s 405 [noinh/full e17] loss=2.468 m=0.20 | EER=0.3513 r1=0.037 (1s)
479.8s 406 [noinh/full e18] loss=1.913 m=0.20 | EER=0.3587 r1=0.052 (1s)
480.9s 407 [noinh/full e19] loss=1.537 m=0.20 | EER=0.3571 r1=0.043 (1s)
482.0s 408 [noinh/full e20] loss=1.136 m=0.20 | EER=0.3618 r1=0.047 (1s)
483.1s 409 [noinh/full e21] loss=0.806 m=0.20 | EER=0.3627 r1=0.052 (1s)
484.2s 410 [noinh/full e22] loss=0.587 m=0.20 | EER=0.3579 r1=0.039 (1s)
485.3s 411 [noinh/full e23] loss=0.410 m=0.20 | EER=0.3607 r1=0.035 (1s)
486.4s 412 [noinh/full e24] loss=0.294 m=0.20 | EER=0.3725 r1=0.031 (1s)
487.5s 413 [noinh/full e25] loss=0.208 m=0.20 | EER=0.3587 r1=0.030 (1s)
488.6s 414 [noinh/full e26] loss=0.161 m=0.20 | EER=0.3697 r1=0.033 (1s)
489.6s 415 [noinh/full e27] loss=0.117 m=0.20 | EER=0.3690 r1=0.024 (1s)
490.7s 416 [noinh/full e28] loss=0.096 m=0.20 | EER=0.3649 r1=0.032 (1s)
491.8s 417 [noinh/full e29] loss=0.085 m=0.20 | EER=0.3665 r1=0.035 (1s)
492.9s 418 [noinh/full e30] loss=0.069 m=0.20 | EER=0.3666 r1=0.033 (1s)
494.0s 419 [noinh/full e31] loss=0.064 m=0.20 | EER=0.3672 r1=0.031 (1s)
495.1s 420 [noinh/full e32] loss=0.061 m=0.20 | EER=0.3671 r1=0.028 (1s)
496.2s 421 [noinh/full e33] loss=0.054 m=0.20 | EER=0.3627 r1=0.030 (1s)
497.3s 422 [noinh/full e34] loss=0.052 m=0.20 | EER=0.3665 r1=0.033 (1s)
498.3s 423 [noinh/full e35] loss=0.051 m=0.20 | EER=0.3612 r1=0.035 (1s)
499.5s 424 [noinh/full e36] loss=0.048 m=0.20 | EER=0.3626 r1=0.036 (1s)
500.5s 425 [noinh/full e37] loss=0.050 m=0.20 | EER=0.3639 r1=0.034 (1s)
501.7s 426 [noinh/full e38] loss=0.050 m=0.20 | EER=0.3646 r1=0.038 (1s)
502.8s 427 [noinh/full e39] loss=0.050 m=0.20 | EER=0.3671 r1=0.033 (1s)
503.9s 428 [noinh/ratesonly e00] loss=8.143 m=0.00 | EER=0.4192 r1=0.027 (1s)
505.0s 429 [noinh/ratesonly e01] loss=7.562 m=0.01 | EER=0.3612 r1=0.034 (1s)
506.1s 430 [noinh/ratesonly e02] loss=7.363 m=0.03 | EER=0.3534 r1=0.049 (1s)
507.2s 431 [noinh/ratesonly e03] loss=7.039 m=0.04 | EER=0.3296 r1=0.057 (1s)
508.3s 432 [noinh/ratesonly e04] loss=6.338 m=0.05 | EER=0.3371 r1=0.056 (1s)
509.4s 433 [noinh/ratesonly e05] loss=5.769 m=0.07 | EER=0.3171 r1=0.061 (1s)
510.5s 434 [noinh/ratesonly e06] loss=5.226 m=0.08 | EER=0.3220 r1=0.063 (1s)
511.6s 435 [noinh/ratesonly e07] loss=4.951 m=0.09 | EER=0.3207 r1=0.053 (1s)
512.7s 436 [noinh/ratesonly e08] loss=4.707 m=0.11 | EER=0.3265 r1=0.066 (1s)
513.8s 437 [noinh/ratesonly e09] loss=4.548 m=0.12 | EER=0.3334 r1=0.060 (1s)
514.9s 438 [noinh/ratesonly e10] loss=4.301 m=0.13 | EER=0.3326 r1=0.062 (1s)
516.0s 439 [noinh/ratesonly e11] loss=4.163 m=0.15 | EER=0.3365 r1=0.070 (1s)
517.1s 440 [noinh/ratesonly e12] loss=3.869 m=0.16 | EER=0.3471 r1=0.053 (1s)
518.2s 441 [noinh/ratesonly e13] loss=3.612 m=0.17 | EER=0.3373 r1=0.059 (1s)
519.3s 442 [noinh/ratesonly e14] loss=3.358 m=0.19 | EER=0.3346 r1=0.073 (1s)
520.4s 443 [noinh/ratesonly e15] loss=3.091 m=0.20 | EER=0.3473 r1=0.051 (1s)
521.5s 444 [noinh/ratesonly e16] loss=2.603 m=0.20 | EER=0.3358 r1=0.064 (1s)
522.6s 445 [noinh/ratesonly e17] loss=2.082 m=0.20 | EER=0.3413 r1=0.056 (1s)
523.7s 446 [noinh/ratesonly e18] loss=1.651 m=0.20 | EER=0.3494 r1=0.050 (1s)
524.8s 447 [noinh/ratesonly e19] loss=1.210 m=0.20 | EER=0.3528 r1=0.054 (1s)
525.9s 448 [noinh/ratesonly e20] loss=0.875 m=0.20 | EER=0.3447 r1=0.052 (1s)
526.9s 449 [noinh/ratesonly e21] loss=0.603 m=0.20 | EER=0.3526 r1=0.049 (1s)
528.0s 450 [noinh/ratesonly e22] loss=0.416 m=0.20 | EER=0.3520 r1=0.052 (1s)
529.1s 451 [noinh/ratesonly e23] loss=0.296 m=0.20 | EER=0.3534 r1=0.049 (1s)
530.2s 452 [noinh/ratesonly e24] loss=0.208 m=0.20 | EER=0.3570 r1=0.047 (1s)
531.3s 453 [noinh/ratesonly e25] loss=0.147 m=0.20 | EER=0.3611 r1=0.041 (1s)
532.4s 454 [noinh/ratesonly e26] loss=0.116 m=0.20 | EER=0.3523 r1=0.040 (1s)
533.5s 455 [noinh/ratesonly e27] loss=0.089 m=0.20 | EER=0.3553 r1=0.045 (1s)
534.5s 456 [noinh/ratesonly e28] loss=0.076 m=0.20 | EER=0.3572 r1=0.046 (1s)
535.6s 457 [noinh/ratesonly e29] loss=0.064 m=0.20 | EER=0.3575 r1=0.033 (1s)
536.7s 458 [noinh/ratesonly e30] loss=0.058 m=0.20 | EER=0.3513 r1=0.041 (1s)
537.8s 459 [noinh/ratesonly e31] loss=0.052 m=0.20 | EER=0.3573 r1=0.038 (1s)
538.9s 460 [noinh/ratesonly e32] loss=0.049 m=0.20 | EER=0.3585 r1=0.042 (1s)
540.0s 461 [noinh/ratesonly e33] loss=0.047 m=0.20 | EER=0.3559 r1=0.037 (1s)
541.1s 462 [noinh/ratesonly e34] loss=0.043 m=0.20 | EER=0.3568 r1=0.038 (1s)
542.2s 463 [noinh/ratesonly e35] loss=0.042 m=0.20 | EER=0.3611 r1=0.042 (1s)
543.3s 464 [noinh/ratesonly e36] loss=0.042 m=0.20 | EER=0.3587 r1=0.040 (1s)
544.4s 465 [noinh/ratesonly e37] loss=0.042 m=0.20 | EER=0.3573 r1=0.039 (1s)
545.5s 466 [noinh/ratesonly e38] loss=0.041 m=0.20 | EER=0.3532 r1=0.044 (1s)
546.6s 467 [noinh/ratesonly e39] loss=0.043 m=0.20 | EER=0.3560 r1=0.040 (1s)
547.8s 468 [noinh/wshuf e00] loss=8.169 m=0.00 | EER=0.4170 r1=0.022 (1s)
548.8s 469 [noinh/wshuf e01] loss=7.596 m=0.01 | EER=0.3798 r1=0.044 (1s)
549.9s 470 [noinh/wshuf e02] loss=7.406 m=0.03 | EER=0.3420 r1=0.055 (1s)
550.9s 471 [noinh/wshuf e03] loss=7.037 m=0.04 | EER=0.3407 r1=0.053 (1s)
552.0s 472 [noinh/wshuf e04] loss=6.379 m=0.05 | EER=0.3349 r1=0.054 (1s)
553.1s 473 [noinh/wshuf e05] loss=5.722 m=0.07 | EER=0.3302 r1=0.054 (1s)
554.2s 474 [noinh/wshuf e06] loss=5.248 m=0.08 | EER=0.3227 r1=0.079 (1s)
555.3s 475 [noinh/wshuf e07] loss=4.907 m=0.09 | EER=0.3212 r1=0.062 (1s)
556.3s 476 [noinh/wshuf e08] loss=4.619 m=0.11 | EER=0.3208 r1=0.069 (1s)
557.4s 477 [noinh/wshuf e09] loss=4.426 m=0.12 | EER=0.3327 r1=0.049 (1s)
558.5s 478 [noinh/wshuf e10] loss=4.161 m=0.13 | EER=0.3300 r1=0.061 (1s)
559.6s 479 [noinh/wshuf e11] loss=4.029 m=0.15 | EER=0.3313 r1=0.057 (1s)
560.7s 480 [noinh/wshuf e12] loss=3.745 m=0.16 | EER=0.3387 r1=0.056 (1s)
561.8s 481 [noinh/wshuf e13] loss=3.499 m=0.17 | EER=0.3374 r1=0.053 (1s)
562.9s 482 [noinh/wshuf e14] loss=3.275 m=0.19 | EER=0.3433 r1=0.050 (1s)
564.0s 483 [noinh/wshuf e15] loss=2.923 m=0.20 | EER=0.3360 r1=0.042 (1s)
565.1s 484 [noinh/wshuf e16] loss=2.451 m=0.20 | EER=0.3519 r1=0.054 (1s)
566.2s 485 [noinh/wshuf e17] loss=2.028 m=0.20 | EER=0.3546 r1=0.038 (1s)
567.2s 486 [noinh/wshuf e18] loss=1.547 m=0.20 | EER=0.3533 r1=0.043 (1s)
568.3s 487 [noinh/wshuf e19] loss=1.122 m=0.20 | EER=0.3593 r1=0.026 (1s)
569.4s 488 [noinh/wshuf e20] loss=0.816 m=0.20 | EER=0.3586 r1=0.026 (1s)
570.5s 489 [noinh/wshuf e21] loss=0.553 m=0.20 | EER=0.3614 r1=0.027 (1s)
571.7s 490 [noinh/wshuf e22] loss=0.396 m=0.20 | EER=0.3579 r1=0.032 (1s)
572.8s 491 [noinh/wshuf e23] loss=0.268 m=0.20 | EER=0.3605 r1=0.025 (1s)
573.8s 492 [noinh/wshuf e24] loss=0.194 m=0.20 | EER=0.3547 r1=0.020 (1s)
574.9s 493 [noinh/wshuf e25] loss=0.138 m=0.20 | EER=0.3600 r1=0.026 (1s)
575.9s 494 [noinh/wshuf e26] loss=0.104 m=0.20 | EER=0.3618 r1=0.024 (1s)
577.0s 495 [noinh/wshuf e27] loss=0.082 m=0.20 | EER=0.3685 r1=0.027 (1s)
578.1s 496 [noinh/wshuf e28] loss=0.071 m=0.20 | EER=0.3612 r1=0.026 (1s)
579.1s 497 [noinh/wshuf e29] loss=0.062 m=0.20 | EER=0.3630 r1=0.024 (1s)
580.2s 498 [noinh/wshuf e30] loss=0.053 m=0.20 | EER=0.3651 r1=0.028 (1s)
581.3s 499 [noinh/wshuf e31] loss=0.050 m=0.20 | EER=0.3598 r1=0.029 (1s)
582.4s 500 [noinh/wshuf e32] loss=0.047 m=0.20 | EER=0.3610 r1=0.022 (1s)
583.4s 501 [noinh/wshuf e33] loss=0.043 m=0.20 | EER=0.3589 r1=0.028 (1s)
584.6s 502 [noinh/wshuf e34] loss=0.042 m=0.20 | EER=0.3592 r1=0.024 (1s)
585.7s 503 [noinh/wshuf e35] loss=0.040 m=0.20 | EER=0.3619 r1=0.023 (1s)
586.7s 504 [noinh/wshuf e36] loss=0.042 m=0.20 | EER=0.3611 r1=0.021 (1s)
587.8s 505 [noinh/wshuf e37] loss=0.040 m=0.20 | EER=0.3630 r1=0.022 (1s)
588.9s 506 [noinh/wshuf e38] loss=0.040 m=0.20 | EER=0.3653 r1=0.026 (1s)
590.0s 507 [noinh/wshuf e39] loss=0.038 m=0.20 | EER=0.3672 r1=0.022 (1s)
590.6s 508 
590.6s 509 ===== pair: image (4, 7, 80) | train 8000 / test 1004 | exc_scale 2.644 =====
591.8s 510 [pair/full e00] loss=8.158 m=0.00 | EER=0.4023 r1=0.027 (1s)
592.9s 511 [pair/full e01] loss=7.602 m=0.01 | EER=0.3499 r1=0.048 (1s)
593.9s 512 [pair/full e02] loss=7.412 m=0.03 | EER=0.3373 r1=0.065 (1s)
595.0s 513 [pair/full e03] loss=7.096 m=0.04 | EER=0.3292 r1=0.069 (1s)
596.0s 514 [pair/full e04] loss=6.382 m=0.05 | EER=0.3307 r1=0.074 (1s)
597.1s 515 [pair/full e05] loss=5.784 m=0.07 | EER=0.3220 r1=0.077 (1s)
598.2s 516 [pair/full e06] loss=5.277 m=0.08 | EER=0.3207 r1=0.065 (1s)
599.3s 517 [pair/full e07] loss=5.042 m=0.09 | EER=0.3167 r1=0.069 (1s)
600.4s 518 [pair/full e08] loss=4.846 m=0.11 | EER=0.3208 r1=0.080 (1s)
601.5s 519 [pair/full e09] loss=4.680 m=0.12 | EER=0.3253 r1=0.070 (1s)
602.6s 520 [pair/full e10] loss=4.474 m=0.13 | EER=0.3333 r1=0.073 (1s)
603.7s 521 [pair/full e11] loss=4.411 m=0.15 | EER=0.3300 r1=0.078 (1s)
604.8s 522 [pair/full e12] loss=4.139 m=0.16 | EER=0.3395 r1=0.069 (1s)
606.0s 523 [pair/full e13] loss=3.959 m=0.17 | EER=0.3292 r1=0.065 (1s)
607.0s 524 [pair/full e14] loss=3.737 m=0.19 | EER=0.3345 r1=0.073 (1s)
608.1s 525 [pair/full e15] loss=3.472 m=0.20 | EER=0.3371 r1=0.066 (1s)
609.2s 526 [pair/full e16] loss=2.979 m=0.20 | EER=0.3400 r1=0.057 (1s)
610.3s 527 [pair/full e17] loss=2.479 m=0.20 | EER=0.3459 r1=0.058 (1s)
611.4s 528 [pair/full e18] loss=1.991 m=0.20 | EER=0.3479 r1=0.060 (1s)
612.5s 529 [pair/full e19] loss=1.542 m=0.20 | EER=0.3585 r1=0.050 (1s)
613.6s 530 [pair/full e20] loss=1.112 m=0.20 | EER=0.3589 r1=0.065 (1s)
614.7s 531 [pair/full e21] loss=0.796 m=0.20 | EER=0.3605 r1=0.059 (1s)
615.8s 532 [pair/full e22] loss=0.577 m=0.20 | EER=0.3606 r1=0.050 (1s)
616.9s 533 [pair/full e23] loss=0.402 m=0.20 | EER=0.3570 r1=0.047 (1s)
618.0s 534 [pair/full e24] loss=0.291 m=0.20 | EER=0.3625 r1=0.050 (1s)
619.1s 535 [pair/full e25] loss=0.199 m=0.20 | EER=0.3645 r1=0.045 (1s)
620.2s 536 [pair/full e26] loss=0.161 m=0.20 | EER=0.3652 r1=0.050 (1s)
621.3s 537 [pair/full e27] loss=0.113 m=0.20 | EER=0.3687 r1=0.038 (1s)
622.4s 538 [pair/full e28] loss=0.096 m=0.20 | EER=0.3665 r1=0.036 (1s)
623.5s 539 [pair/full e29] loss=0.082 m=0.20 | EER=0.3679 r1=0.037 (1s)
624.5s 540 [pair/full e30] loss=0.071 m=0.20 | EER=0.3632 r1=0.039 (1s)
625.6s 541 [pair/full e31] loss=0.067 m=0.20 | EER=0.3612 r1=0.035 (1s)
626.7s 542 [pair/full e32] loss=0.061 m=0.20 | EER=0.3626 r1=0.036 (1s)
627.7s 543 [pair/full e33] loss=0.055 m=0.20 | EER=0.3659 r1=0.036 (1s)
628.9s 544 [pair/full e34] loss=0.053 m=0.20 | EER=0.3637 r1=0.037 (1s)
630.0s 545 [pair/full e35] loss=0.051 m=0.20 | EER=0.3633 r1=0.038 (1s)
631.1s 546 [pair/full e36] loss=0.051 m=0.20 | EER=0.3630 r1=0.038 (1s)
632.2s 547 [pair/full e37] loss=0.050 m=0.20 | EER=0.3677 r1=0.040 (1s)
633.2s 548 [pair/full e38] loss=0.048 m=0.20 | EER=0.3625 r1=0.034 (1s)
634.4s 549 [pair/full e39] loss=0.052 m=0.20 | EER=0.3646 r1=0.035 (1s)
635.5s 550 [pair/ratesonly e00] loss=8.151 m=0.00 | EER=0.4084 r1=0.021 (1s)
636.7s 551 [pair/ratesonly e01] loss=7.571 m=0.01 | EER=0.3573 r1=0.042 (1s)
637.7s 552 [pair/ratesonly e02] loss=7.383 m=0.03 | EER=0.3480 r1=0.057 (1s)
638.8s 553 [pair/ratesonly e03] loss=7.051 m=0.04 | EER=0.3367 r1=0.059 (1s)
639.9s 554 [pair/ratesonly e04] loss=6.405 m=0.05 | EER=0.3307 r1=0.047 (1s)
641.0s 555 [pair/ratesonly e05] loss=5.784 m=0.07 | EER=0.3207 r1=0.066 (1s)
642.1s 556 [pair/ratesonly e06] loss=5.276 m=0.08 | EER=0.3280 r1=0.066 (1s)
643.2s 557 [pair/ratesonly e07] loss=4.934 m=0.09 | EER=0.3221 r1=0.064 (1s)
644.2s 558 [pair/ratesonly e08] loss=4.739 m=0.11 | EER=0.3287 r1=0.071 (1s)
645.3s 559 [pair/ratesonly e09] loss=4.534 m=0.12 | EER=0.3320 r1=0.054 (1s)
646.4s 560 [pair/ratesonly e10] loss=4.289 m=0.13 | EER=0.3227 r1=0.060 (1s)
647.5s 561 [pair/ratesonly e11] loss=4.116 m=0.15 | EER=0.3387 r1=0.049 (1s)
648.5s 562 [pair/ratesonly e12] loss=3.848 m=0.16 | EER=0.3426 r1=0.040 (1s)
649.6s 563 [pair/ratesonly e13] loss=3.622 m=0.17 | EER=0.3433 r1=0.057 (1s)
650.7s 564 [pair/ratesonly e14] loss=3.360 m=0.19 | EER=0.3446 r1=0.038 (1s)
651.8s 565 [pair/ratesonly e15] loss=3.037 m=0.20 | EER=0.3506 r1=0.044 (1s)
652.9s 566 [pair/ratesonly e16] loss=2.532 m=0.20 | EER=0.3366 r1=0.044 (1s)
653.9s 567 [pair/ratesonly e17] loss=2.060 m=0.20 | EER=0.3460 r1=0.030 (1s)
655.0s 568 [pair/ratesonly e18] loss=1.580 m=0.20 | EER=0.3513 r1=0.041 (1s)
656.1s 569 [pair/ratesonly e19] loss=1.190 m=0.20 | EER=0.3524 r1=0.031 (1s)
657.2s 570 [pair/ratesonly e20] loss=0.860 m=0.20 | EER=0.3615 r1=0.047 (1s)
658.3s 571 [pair/ratesonly e21] loss=0.584 m=0.20 | EER=0.3596 r1=0.034 (1s)
659.4s 572 [pair/ratesonly e22] loss=0.422 m=0.20 | EER=0.3571 r1=0.038 (1s)
660.5s 573 [pair/ratesonly e23] loss=0.284 m=0.20 | EER=0.3618 r1=0.029 (1s)
661.6s 574 [pair/ratesonly e24] loss=0.208 m=0.20 | EER=0.3580 r1=0.026 (1s)
662.7s 575 [pair/ratesonly e25] loss=0.146 m=0.20 | EER=0.3635 r1=0.028 (1s)
663.8s 576 [pair/ratesonly e26] loss=0.117 m=0.20 | EER=0.3652 r1=0.023 (1s)
664.9s 577 [pair/ratesonly e27] loss=0.090 m=0.20 | EER=0.3658 r1=0.030 (1s)
666.0s 578 [pair/ratesonly e28] loss=0.075 m=0.20 | EER=0.3632 r1=0.029 (1s)
667.0s 579 [pair/ratesonly e29] loss=0.063 m=0.20 | EER=0.3638 r1=0.033 (1s)
668.1s 580 [pair/ratesonly e30] loss=0.056 m=0.20 | EER=0.3646 r1=0.027 (1s)
669.2s 581 [pair/ratesonly e31] loss=0.054 m=0.20 | EER=0.3639 r1=0.029 (1s)
670.3s 582 [pair/ratesonly e32] loss=0.051 m=0.20 | EER=0.3652 r1=0.031 (1s)
671.4s 583 [pair/ratesonly e33] loss=0.046 m=0.20 | EER=0.3641 r1=0.032 (1s)
672.5s 584 [pair/ratesonly e34] loss=0.044 m=0.20 | EER=0.3654 r1=0.026 (1s)
673.6s 585 [pair/ratesonly e35] loss=0.041 m=0.20 | EER=0.3618 r1=0.029 (1s)
674.7s 586 [pair/ratesonly e36] loss=0.042 m=0.20 | EER=0.3647 r1=0.029 (1s)
675.8s 587 [pair/ratesonly e37] loss=0.043 m=0.20 | EER=0.3657 r1=0.030 (1s)
677.0s 588 [pair/ratesonly e38] loss=0.041 m=0.20 | EER=0.3646 r1=0.031 (1s)
678.1s 589 [pair/ratesonly e39] loss=0.043 m=0.20 | EER=0.3673 r1=0.028 (1s)
679.3s 590 [pair/wshuf e00] loss=8.175 m=0.00 | EER=0.4108 r1=0.020 (1s)
680.3s 591 [pair/wshuf e01] loss=7.640 m=0.01 | EER=0.3572 r1=0.037 (1s)
681.4s 592 [pair/wshuf e02] loss=7.456 m=0.03 | EER=0.3553 r1=0.057 (1s)
682.5s 593 [pair/wshuf e03] loss=7.108 m=0.04 | EER=0.3379 r1=0.070 (1s)
683.6s 594 [pair/wshuf e04] loss=6.394 m=0.05 | EER=0.3293 r1=0.067 (1s)
684.7s 595 [pair/wshuf e05] loss=5.817 m=0.07 | EER=0.3334 r1=0.074 (1s)
685.8s 596 [pair/wshuf e06] loss=5.334 m=0.08 | EER=0.3285 r1=0.062 (1s)
686.9s 597 [pair/wshuf e07] loss=5.000 m=0.09 | EER=0.3260 r1=0.063 (1s)
688.0s 598 [pair/wshuf e08] loss=4.773 m=0.11 | EER=0.3339 r1=0.074 (1s)
689.2s 599 [pair/wshuf e09] loss=4.601 m=0.12 | EER=0.3373 r1=0.056 (1s)
690.3s 600 [pair/wshuf e10] loss=4.422 m=0.13 | EER=0.3353 r1=0.073 (1s)
691.4s 601 [pair/wshuf e11] loss=4.228 m=0.15 | EER=0.3479 r1=0.055 (1s)
692.5s 602 [pair/wshuf e12] loss=3.906 m=0.16 | EER=0.3620 r1=0.048 (1s)
693.6s 603 [pair/wshuf e13] loss=3.725 m=0.17 | EER=0.3554 r1=0.055 (1s)
694.6s 604 [pair/wshuf e14] loss=3.462 m=0.19 | EER=0.3412 r1=0.053 (1s)
695.7s 605 [pair/wshuf e15] loss=3.164 m=0.20 | EER=0.3519 r1=0.063 (1s)
696.7s 606 [pair/wshuf e16] loss=2.685 m=0.20 | EER=0.3446 r1=0.041 (1s)
697.8s 607 [pair/wshuf e17] loss=2.248 m=0.20 | EER=0.3551 r1=0.041 (1s)
698.9s 608 [pair/wshuf e18] loss=1.657 m=0.20 | EER=0.3506 r1=0.050 (1s)
699.9s 609 [pair/wshuf e19] loss=1.275 m=0.20 | EER=0.3599 r1=0.034 (1s)
701.0s 610 [pair/wshuf e20] loss=0.913 m=0.20 | EER=0.3690 r1=0.035 (1s)
702.1s 611 [pair/wshuf e21] loss=0.636 m=0.20 | EER=0.3590 r1=0.035 (1s)
703.2s 612 [pair/wshuf e22] loss=0.456 m=0.20 | EER=0.3579 r1=0.037 (1s)
704.3s 613 [pair/wshuf e23] loss=0.319 m=0.20 | EER=0.3685 r1=0.048 (1s)
705.4s 614 [pair/wshuf e24] loss=0.220 m=0.20 | EER=0.3678 r1=0.039 (1s)
706.5s 615 [pair/wshuf e25] loss=0.164 m=0.20 | EER=0.3610 r1=0.030 (1s)
707.6s 616 [pair/wshuf e26] loss=0.125 m=0.20 | EER=0.3661 r1=0.042 (1s)
708.7s 617 [pair/wshuf e27] loss=0.097 m=0.20 | EER=0.3676 r1=0.038 (1s)
709.8s 618 [pair/wshuf e28] loss=0.080 m=0.20 | EER=0.3646 r1=0.031 (1s)
710.9s 619 [pair/wshuf e29] loss=0.068 m=0.20 | EER=0.3656 r1=0.034 (1s)
712.1s 620 [pair/wshuf e30] loss=0.060 m=0.20 | EER=0.3671 r1=0.034 (1s)
713.1s 621 [pair/wshuf e31] loss=0.055 m=0.20 | EER=0.3671 r1=0.032 (1s)
714.2s 622 [pair/wshuf e32] loss=0.054 m=0.20 | EER=0.3659 r1=0.030 (1s)
715.3s 623 [pair/wshuf e33] loss=0.048 m=0.20 | EER=0.3674 r1=0.030 (1s)
716.4s 624 [pair/wshuf e34] loss=0.046 m=0.20 | EER=0.3659 r1=0.029 (1s)
717.4s 625 [pair/wshuf e35] loss=0.045 m=0.20 | EER=0.3701 r1=0.033 (1s)
718.5s 626 [pair/wshuf e36] loss=0.044 m=0.20 | EER=0.3668 r1=0.029 (1s)
719.6s 627 [pair/wshuf e37] loss=0.045 m=0.20 | EER=0.3679 r1=0.029 (1s)
720.7s 628 [pair/wshuf e38] loss=0.042 m=0.20 | EER=0.3679 r1=0.031 (1s)
722.0s 629 [pair/wshuf e39] loss=0.041 m=0.20 | EER=0.3668 r1=0.032 (1s)
722.1s 630 
722.1s 631 ===== r1: image (4, 3, 80) | train 8000 / test 1004 | exc_scale 2.012 =====
723.2s 632 [r1/full e00] loss=8.172 m=0.00 | EER=0.4469 r1=0.019 (1s)
724.2s 633 [r1/full e01] loss=7.657 m=0.01 | EER=0.3877 r1=0.032 (1s)
725.1s 634 [r1/full e02] loss=7.481 m=0.03 | EER=0.3567 r1=0.054 (1s)
726.0s 635 [r1/full e03] loss=7.071 m=0.04 | EER=0.3428 r1=0.059 (1s)
726.9s 636 [r1/full e04] loss=6.377 m=0.05 | EER=0.3386 r1=0.058 (1s)
727.9s 637 [r1/full e05] loss=5.766 m=0.07 | EER=0.3313 r1=0.064 (1s)
728.8s 638 [r1/full e06] loss=5.297 m=0.08 | EER=0.3367 r1=0.059 (1s)
729.7s 639 [r1/full e07] loss=5.038 m=0.09 | EER=0.3313 r1=0.064 (1s)
730.7s 640 [r1/full e08] loss=4.799 m=0.11 | EER=0.3194 r1=0.058 (1s)
731.6s 641 [r1/full e09] loss=4.662 m=0.12 | EER=0.3293 r1=0.058 (1s)
732.6s 642 [r1/full e10] loss=4.520 m=0.13 | EER=0.3313 r1=0.077 (1s)
733.5s 643 [r1/full e11] loss=4.465 m=0.15 | EER=0.3360 r1=0.049 (1s)
734.5s 644 [r1/full e12] loss=4.297 m=0.16 | EER=0.3388 r1=0.058 (1s)
735.4s 645 [r1/full e13] loss=4.171 m=0.17 | EER=0.3415 r1=0.073 (1s)
736.3s 646 [r1/full e14] loss=4.126 m=0.19 | EER=0.3396 r1=0.067 (1s)
737.2s 647 [r1/full e15] loss=3.875 m=0.20 | EER=0.3419 r1=0.056 (1s)
738.2s 648 [r1/full e16] loss=3.500 m=0.20 | EER=0.3388 r1=0.055 (1s)
739.1s 649 [r1/full e17] loss=3.096 m=0.20 | EER=0.3492 r1=0.053 (1s)
740.1s 650 [r1/full e18] loss=2.528 m=0.20 | EER=0.3460 r1=0.059 (1s)
741.1s 651 [r1/full e19] loss=2.142 m=0.20 | EER=0.3608 r1=0.058 (1s)
742.0s 652 [r1/full e20] loss=1.754 m=0.20 | EER=0.3566 r1=0.056 (1s)
743.0s 653 [r1/full e21] loss=1.388 m=0.20 | EER=0.3549 r1=0.058 (1s)
743.9s 654 [r1/full e22] loss=1.146 m=0.20 | EER=0.3588 r1=0.041 (1s)
744.9s 655 [r1/full e23] loss=0.893 m=0.20 | EER=0.3571 r1=0.046 (1s)
745.8s 656 [r1/full e24] loss=0.707 m=0.20 | EER=0.3546 r1=0.047 (1s)
746.8s 657 [r1/full e25] loss=0.538 m=0.20 | EER=0.3593 r1=0.047 (1s)
747.7s 658 [r1/full e26] loss=0.409 m=0.20 | EER=0.3659 r1=0.044 (1s)
748.6s 659 [r1/full e27] loss=0.310 m=0.20 | EER=0.3652 r1=0.036 (1s)
749.5s 660 [r1/full e28] loss=0.266 m=0.20 | EER=0.3632 r1=0.045 (1s)
750.5s 661 [r1/full e29] loss=0.226 m=0.20 | EER=0.3626 r1=0.044 (1s)
751.5s 662 [r1/full e30] loss=0.193 m=0.20 | EER=0.3673 r1=0.043 (1s)
752.4s 663 [r1/full e31] loss=0.179 m=0.20 | EER=0.3677 r1=0.036 (1s)
753.4s 664 [r1/full e32] loss=0.154 m=0.20 | EER=0.3665 r1=0.039 (1s)
754.3s 665 [r1/full e33] loss=0.138 m=0.20 | EER=0.3673 r1=0.037 (1s)
755.2s 666 [r1/full e34] loss=0.132 m=0.20 | EER=0.3687 r1=0.044 (1s)
756.2s 667 [r1/full e35] loss=0.124 m=0.20 | EER=0.3668 r1=0.040 (1s)
757.1s 668 [r1/full e36] loss=0.120 m=0.20 | EER=0.3679 r1=0.041 (1s)
758.0s 669 [r1/full e37] loss=0.123 m=0.20 | EER=0.3658 r1=0.041 (1s)
759.0s 670 [r1/full e38] loss=0.124 m=0.20 | EER=0.3671 r1=0.040 (1s)
759.9s 671 [r1/full e39] loss=0.117 m=0.20 | EER=0.3639 r1=0.040 (1s)
760.9s 672 [r1/ratesonly e00] loss=8.139 m=0.00 | EER=0.4535 r1=0.031 (1s)
761.9s 673 [r1/ratesonly e01] loss=7.630 m=0.01 | EER=0.3718 r1=0.041 (1s)
762.9s 674 [r1/ratesonly e02] loss=7.428 m=0.03 | EER=0.3572 r1=0.058 (1s)
763.8s 675 [r1/ratesonly e03] loss=7.091 m=0.04 | EER=0.3391 r1=0.053 (1s)
764.8s 676 [r1/ratesonly e04] loss=6.406 m=0.05 | EER=0.3407 r1=0.060 (1s)
765.7s 677 [r1/ratesonly e05] loss=5.791 m=0.07 | EER=0.3327 r1=0.065 (1s)
766.7s 678 [r1/ratesonly e06] loss=5.276 m=0.08 | EER=0.3273 r1=0.063 (1s)
767.6s 679 [r1/ratesonly e07] loss=4.921 m=0.09 | EER=0.3333 r1=0.066 (1s)
768.6s 680 [r1/ratesonly e08] loss=4.753 m=0.11 | EER=0.3292 r1=0.074 (1s)
769.5s 681 [r1/ratesonly e09] loss=4.587 m=0.12 | EER=0.3380 r1=0.061 (1s)
770.4s 682 [r1/ratesonly e10] loss=4.333 m=0.13 | EER=0.3393 r1=0.060 (1s)
771.4s 683 [r1/ratesonly e11] loss=4.293 m=0.15 | EER=0.3391 r1=0.057 (1s)
772.4s 684 [r1/ratesonly e12] loss=4.088 m=0.16 | EER=0.3488 r1=0.052 (1s)
773.4s 685 [r1/ratesonly e13] loss=3.937 m=0.17 | EER=0.3573 r1=0.067 (1s)
774.4s 686 [r1/ratesonly e14] loss=3.765 m=0.19 | EER=0.3465 r1=0.051 (1s)
775.3s 687 [r1/ratesonly e15] loss=3.538 m=0.20 | EER=0.3537 r1=0.049 (1s)
776.2s 688 [r1/ratesonly e16] loss=3.108 m=0.20 | EER=0.3460 r1=0.058 (1s)
777.2s 689 [r1/ratesonly e17] loss=2.694 m=0.20 | EER=0.3520 r1=0.046 (1s)
778.1s 690 [r1/ratesonly e18] loss=2.192 m=0.20 | EER=0.3552 r1=0.035 (1s)
779.0s 691 [r1/ratesonly e19] loss=1.789 m=0.20 | EER=0.3586 r1=0.046 (1s)
779.9s 692 [r1/ratesonly e20] loss=1.421 m=0.20 | EER=0.3638 r1=0.047 (1s)
780.8s 693 [r1/ratesonly e21] loss=1.071 m=0.20 | EER=0.3669 r1=0.039 (1s)
781.8s 694 [r1/ratesonly e22] loss=0.839 m=0.20 | EER=0.3659 r1=0.036 (1s)
782.8s 695 [r1/ratesonly e23] loss=0.620 m=0.20 | EER=0.3659 r1=0.040 (1s)
783.8s 696 [r1/ratesonly e24] loss=0.479 m=0.20 | EER=0.3678 r1=0.042 (1s)
784.8s 697 [r1/ratesonly e25] loss=0.349 m=0.20 | EER=0.3614 r1=0.038 (1s)
785.7s 698 [r1/ratesonly e26] loss=0.276 m=0.20 | EER=0.3607 r1=0.029 (1s)
786.7s 699 [r1/ratesonly e27] loss=0.219 m=0.20 | EER=0.3712 r1=0.029 (1s)
787.7s 700 [r1/ratesonly e28] loss=0.178 m=0.20 | EER=0.3658 r1=0.029 (1s)
788.6s 701 [r1/ratesonly e29] loss=0.145 m=0.20 | EER=0.3683 r1=0.027 (1s)
789.6s 702 [r1/ratesonly e30] loss=0.132 m=0.20 | EER=0.3666 r1=0.029 (1s)
790.5s 703 [r1/ratesonly e31] loss=0.117 m=0.20 | EER=0.3725 r1=0.025 (1s)
791.5s 704 [r1/ratesonly e32] loss=0.103 m=0.20 | EER=0.3698 r1=0.026 (1s)
792.4s 705 [r1/ratesonly e33] loss=0.096 m=0.20 | EER=0.3706 r1=0.023 (1s)
793.5s 706 [r1/ratesonly e34] loss=0.090 m=0.20 | EER=0.3699 r1=0.025 (1s)
794.4s 707 [r1/ratesonly e35] loss=0.084 m=0.20 | EER=0.3699 r1=0.027 (1s)
795.4s 708 [r1/ratesonly e36] loss=0.084 m=0.20 | EER=0.3713 r1=0.025 (1s)
796.3s 709 [r1/ratesonly e37] loss=0.082 m=0.20 | EER=0.3706 r1=0.025 (1s)
797.3s 710 [r1/ratesonly e38] loss=0.084 m=0.20 | EER=0.3730 r1=0.024 (1s)
798.3s 711 [r1/ratesonly e39] loss=0.083 m=0.20 | EER=0.3693 r1=0.026 (1s)
799.3s 712 [r1/wshuf e00] loss=8.185 m=0.00 | EER=0.4409 r1=0.022 (1s)
800.2s 713 [r1/wshuf e01] loss=7.653 m=0.01 | EER=0.3778 r1=0.035 (1s)
801.2s 714 [r1/wshuf e02] loss=7.430 m=0.03 | EER=0.3466 r1=0.063 (1s)
802.1s 715 [r1/wshuf e03] loss=7.081 m=0.04 | EER=0.3400 r1=0.062 (1s)
803.1s 716 [r1/wshuf e04] loss=6.339 m=0.05 | EER=0.3348 r1=0.065 (1s)
804.0s 717 [r1/wshuf e05] loss=5.763 m=0.07 | EER=0.3245 r1=0.068 (1s)
805.0s 718 [r1/wshuf e06] loss=5.303 m=0.08 | EER=0.3241 r1=0.059 (1s)
805.9s 719 [r1/wshuf e07] loss=5.011 m=0.09 | EER=0.3315 r1=0.072 (1s)
806.9s 720 [r1/wshuf e08] loss=4.881 m=0.11 | EER=0.3253 r1=0.074 (1s)
807.8s 721 [r1/wshuf e09] loss=4.760 m=0.12 | EER=0.3291 r1=0.062 (1s)
808.8s 722 [r1/wshuf e10] loss=4.612 m=0.13 | EER=0.3281 r1=0.064 (1s)
809.7s 723 [r1/wshuf e11] loss=4.557 m=0.15 | EER=0.3326 r1=0.070 (1s)
810.7s 724 [r1/wshuf e12] loss=4.374 m=0.16 | EER=0.3392 r1=0.061 (1s)
811.7s 725 [r1/wshuf e13] loss=4.310 m=0.17 | EER=0.3427 r1=0.060 (1s)
812.6s 726 [r1/wshuf e14] loss=4.219 m=0.19 | EER=0.3360 r1=0.058 (1s)
813.6s 727 [r1/wshuf e15] loss=4.036 m=0.20 | EER=0.3514 r1=0.081 (1s)
814.6s 728 [r1/wshuf e16] loss=3.669 m=0.20 | EER=0.3495 r1=0.061 (1s)
815.5s 729 [r1/wshuf e17] loss=3.225 m=0.20 | EER=0.3528 r1=0.052 (1s)
816.5s 730 [r1/wshuf e18] loss=2.670 m=0.20 | EER=0.3508 r1=0.046 (1s)
817.4s 731 [r1/wshuf e19] loss=2.284 m=0.20 | EER=0.3570 r1=0.046 (1s)
818.4s 732 [r1/wshuf e20] loss=1.895 m=0.20 | EER=0.3589 r1=0.041 (1s)
819.4s 733 [r1/wshuf e21] loss=1.525 m=0.20 | EER=0.3637 r1=0.040 (1s)
820.3s 734 [r1/wshuf e22] loss=1.207 m=0.20 | EER=0.3551 r1=0.041 (1s)
821.3s 735 [r1/wshuf e23] loss=0.986 m=0.20 | EER=0.3638 r1=0.038 (1s)
822.3s 736 [r1/wshuf e24] loss=0.809 m=0.20 | EER=0.3647 r1=0.032 (1s)
823.2s 737 [r1/wshuf e25] loss=0.593 m=0.20 | EER=0.3650 r1=0.028 (1s)
824.2s 738 [r1/wshuf e26] loss=0.458 m=0.20 | EER=0.3666 r1=0.031 (1s)
825.2s 739 [r1/wshuf e27] loss=0.366 m=0.20 | EER=0.3685 r1=0.036 (1s)
826.1s 740 [r1/wshuf e28] loss=0.300 m=0.20 | EER=0.3677 r1=0.036 (1s)
827.1s 741 [r1/wshuf e29] loss=0.253 m=0.20 | EER=0.3659 r1=0.037 (1s)
828.1s 742 [r1/wshuf e30] loss=0.215 m=0.20 | EER=0.3712 r1=0.041 (1s)
829.0s 743 [r1/wshuf e31] loss=0.194 m=0.20 | EER=0.3752 r1=0.039 (1s)
830.0s 744 [r1/wshuf e32] loss=0.179 m=0.20 | EER=0.3758 r1=0.038 (1s)
830.9s 745 [r1/wshuf e33] loss=0.156 m=0.20 | EER=0.3798 r1=0.040 (1s)
831.8s 746 [r1/wshuf e34] loss=0.151 m=0.20 | EER=0.3779 r1=0.037 (1s)
832.8s 747 [r1/wshuf e35] loss=0.140 m=0.20 | EER=0.3763 r1=0.039 (1s)
833.7s 748 [r1/wshuf e36] loss=0.132 m=0.20 | EER=0.3744 r1=0.037 (1s)
834.7s 749 [r1/wshuf e37] loss=0.130 m=0.20 | EER=0.3792 r1=0.038 (1s)
835.6s 750 [r1/wshuf e38] loss=0.136 m=0.20 | EER=0.3747 r1=0.039 (1s)
836.5s 751 [r1/wshuf e39] loss=0.127 m=0.20 | EER=0.3772 r1=0.039 (1s)
836.9s 752 
836.9s 753 ===== r2: image (4, 5, 80) | train 8000 / test 1004 | exc_scale 2.445 =====
838.0s 754 [r2/full e00] loss=8.144 m=0.00 | EER=0.4389 r1=0.027 (1s)
839.0s 755 [r2/full e01] loss=7.683 m=0.01 | EER=0.3658 r1=0.035 (1s)
840.0s 756 [r2/full e02] loss=7.488 m=0.03 | EER=0.3420 r1=0.061 (1s)
841.0s 757 [r2/full e03] loss=7.045 m=0.04 | EER=0.3406 r1=0.063 (1s)
842.0s 758 [r2/full e04] loss=6.364 m=0.05 | EER=0.3291 r1=0.064 (1s)
843.0s 759 [r2/full e05] loss=5.769 m=0.07 | EER=0.3240 r1=0.069 (1s)
844.1s 760 [r2/full e06] loss=5.302 m=0.08 | EER=0.3287 r1=0.069 (1s)
845.1s 761 [r2/full e07] loss=4.975 m=0.09 | EER=0.3327 r1=0.073 (1s)
846.1s 762 [r2/full e08] loss=4.819 m=0.11 | EER=0.3298 r1=0.066 (1s)
847.1s 763 [r2/full e09] loss=4.651 m=0.12 | EER=0.3214 r1=0.075 (1s)
848.1s 764 [r2/full e10] loss=4.494 m=0.13 | EER=0.3262 r1=0.078 (1s)
849.1s 765 [r2/full e11] loss=4.404 m=0.15 | EER=0.3339 r1=0.055 (1s)
850.1s 766 [r2/full e12] loss=4.208 m=0.16 | EER=0.3500 r1=0.053 (1s)
851.2s 767 [r2/full e13] loss=3.953 m=0.17 | EER=0.3302 r1=0.058 (1s)
852.2s 768 [r2/full e14] loss=3.802 m=0.19 | EER=0.3373 r1=0.054 (1s)
853.2s 769 [r2/full e15] loss=3.552 m=0.20 | EER=0.3391 r1=0.048 (1s)
854.2s 770 [r2/full e16] loss=3.068 m=0.20 | EER=0.3458 r1=0.049 (1s)
855.2s 771 [r2/full e17] loss=2.615 m=0.20 | EER=0.3460 r1=0.052 (1s)
856.2s 772 [r2/full e18] loss=2.071 m=0.20 | EER=0.3578 r1=0.062 (1s)
857.2s 773 [r2/full e19] loss=1.642 m=0.20 | EER=0.3586 r1=0.051 (1s)
858.2s 774 [r2/full e20] loss=1.256 m=0.20 | EER=0.3599 r1=0.041 (1s)
859.3s 775 [r2/full e21] loss=0.899 m=0.20 | EER=0.3599 r1=0.035 (1s)
860.3s 776 [r2/full e22] loss=0.660 m=0.20 | EER=0.3625 r1=0.046 (1s)
861.3s 777 [r2/full e23] loss=0.496 m=0.20 | EER=0.3605 r1=0.045 (1s)
862.4s 778 [r2/full e24] loss=0.367 m=0.20 | EER=0.3612 r1=0.039 (1s)
863.4s 779 [r2/full e25] loss=0.253 m=0.20 | EER=0.3668 r1=0.050 (1s)
864.4s 780 [r2/full e26] loss=0.187 m=0.20 | EER=0.3659 r1=0.044 (1s)
865.4s 781 [r2/full e27] loss=0.141 m=0.20 | EER=0.3678 r1=0.041 (1s)
866.4s 782 [r2/full e28] loss=0.113 m=0.20 | EER=0.3693 r1=0.045 (1s)
867.4s 783 [r2/full e29] loss=0.095 m=0.20 | EER=0.3664 r1=0.041 (1s)
868.4s 784 [r2/full e30] loss=0.081 m=0.20 | EER=0.3700 r1=0.039 (1s)
869.4s 785 [r2/full e31] loss=0.075 m=0.20 | EER=0.3708 r1=0.045 (1s)
870.4s 786 [r2/full e32] loss=0.068 m=0.20 | EER=0.3665 r1=0.040 (1s)
871.5s 787 [r2/full e33] loss=0.060 m=0.20 | EER=0.3698 r1=0.044 (1s)
872.5s 788 [r2/full e34] loss=0.060 m=0.20 | EER=0.3690 r1=0.044 (1s)
873.5s 789 [r2/full e35] loss=0.058 m=0.20 | EER=0.3678 r1=0.043 (1s)
874.5s 790 [r2/full e36] loss=0.055 m=0.20 | EER=0.3711 r1=0.042 (1s)
875.4s 791 [r2/full e37] loss=0.057 m=0.20 | EER=0.3690 r1=0.038 (1s)
876.4s 792 [r2/full e38] loss=0.056 m=0.20 | EER=0.3693 r1=0.038 (1s)
877.4s 793 [r2/full e39] loss=0.055 m=0.20 | EER=0.3684 r1=0.045 (1s)
878.4s 794 [r2/ratesonly e00] loss=8.115 m=0.00 | EER=0.4316 r1=0.019 (1s)
879.4s 795 [r2/ratesonly e01] loss=7.564 m=0.01 | EER=0.3486 r1=0.045 (1s)
880.4s 796 [r2/ratesonly e02] loss=7.334 m=0.03 | EER=0.3488 r1=0.047 (1s)
881.4s 797 [r2/ratesonly e03] loss=7.009 m=0.04 | EER=0.3367 r1=0.054 (1s)
882.4s 798 [r2/ratesonly e04] loss=6.310 m=0.05 | EER=0.3274 r1=0.058 (1s)
883.5s 799 [r2/ratesonly e05] loss=5.705 m=0.07 | EER=0.3332 r1=0.060 (1s)
884.5s 800 [r2/ratesonly e06] loss=5.201 m=0.08 | EER=0.3314 r1=0.059 (1s)
885.5s 801 [r2/ratesonly e07] loss=4.881 m=0.09 | EER=0.3222 r1=0.060 (1s)
886.5s 802 [r2/ratesonly e08] loss=4.747 m=0.11 | EER=0.3312 r1=0.060 (1s)
887.5s 803 [r2/ratesonly e09] loss=4.526 m=0.12 | EER=0.3293 r1=0.054 (1s)
888.5s 804 [r2/ratesonly e10] loss=4.274 m=0.13 | EER=0.3320 r1=0.065 (1s)
889.5s 805 [r2/ratesonly e11] loss=4.179 m=0.15 | EER=0.3446 r1=0.062 (1s)
890.5s 806 [r2/ratesonly e12] loss=3.898 m=0.16 | EER=0.3492 r1=0.068 (1s)
891.5s 807 [r2/ratesonly e13] loss=3.660 m=0.17 | EER=0.3433 r1=0.059 (1s)
892.4s 808 [r2/ratesonly e14] loss=3.458 m=0.19 | EER=0.3514 r1=0.062 (1s)
893.4s 809 [r2/ratesonly e15] loss=3.197 m=0.20 | EER=0.3500 r1=0.052 (1s)
894.4s 810 [r2/ratesonly e16] loss=2.752 m=0.20 | EER=0.3481 r1=0.053 (1s)
895.4s 811 [r2/ratesonly e17] loss=2.273 m=0.20 | EER=0.3506 r1=0.045 (1s)
896.4s 812 [r2/ratesonly e18] loss=1.750 m=0.20 | EER=0.3645 r1=0.034 (1s)
897.3s 813 [r2/ratesonly e19] loss=1.354 m=0.20 | EER=0.3540 r1=0.044 (1s)
898.3s 814 [r2/ratesonly e20] loss=1.002 m=0.20 | EER=0.3602 r1=0.039 (1s)
899.4s 815 [r2/ratesonly e21] loss=0.728 m=0.20 | EER=0.3570 r1=0.046 (1s)
900.4s 816 [r2/ratesonly e22] loss=0.519 m=0.20 | EER=0.3602 r1=0.038 (1s)
901.4s 817 [r2/ratesonly e23] loss=0.364 m=0.20 | EER=0.3587 r1=0.043 (1s)
902.4s 818 [r2/ratesonly e24] loss=0.260 m=0.20 | EER=0.3600 r1=0.045 (1s)
903.4s 819 [r2/ratesonly e25] loss=0.179 m=0.20 | EER=0.3650 r1=0.036 (1s)
904.4s 820 [r2/ratesonly e26] loss=0.139 m=0.20 | EER=0.3586 r1=0.041 (1s)
905.5s 821 [r2/ratesonly e27] loss=0.099 m=0.20 | EER=0.3632 r1=0.034 (1s)
906.5s 822 [r2/ratesonly e28] loss=0.084 m=0.20 | EER=0.3691 r1=0.039 (1s)
907.4s 823 [r2/ratesonly e29] loss=0.073 m=0.20 | EER=0.3703 r1=0.038 (1s)
908.5s 824 [r2/ratesonly e30] loss=0.063 m=0.20 | EER=0.3705 r1=0.040 (1s)
909.4s 825 [r2/ratesonly e31] loss=0.063 m=0.20 | EER=0.3665 r1=0.038 (1s)
910.4s 826 [r2/ratesonly e32] loss=0.054 m=0.20 | EER=0.3678 r1=0.035 (1s)
911.5s 827 [r2/ratesonly e33] loss=0.050 m=0.20 | EER=0.3621 r1=0.036 (1s)
912.5s 828 [r2/ratesonly e34] loss=0.051 m=0.20 | EER=0.3661 r1=0.037 (1s)
913.5s 829 [r2/ratesonly e35] loss=0.047 m=0.20 | EER=0.3685 r1=0.036 (1s)
914.5s 830 [r2/ratesonly e36] loss=0.045 m=0.20 | EER=0.3690 r1=0.037 (1s)
915.5s 831 [r2/ratesonly e37] loss=0.048 m=0.20 | EER=0.3684 r1=0.039 (1s)
916.6s 832 [r2/ratesonly e38] loss=0.045 m=0.20 | EER=0.3699 r1=0.035 (1s)
917.5s 833 [r2/ratesonly e39] loss=0.044 m=0.20 | EER=0.3685 r1=0.032 (1s)
918.6s 834 [r2/wshuf e00] loss=8.170 m=0.00 | EER=0.4475 r1=0.028 (1s)
919.6s 835 [r2/wshuf e01] loss=7.673 m=0.01 | EER=0.3813 r1=0.033 (1s)
920.6s 836 [r2/wshuf e02] loss=7.467 m=0.03 | EER=0.3434 r1=0.047 (1s)
921.7s 837 [r2/wshuf e03] loss=7.053 m=0.04 | EER=0.3368 r1=0.071 (1s)
922.7s 838 [r2/wshuf e04] loss=6.419 m=0.05 | EER=0.3314 r1=0.065 (1s)
923.7s 839 [r2/wshuf e05] loss=5.815 m=0.07 | EER=0.3302 r1=0.069 (1s)
924.7s 840 [r2/wshuf e06] loss=5.357 m=0.08 | EER=0.3293 r1=0.071 (1s)
925.7s 841 [r2/wshuf e07] loss=5.002 m=0.09 | EER=0.3275 r1=0.063 (1s)
926.7s 842 [r2/wshuf e08] loss=4.829 m=0.11 | EER=0.3272 r1=0.058 (1s)
927.7s 843 [r2/wshuf e09] loss=4.709 m=0.12 | EER=0.3259 r1=0.067 (1s)
928.6s 844 [r2/wshuf e10] loss=4.455 m=0.13 | EER=0.3307 r1=0.060 (1s)
929.7s 845 [r2/wshuf e11] loss=4.380 m=0.15 | EER=0.3386 r1=0.052 (1s)
930.7s 846 [r2/wshuf e12] loss=4.118 m=0.16 | EER=0.3459 r1=0.057 (1s)
931.7s 847 [r2/wshuf e13] loss=3.917 m=0.17 | EER=0.3446 r1=0.068 (1s)
932.7s 848 [r2/wshuf e14] loss=3.691 m=0.19 | EER=0.3481 r1=0.043 (1s)
933.7s 849 [r2/wshuf e15] loss=3.434 m=0.20 | EER=0.3500 r1=0.049 (1s)
934.7s 850 [r2/wshuf e16] loss=2.958 m=0.20 | EER=0.3485 r1=0.048 (1s)
935.8s 851 [r2/wshuf e17] loss=2.472 m=0.20 | EER=0.3538 r1=0.046 (1s)
936.7s 852 [r2/wshuf e18] loss=1.921 m=0.20 | EER=0.3555 r1=0.042 (1s)
937.7s 853 [r2/wshuf e19] loss=1.541 m=0.20 | EER=0.3505 r1=0.040 (1s)
938.7s 854 [r2/wshuf e20] loss=1.144 m=0.20 | EER=0.3567 r1=0.033 (1s)
939.7s 855 [r2/wshuf e21] loss=0.839 m=0.20 | EER=0.3666 r1=0.035 (1s)
940.7s 856 [r2/wshuf e22] loss=0.595 m=0.20 | EER=0.3586 r1=0.043 (1s)
941.8s 857 [r2/wshuf e23] loss=0.425 m=0.20 | EER=0.3631 r1=0.029 (1s)
942.7s 858 [r2/wshuf e24] loss=0.310 m=0.20 | EER=0.3586 r1=0.038 (1s)
943.7s 859 [r2/wshuf e25] loss=0.219 m=0.20 | EER=0.3686 r1=0.040 (1s)
944.7s 860 [r2/wshuf e26] loss=0.163 m=0.20 | EER=0.3620 r1=0.044 (1s)
945.7s 861 [r2/wshuf e27] loss=0.119 m=0.20 | EER=0.3615 r1=0.040 (1s)
946.7s 862 [r2/wshuf e28] loss=0.100 m=0.20 | EER=0.3632 r1=0.033 (1s)
947.7s 863 [r2/wshuf e29] loss=0.088 m=0.20 | EER=0.3647 r1=0.038 (1s)
948.7s 864 [r2/wshuf e30] loss=0.075 m=0.20 | EER=0.3625 r1=0.038 (1s)
949.7s 865 [r2/wshuf e31] loss=0.069 m=0.20 | EER=0.3625 r1=0.044 (1s)
950.7s 866 [r2/wshuf e32] loss=0.063 m=0.20 | EER=0.3659 r1=0.036 (1s)
951.7s 867 [r2/wshuf e33] loss=0.060 m=0.20 | EER=0.3676 r1=0.035 (1s)
952.7s 868 [r2/wshuf e34] loss=0.054 m=0.20 | EER=0.3652 r1=0.042 (1s)
953.8s 869 [r2/wshuf e35] loss=0.050 m=0.20 | EER=0.3652 r1=0.038 (1s)
954.8s 870 [r2/wshuf e36] loss=0.051 m=0.20 | EER=0.3671 r1=0.040 (1s)
955.8s 871 [r2/wshuf e37] loss=0.051 m=0.20 | EER=0.3668 r1=0.041 (1s)
956.8s 872 [r2/wshuf e38] loss=0.052 m=0.20 | EER=0.3633 r1=0.036 (1s)
957.8s 873 [r2/wshuf e39] loss=0.051 m=0.20 | EER=0.3677 r1=0.043 (1s)
958.5s 874 
958.5s 875 ===== r5: image (4, 11, 80) | train 8000 / test 1004 | exc_scale 2.738 =====
960.0s 876 [r5/full e00] loss=8.247 m=0.00 | EER=0.4249 r1=0.030 (1s)
961.4s 877 [r5/full e01] loss=7.673 m=0.01 | EER=0.3500 r1=0.035 (1s)
962.7s 878 [r5/full e02] loss=7.506 m=0.03 | EER=0.3455 r1=0.056 (1s)
964.0s 879 [r5/full e03] loss=7.299 m=0.04 | EER=0.3347 r1=0.060 (1s)
965.3s 880 [r5/full e04] loss=6.719 m=0.05 | EER=0.3240 r1=0.065 (1s)
966.7s 881 [r5/full e05] loss=6.136 m=0.07 | EER=0.3199 r1=0.058 (1s)
968.0s 882 [r5/full e06] loss=5.687 m=0.08 | EER=0.3301 r1=0.057 (1s)
969.3s 883 [r5/full e07] loss=5.342 m=0.09 | EER=0.3225 r1=0.056 (1s)
970.6s 884 [r5/full e08] loss=5.090 m=0.11 | EER=0.3197 r1=0.064 (1s)
971.9s 885 [r5/full e09] loss=4.870 m=0.12 | EER=0.3263 r1=0.066 (1s)
973.3s 886 [r5/full e10] loss=4.565 m=0.13 | EER=0.3201 r1=0.059 (1s)
974.6s 887 [r5/full e11] loss=4.387 m=0.15 | EER=0.3325 r1=0.057 (1s)
975.9s 888 [r5/full e12] loss=4.057 m=0.16 | EER=0.3227 r1=0.052 (1s)
977.2s 889 [r5/full e13] loss=3.671 m=0.17 | EER=0.3426 r1=0.065 (1s)
978.5s 890 [r5/full e14] loss=3.401 m=0.19 | EER=0.3374 r1=0.060 (1s)
979.8s 891 [r5/full e15] loss=3.074 m=0.20 | EER=0.3446 r1=0.059 (1s)
981.1s 892 [r5/full e16] loss=2.512 m=0.20 | EER=0.3466 r1=0.054 (1s)
982.5s 893 [r5/full e17] loss=2.024 m=0.20 | EER=0.3481 r1=0.049 (1s)
983.8s 894 [r5/full e18] loss=1.505 m=0.20 | EER=0.3579 r1=0.052 (1s)
985.1s 895 [r5/full e19] loss=1.081 m=0.20 | EER=0.3552 r1=0.046 (1s)
986.4s 896 [r5/full e20] loss=0.775 m=0.20 | EER=0.3513 r1=0.047 (1s)
987.8s 897 [r5/full e21] loss=0.517 m=0.20 | EER=0.3579 r1=0.049 (1s)
989.1s 898 [r5/full e22] loss=0.362 m=0.20 | EER=0.3605 r1=0.051 (1s)
990.5s 899 [r5/full e23] loss=0.238 m=0.20 | EER=0.3605 r1=0.052 (1s)
991.8s 900 [r5/full e24] loss=0.174 m=0.20 | EER=0.3632 r1=0.052 (1s)
993.1s 901 [r5/full e25] loss=0.123 m=0.20 | EER=0.3639 r1=0.047 (1s)
994.4s 902 [r5/full e26] loss=0.097 m=0.20 | EER=0.3637 r1=0.048 (1s)
995.7s 903 [r5/full e27] loss=0.074 m=0.20 | EER=0.3692 r1=0.051 (1s)
997.1s 904 [r5/full e28] loss=0.062 m=0.20 | EER=0.3653 r1=0.051 (1s)
998.4s 905 [r5/full e29] loss=0.051 m=0.20 | EER=0.3619 r1=0.047 (1s)
999.8s 906 [r5/full e30] loss=0.049 m=0.20 | EER=0.3620 r1=0.057 (1s)
1001.1s 907 [r5/full e31] loss=0.042 m=0.20 | EER=0.3633 r1=0.055 (1s)
1002.4s 908 [r5/full e32] loss=0.041 m=0.20 | EER=0.3611 r1=0.053 (1s)
1003.7s 909 [r5/full e33] loss=0.038 m=0.20 | EER=0.3614 r1=0.050 (1s)
1005.0s 910 [r5/full e34] loss=0.036 m=0.20 | EER=0.3617 r1=0.050 (1s)
1006.3s 911 [r5/full e35] loss=0.035 m=0.20 | EER=0.3625 r1=0.054 (1s)
1007.6s 912 [r5/full e36] loss=0.035 m=0.20 | EER=0.3645 r1=0.052 (1s)
1008.9s 913 [r5/full e37] loss=0.037 m=0.20 | EER=0.3638 r1=0.053 (1s)
1010.2s 914 [r5/full e38] loss=0.034 m=0.20 | EER=0.3613 r1=0.052 (1s)
1011.6s 915 [r5/full e39] loss=0.035 m=0.20 | EER=0.3633 r1=0.051 (1s)
1012.9s 916 [r5/ratesonly e00] loss=8.223 m=0.00 | EER=0.4348 r1=0.022 (1s)
1014.3s 917 [r5/ratesonly e01] loss=7.665 m=0.01 | EER=0.3559 r1=0.039 (1s)
1015.6s 918 [r5/ratesonly e02] loss=7.503 m=0.03 | EER=0.3506 r1=0.056 (1s)
1016.9s 919 [r5/ratesonly e03] loss=7.251 m=0.04 | EER=0.3353 r1=0.061 (1s)
1018.2s 920 [r5/ratesonly e04] loss=6.655 m=0.05 | EER=0.3265 r1=0.060 (1s)
1019.6s 921 [r5/ratesonly e05] loss=6.100 m=0.07 | EER=0.3161 r1=0.067 (1s)
1020.9s 922 [r5/ratesonly e06] loss=5.581 m=0.08 | EER=0.3183 r1=0.060 (1s)
1022.3s 923 [r5/ratesonly e07] loss=5.249 m=0.09 | EER=0.3247 r1=0.058 (1s)
1023.6s 924 [r5/ratesonly e08] loss=5.007 m=0.11 | EER=0.3292 r1=0.069 (1s)
1024.9s 925 [r5/ratesonly e09] loss=4.791 m=0.12 | EER=0.3334 r1=0.060 (1s)
1026.2s 926 [r5/ratesonly e10] loss=4.444 m=0.13 | EER=0.3239 r1=0.062 (1s)
1027.6s 927 [r5/ratesonly e11] loss=4.245 m=0.15 | EER=0.3320 r1=0.061 (1s)
1028.8s 928 [r5/ratesonly e12] loss=3.815 m=0.16 | EER=0.3452 r1=0.061 (1s)
1030.1s 929 [r5/ratesonly e13] loss=3.529 m=0.17 | EER=0.3361 r1=0.069 (1s)
1031.5s 930 [r5/ratesonly e14] loss=3.299 m=0.19 | EER=0.3386 r1=0.054 (1s)
1032.8s 931 [r5/ratesonly e15] loss=2.914 m=0.20 | EER=0.3361 r1=0.053 (1s)
1034.1s 932 [r5/ratesonly e16] loss=2.374 m=0.20 | EER=0.3485 r1=0.044 (1s)
1035.4s 933 [r5/ratesonly e17] loss=1.884 m=0.20 | EER=0.3559 r1=0.047 (1s)
1036.7s 934 [r5/ratesonly e18] loss=1.396 m=0.20 | EER=0.3455 r1=0.049 (1s)
1038.0s 935 [r5/ratesonly e19] loss=1.000 m=0.20 | EER=0.3429 r1=0.043 (1s)
1039.3s 936 [r5/ratesonly e20] loss=0.706 m=0.20 | EER=0.3535 r1=0.049 (1s)
1040.7s 937 [r5/ratesonly e21] loss=0.460 m=0.20 | EER=0.3532 r1=0.045 (1s)
1042.0s 938 [r5/ratesonly e22] loss=0.325 m=0.20 | EER=0.3475 r1=0.036 (1s)
1043.4s 939 [r5/ratesonly e23] loss=0.212 m=0.20 | EER=0.3592 r1=0.037 (1s)
1044.7s 940 [r5/ratesonly e24] loss=0.150 m=0.20 | EER=0.3524 r1=0.043 (1s)
1046.1s 941 [r5/ratesonly e25] loss=0.104 m=0.20 | EER=0.3587 r1=0.039 (1s)
1047.4s 942 [r5/ratesonly e26] loss=0.089 m=0.20 | EER=0.3579 r1=0.039 (1s)
1048.8s 943 [r5/ratesonly e27] loss=0.070 m=0.20 | EER=0.3619 r1=0.037 (1s)
1050.1s 944 [r5/ratesonly e28] loss=0.062 m=0.20 | EER=0.3607 r1=0.038 (1s)
1051.5s 945 [r5/ratesonly e29] loss=0.050 m=0.20 | EER=0.3592 r1=0.041 (1s)
1052.8s 946 [r5/ratesonly e30] loss=0.048 m=0.20 | EER=0.3620 r1=0.038 (1s)
1054.2s 947 [r5/ratesonly e31] loss=0.043 m=0.20 | EER=0.3612 r1=0.039 (1s)
1055.5s 948 [r5/ratesonly e32] loss=0.040 m=0.20 | EER=0.3585 r1=0.041 (1s)
1056.8s 949 [r5/ratesonly e33] loss=0.038 m=0.20 | EER=0.3593 r1=0.039 (1s)
1058.2s 950 [r5/ratesonly e34] loss=0.037 m=0.20 | EER=0.3646 r1=0.040 (1s)
1059.5s 951 [r5/ratesonly e35] loss=0.032 m=0.20 | EER=0.3579 r1=0.042 (1s)
1060.8s 952 [r5/ratesonly e36] loss=0.033 m=0.20 | EER=0.3573 r1=0.039 (1s)
1062.1s 953 [r5/ratesonly e37] loss=0.035 m=0.20 | EER=0.3579 r1=0.040 (1s)
1063.5s 954 [r5/ratesonly e38] loss=0.033 m=0.20 | EER=0.3606 r1=0.038 (1s)
1064.8s 955 [r5/ratesonly e39] loss=0.034 m=0.20 | EER=0.3575 r1=0.041 (1s)
1066.2s 956 [r5/wshuf e00] loss=8.255 m=0.00 | EER=0.4267 r1=0.027 (1s)
1067.5s 957 [r5/wshuf e01] loss=7.710 m=0.01 | EER=0.3558 r1=0.042 (1s)
1068.8s 958 [r5/wshuf e02] loss=7.552 m=0.03 | EER=0.3511 r1=0.047 (1s)
1070.1s 959 [r5/wshuf e03] loss=7.295 m=0.04 | EER=0.3280 r1=0.044 (1s)
1071.4s 960 [r5/wshuf e04] loss=6.727 m=0.05 | EER=0.3337 r1=0.058 (1s)
1072.8s 961 [r5/wshuf e05] loss=6.124 m=0.07 | EER=0.3279 r1=0.059 (1s)
1074.1s 962 [r5/wshuf e06] loss=5.624 m=0.08 | EER=0.3224 r1=0.060 (1s)
1075.4s 963 [r5/wshuf e07] loss=5.218 m=0.09 | EER=0.3340 r1=0.052 (1s)
1076.7s 964 [r5/wshuf e08] loss=4.918 m=0.11 | EER=0.3373 r1=0.062 (1s)
1078.0s 965 [r5/wshuf e09] loss=4.683 m=0.12 | EER=0.3313 r1=0.058 (1s)
1079.3s 966 [r5/wshuf e10] loss=4.345 m=0.13 | EER=0.3465 r1=0.062 (1s)
1080.7s 967 [r5/wshuf e11] loss=4.101 m=0.15 | EER=0.3366 r1=0.054 (1s)
1082.0s 968 [r5/wshuf e12] loss=3.711 m=0.16 | EER=0.3492 r1=0.056 (1s)
1083.4s 969 [r5/wshuf e13] loss=3.388 m=0.17 | EER=0.3618 r1=0.046 (1s)
1084.7s 970 [r5/wshuf e14] loss=3.052 m=0.19 | EER=0.3556 r1=0.029 (1s)
1086.0s 971 [r5/wshuf e15] loss=2.713 m=0.20 | EER=0.3571 r1=0.049 (1s)
1087.3s 972 [r5/wshuf e16] loss=2.163 m=0.20 | EER=0.3551 r1=0.043 (1s)
1088.7s 973 [r5/wshuf e17] loss=1.681 m=0.20 | EER=0.3532 r1=0.035 (1s)
1090.0s 974 [r5/wshuf e18] loss=1.198 m=0.20 | EER=0.3553 r1=0.041 (1s)
1091.3s 975 [r5/wshuf e19] loss=0.867 m=0.20 | EER=0.3532 r1=0.039 (1s)
1092.6s 976 [r5/wshuf e20] loss=0.604 m=0.20 | EER=0.3580 r1=0.040 (1s)
1093.9s 977 [r5/wshuf e21] loss=0.397 m=0.20 | EER=0.3591 r1=0.036 (1s)
1095.3s 978 [r5/wshuf e22] loss=0.261 m=0.20 | EER=0.3579 r1=0.041 (1s)
1096.6s 979 [r5/wshuf e23] loss=0.177 m=0.20 | EER=0.3519 r1=0.042 (1s)
1097.9s 980 [r5/wshuf e24] loss=0.134 m=0.20 | EER=0.3582 r1=0.034 (1s)
1099.2s 981 [r5/wshuf e25] loss=0.096 m=0.20 | EER=0.3641 r1=0.038 (1s)
1100.5s 982 [r5/wshuf e26] loss=0.074 m=0.20 | EER=0.3585 r1=0.029 (1s)
1101.8s 983 [r5/wshuf e27] loss=0.058 m=0.20 | EER=0.3606 r1=0.029 (1s)
1103.2s 984 [r5/wshuf e28] loss=0.052 m=0.20 | EER=0.3565 r1=0.035 (1s)
1104.5s 985 [r5/wshuf e29] loss=0.046 m=0.20 | EER=0.3564 r1=0.035 (1s)
1105.8s 986 [r5/wshuf e30] loss=0.039 m=0.20 | EER=0.3617 r1=0.036 (1s)
1107.1s 987 [r5/wshuf e31] loss=0.037 m=0.20 | EER=0.3572 r1=0.038 (1s)
1108.4s 988 [r5/wshuf e32] loss=0.037 m=0.20 | EER=0.3579 r1=0.037 (1s)
1109.7s 989 [r5/wshuf e33] loss=0.034 m=0.20 | EER=0.3606 r1=0.034 (1s)
1111.1s 990 [r5/wshuf e34] loss=0.031 m=0.20 | EER=0.3611 r1=0.034 (1s)
1112.4s 991 [r5/wshuf e35] loss=0.031 m=0.20 | EER=0.3598 r1=0.033 (1s)
1113.7s 992 [r5/wshuf e36] loss=0.031 m=0.20 | EER=0.3606 r1=0.034 (1s)
1115.0s 993 [r5/wshuf e37] loss=0.031 m=0.20 | EER=0.3622 r1=0.034 (1s)
1116.3s 994 [r5/wshuf e38] loss=0.031 m=0.20 | EER=0.3597 r1=0.032 (1s)
1117.6s 995 [r5/wshuf e39] loss=0.032 m=0.20 | EER=0.3606 r1=0.034 (1s)
1118.3s 996 
1118.3s 997 ===== typesplit: image (4, 7, 80) | train 8000 / test 1004 | exc_scale 2.193 =====
1119.5s 998 [typesplit/full e00] loss=8.247 m=0.00 | EER=0.4217 r1=0.037 (1s)
1120.5s 999 [typesplit/full e01] loss=7.744 m=0.01 | EER=0.3819 r1=0.046 (1s)
1121.6s 1000 [typesplit/full e02] loss=7.623 m=0.03 | EER=0.3443 r1=0.061 (1s)
1122.7s 1001 [typesplit/full e03] loss=7.269 m=0.04 | EER=0.3272 r1=0.050 (1s)
1123.7s 1002 [typesplit/full e04] loss=6.621 m=0.05 | EER=0.3141 r1=0.060 (1s)
1124.8s 1003 [typesplit/full e05] loss=6.045 m=0.07 | EER=0.3259 r1=0.065 (1s)
1125.9s 1004 [typesplit/full e06] loss=5.649 m=0.08 | EER=0.3353 r1=0.069 (1s)
1126.9s 1005 [typesplit/full e07] loss=5.396 m=0.09 | EER=0.3280 r1=0.067 (1s)
1128.0s 1006 [typesplit/full e08] loss=5.272 m=0.11 | EER=0.3220 r1=0.079 (1s)
1129.0s 1007 [typesplit/full e09] loss=5.136 m=0.12 | EER=0.3312 r1=0.066 (1s)
1130.1s 1008 [typesplit/full e10] loss=5.029 m=0.13 | EER=0.3267 r1=0.064 (1s)
1131.2s 1009 [typesplit/full e11] loss=5.010 m=0.15 | EER=0.3234 r1=0.058 (1s)
1132.2s 1010 [typesplit/full e12] loss=4.859 m=0.16 | EER=0.3327 r1=0.066 (1s)
1133.3s 1011 [typesplit/full e13] loss=4.734 m=0.17 | EER=0.3274 r1=0.077 (1s)
1134.4s 1012 [typesplit/full e14] loss=4.576 m=0.19 | EER=0.3347 r1=0.061 (1s)
1135.4s 1013 [typesplit/full e15] loss=4.387 m=0.20 | EER=0.3293 r1=0.061 (1s)
1136.5s 1014 [typesplit/full e16] loss=3.928 m=0.20 | EER=0.3330 r1=0.060 (1s)
1137.5s 1015 [typesplit/full e17] loss=3.441 m=0.20 | EER=0.3400 r1=0.062 (1s)
1138.6s 1016 [typesplit/full e18] loss=2.868 m=0.20 | EER=0.3453 r1=0.058 (1s)
1139.7s 1017 [typesplit/full e19] loss=2.412 m=0.20 | EER=0.3503 r1=0.069 (1s)
1140.7s 1018 [typesplit/full e20] loss=1.900 m=0.20 | EER=0.3479 r1=0.058 (1s)
1141.8s 1019 [typesplit/full e21] loss=1.460 m=0.20 | EER=0.3545 r1=0.041 (1s)
1142.9s 1020 [typesplit/full e22] loss=1.141 m=0.20 | EER=0.3560 r1=0.046 (1s)
1144.0s 1021 [typesplit/full e23] loss=0.863 m=0.20 | EER=0.3508 r1=0.047 (1s)
1145.1s 1022 [typesplit/full e24] loss=0.655 m=0.20 | EER=0.3567 r1=0.052 (1s)
1146.2s 1023 [typesplit/full e25] loss=0.466 m=0.20 | EER=0.3513 r1=0.052 (1s)
1147.2s 1024 [typesplit/full e26] loss=0.354 m=0.20 | EER=0.3501 r1=0.048 (1s)
1148.3s 1025 [typesplit/full e27] loss=0.260 m=0.20 | EER=0.3585 r1=0.045 (1s)
1149.4s 1026 [typesplit/full e28] loss=0.203 m=0.20 | EER=0.3578 r1=0.047 (1s)
1150.5s 1027 [typesplit/full e29] loss=0.165 m=0.20 | EER=0.3558 r1=0.057 (1s)
1151.6s 1028 [typesplit/full e30] loss=0.132 m=0.20 | EER=0.3565 r1=0.050 (1s)
1152.6s 1029 [typesplit/full e31] loss=0.122 m=0.20 | EER=0.3601 r1=0.049 (1s)
1153.7s 1030 [typesplit/full e32] loss=0.107 m=0.20 | EER=0.3618 r1=0.043 (1s)
1154.8s 1031 [typesplit/full e33] loss=0.092 m=0.20 | EER=0.3612 r1=0.049 (1s)
1155.9s 1032 [typesplit/full e34] loss=0.090 m=0.20 | EER=0.3621 r1=0.045 (1s)
1157.0s 1033 [typesplit/full e35] loss=0.088 m=0.20 | EER=0.3612 r1=0.049 (1s)
1158.1s 1034 [typesplit/full e36] loss=0.084 m=0.20 | EER=0.3622 r1=0.050 (1s)
1159.2s 1035 [typesplit/full e37] loss=0.087 m=0.20 | EER=0.3617 r1=0.046 (1s)
1160.2s 1036 [typesplit/full e38] loss=0.084 m=0.20 | EER=0.3625 r1=0.049 (1s)
1161.3s 1037 [typesplit/full e39] loss=0.084 m=0.20 | EER=0.3626 r1=0.049 (1s)
1162.5s 1038 [typesplit/ratesonly e00] loss=8.187 m=0.00 | EER=0.4148 r1=0.033 (1s)
1163.5s 1039 [typesplit/ratesonly e01] loss=7.626 m=0.01 | EER=0.3771 r1=0.045 (1s)
1164.6s 1040 [typesplit/ratesonly e02] loss=7.463 m=0.03 | EER=0.3619 r1=0.050 (1s)
1165.6s 1041 [typesplit/ratesonly e03] loss=7.148 m=0.04 | EER=0.3415 r1=0.055 (1s)
1166.7s 1042 [typesplit/ratesonly e04] loss=6.497 m=0.05 | EER=0.3327 r1=0.060 (1s)
1167.8s 1043 [typesplit/ratesonly e05] loss=5.921 m=0.07 | EER=0.3339 r1=0.062 (1s)
1168.8s 1044 [typesplit/ratesonly e06] loss=5.478 m=0.08 | EER=0.3428 r1=0.067 (1s)
1169.9s 1045 [typesplit/ratesonly e07] loss=5.169 m=0.09 | EER=0.3340 r1=0.065 (1s)
1171.0s 1046 [typesplit/ratesonly e08] loss=5.017 m=0.11 | EER=0.3246 r1=0.069 (1s)
1172.1s 1047 [typesplit/ratesonly e09] loss=4.868 m=0.12 | EER=0.3320 r1=0.067 (1s)
1173.2s 1048 [typesplit/ratesonly e10] loss=4.698 m=0.13 | EER=0.3274 r1=0.064 (1s)
1174.3s 1049 [typesplit/ratesonly e11] loss=4.598 m=0.15 | EER=0.3319 r1=0.055 (1s)
1175.4s 1050 [typesplit/ratesonly e12] loss=4.389 m=0.16 | EER=0.3380 r1=0.071 (1s)
1176.4s 1051 [typesplit/ratesonly e13] loss=4.102 m=0.17 | EER=0.3353 r1=0.071 (1s)
1177.5s 1052 [typesplit/ratesonly e14] loss=3.953 m=0.19 | EER=0.3420 r1=0.059 (1s)
1178.5s 1053 [typesplit/ratesonly e15] loss=3.692 m=0.20 | EER=0.3412 r1=0.061 (1s)
1179.6s 1054 [typesplit/ratesonly e16] loss=3.195 m=0.20 | EER=0.3486 r1=0.070 (1s)
1180.8s 1055 [typesplit/ratesonly e17] loss=2.707 m=0.20 | EER=0.3553 r1=0.057 (1s)
1181.8s 1056 [typesplit/ratesonly e18] loss=2.176 m=0.20 | EER=0.3466 r1=0.052 (1s)
1182.9s 1057 [typesplit/ratesonly e19] loss=1.687 m=0.20 | EER=0.3513 r1=0.064 (1s)
1184.0s 1058 [typesplit/ratesonly e20] loss=1.277 m=0.20 | EER=0.3512 r1=0.055 (1s)
1185.0s 1059 [typesplit/ratesonly e21] loss=0.908 m=0.20 | EER=0.3611 r1=0.042 (1s)
1186.1s 1060 [typesplit/ratesonly e22] loss=0.679 m=0.20 | EER=0.3583 r1=0.049 (1s)
1187.2s 1061 [typesplit/ratesonly e23] loss=0.474 m=0.20 | EER=0.3591 r1=0.047 (1s)
1188.3s 1062 [typesplit/ratesonly e24] loss=0.353 m=0.20 | EER=0.3563 r1=0.048 (1s)
1189.4s 1063 [typesplit/ratesonly e25] loss=0.246 m=0.20 | EER=0.3630 r1=0.049 (1s)
1190.6s 1064 [typesplit/ratesonly e26] loss=0.182 m=0.20 | EER=0.3687 r1=0.055 (1s)
1191.7s 1065 [typesplit/ratesonly e27] loss=0.140 m=0.20 | EER=0.3630 r1=0.044 (1s)
1192.7s 1066 [typesplit/ratesonly e28] loss=0.107 m=0.20 | EER=0.3645 r1=0.042 (1s)
1193.8s 1067 [typesplit/ratesonly e29] loss=0.096 m=0.20 | EER=0.3559 r1=0.049 (1s)
1194.9s 1068 [typesplit/ratesonly e30] loss=0.083 m=0.20 | EER=0.3612 r1=0.043 (1s)
1196.0s 1069 [typesplit/ratesonly e31] loss=0.080 m=0.20 | EER=0.3619 r1=0.044 (1s)
1197.1s 1070 [typesplit/ratesonly e32] loss=0.067 m=0.20 | EER=0.3599 r1=0.045 (1s)
1198.1s 1071 [typesplit/ratesonly e33] loss=0.063 m=0.20 | EER=0.3619 r1=0.042 (1s)
1199.2s 1072 [typesplit/ratesonly e34] loss=0.061 m=0.20 | EER=0.3630 r1=0.042 (1s)
1200.3s 1073 [typesplit/ratesonly e35] loss=0.055 m=0.20 | EER=0.3600 r1=0.044 (1s)
1201.4s 1074 [typesplit/ratesonly e36] loss=0.055 m=0.20 | EER=0.3611 r1=0.043 (1s)
1202.5s 1075 [typesplit/ratesonly e37] loss=0.056 m=0.20 | EER=0.3633 r1=0.043 (1s)
1203.6s 1076 [typesplit/ratesonly e38] loss=0.055 m=0.20 | EER=0.3625 r1=0.044 (1s)
1204.7s 1077 [typesplit/ratesonly e39] loss=0.058 m=0.20 | EER=0.3600 r1=0.046 (1s)
1205.9s 1078 [typesplit/wshuf e00] loss=8.249 m=0.00 | EER=0.4109 r1=0.026 (1s)
1207.0s 1079 [typesplit/wshuf e01] loss=7.767 m=0.01 | EER=0.3654 r1=0.039 (1s)
1208.0s 1080 [typesplit/wshuf e02] loss=7.641 m=0.03 | EER=0.3681 r1=0.060 (1s)
1209.1s 1081 [typesplit/wshuf e03] loss=7.300 m=0.04 | EER=0.3487 r1=0.058 (1s)
1210.2s 1082 [typesplit/wshuf e04] loss=6.608 m=0.05 | EER=0.3382 r1=0.057 (1s)
1211.3s 1083 [typesplit/wshuf e05] loss=6.061 m=0.07 | EER=0.3446 r1=0.075 (1s)
1212.4s 1084 [typesplit/wshuf e06] loss=5.633 m=0.08 | EER=0.3340 r1=0.068 (1s)
1213.5s 1085 [typesplit/wshuf e07] loss=5.344 m=0.09 | EER=0.3286 r1=0.057 (1s)
1214.6s 1086 [typesplit/wshuf e08] loss=5.265 m=0.11 | EER=0.3268 r1=0.074 (1s)
1215.6s 1087 [typesplit/wshuf e09] loss=5.109 m=0.12 | EER=0.3427 r1=0.066 (1s)
1216.7s 1088 [typesplit/wshuf e10] loss=5.011 m=0.13 | EER=0.3307 r1=0.060 (1s)
1217.8s 1089 [typesplit/wshuf e11] loss=4.977 m=0.15 | EER=0.3339 r1=0.064 (1s)
1218.9s 1090 [typesplit/wshuf e12] loss=4.817 m=0.16 | EER=0.3420 r1=0.069 (1s)
1220.0s 1091 [typesplit/wshuf e13] loss=4.722 m=0.17 | EER=0.3425 r1=0.058 (1s)
1221.0s 1092 [typesplit/wshuf e14] loss=4.585 m=0.19 | EER=0.3400 r1=0.065 (1s)
1222.2s 1093 [typesplit/wshuf e15] loss=4.385 m=0.20 | EER=0.3433 r1=0.064 (1s)
1223.2s 1094 [typesplit/wshuf e16] loss=3.961 m=0.20 | EER=0.3373 r1=0.060 (1s)
1224.3s 1095 [typesplit/wshuf e17] loss=3.472 m=0.20 | EER=0.3500 r1=0.057 (1s)
1225.4s 1096 [typesplit/wshuf e18] loss=2.899 m=0.20 | EER=0.3406 r1=0.058 (1s)
1226.5s 1097 [typesplit/wshuf e19] loss=2.415 m=0.20 | EER=0.3519 r1=0.058 (1s)
1227.5s 1098 [typesplit/wshuf e20] loss=1.978 m=0.20 | EER=0.3519 r1=0.053 (1s)
1228.7s 1099 [typesplit/wshuf e21] loss=1.519 m=0.20 | EER=0.3505 r1=0.040 (1s)
1229.8s 1100 [typesplit/wshuf e22] loss=1.202 m=0.20 | EER=0.3556 r1=0.046 (1s)
1230.9s 1101 [typesplit/wshuf e23] loss=0.905 m=0.20 | EER=0.3579 r1=0.044 (1s)
1231.9s 1102 [typesplit/wshuf e24] loss=0.685 m=0.20 | EER=0.3561 r1=0.053 (1s)
1233.0s 1103 [typesplit/wshuf e25] loss=0.472 m=0.20 | EER=0.3559 r1=0.042 (1s)
1234.1s 1104 [typesplit/wshuf e26] loss=0.363 m=0.20 | EER=0.3594 r1=0.046 (1s)
1235.2s 1105 [typesplit/wshuf e27] loss=0.263 m=0.20 | EER=0.3630 r1=0.043 (1s)
1236.2s 1106 [typesplit/wshuf e28] loss=0.214 m=0.20 | EER=0.3610 r1=0.041 (1s)
1237.3s 1107 [typesplit/wshuf e29] loss=0.177 m=0.20 | EER=0.3632 r1=0.040 (1s)
1238.4s 1108 [typesplit/wshuf e30] loss=0.145 m=0.20 | EER=0.3604 r1=0.038 (1s)
1239.4s 1109 [typesplit/wshuf e31] loss=0.125 m=0.20 | EER=0.3639 r1=0.043 (1s)
1240.5s 1110 [typesplit/wshuf e32] loss=0.115 m=0.20 | EER=0.3584 r1=0.040 (1s)
1241.6s 1111 [typesplit/wshuf e33] loss=0.100 m=0.20 | EER=0.3602 r1=0.043 (1s)
1242.7s 1112 [typesplit/wshuf e34] loss=0.091 m=0.20 | EER=0.3627 r1=0.043 (1s)
1243.9s 1113 [typesplit/wshuf e35] loss=0.090 m=0.20 | EER=0.3576 r1=0.045 (1s)
1244.9s 1114 [typesplit/wshuf e36] loss=0.085 m=0.20 | EER=0.3592 r1=0.042 (1s)
1246.0s 1115 [typesplit/wshuf e37] loss=0.087 m=0.20 | EER=0.3592 r1=0.044 (1s)
1247.1s 1116 [typesplit/wshuf e38] loss=0.087 m=0.20 | EER=0.3618 r1=0.042 (1s)
1248.1s 1117 [typesplit/wshuf e39] loss=0.088 m=0.20 | EER=0.3598 r1=0.043 (1s)
1249.0s 1118 
1249.0s 1119 ===== wrap: image (4, 7, 80) | train 8000 / test 1004 | exc_scale 2.647 =====
1250.2s 1120 [wrap/full e00] loss=8.137 m=0.00 | EER=0.4296 r1=0.018 (1s)
1251.3s 1121 [wrap/full e01] loss=7.609 m=0.01 | EER=0.3763 r1=0.033 (1s)
1252.3s 1122 [wrap/full e02] loss=7.426 m=0.03 | EER=0.3519 r1=0.058 (1s)
1253.5s 1123 [wrap/full e03] loss=7.057 m=0.04 | EER=0.3307 r1=0.067 (1s)
1254.6s 1124 [wrap/full e04] loss=6.386 m=0.05 | EER=0.3307 r1=0.076 (1s)
1255.6s 1125 [wrap/full e05] loss=5.719 m=0.07 | EER=0.3340 r1=0.080 (1s)
1256.7s 1126 [wrap/full e06] loss=5.231 m=0.08 | EER=0.3394 r1=0.059 (1s)
1257.8s 1127 [wrap/full e07] loss=4.895 m=0.09 | EER=0.3252 r1=0.076 (1s)
1258.9s 1128 [wrap/full e08] loss=4.682 m=0.11 | EER=0.3353 r1=0.070 (1s)
1260.0s 1129 [wrap/full e09] loss=4.483 m=0.12 | EER=0.3312 r1=0.064 (1s)
1261.1s 1130 [wrap/full e10] loss=4.220 m=0.13 | EER=0.3318 r1=0.065 (1s)
1262.2s 1131 [wrap/full e11] loss=4.090 m=0.15 | EER=0.3451 r1=0.064 (1s)
1263.3s 1132 [wrap/full e12] loss=3.831 m=0.16 | EER=0.3413 r1=0.058 (1s)
1264.3s 1133 [wrap/full e13] loss=3.577 m=0.17 | EER=0.3468 r1=0.058 (1s)
1265.4s 1134 [wrap/full e14] loss=3.368 m=0.19 | EER=0.3446 r1=0.059 (1s)
1266.5s 1135 [wrap/full e15] loss=3.034 m=0.20 | EER=0.3445 r1=0.054 (1s)
1267.6s 1136 [wrap/full e16] loss=2.598 m=0.20 | EER=0.3540 r1=0.055 (1s)
1268.7s 1137 [wrap/full e17] loss=2.140 m=0.20 | EER=0.3464 r1=0.047 (1s)
1269.8s 1138 [wrap/full e18] loss=1.633 m=0.20 | EER=0.3559 r1=0.046 (1s)
1270.8s 1139 [wrap/full e19] loss=1.243 m=0.20 | EER=0.3610 r1=0.046 (1s)
1272.0s 1140 [wrap/full e20] loss=0.894 m=0.20 | EER=0.3627 r1=0.046 (1s)
1273.0s 1141 [wrap/full e21] loss=0.613 m=0.20 | EER=0.3586 r1=0.042 (1s)
1274.1s 1142 [wrap/full e22] loss=0.449 m=0.20 | EER=0.3651 r1=0.036 (1s)
1275.1s 1143 [wrap/full e23] loss=0.326 m=0.20 | EER=0.3624 r1=0.048 (1s)
1276.2s 1144 [wrap/full e24] loss=0.230 m=0.20 | EER=0.3633 r1=0.038 (1s)
1277.3s 1145 [wrap/full e25] loss=0.162 m=0.20 | EER=0.3586 r1=0.034 (1s)
1278.4s 1146 [wrap/full e26] loss=0.122 m=0.20 | EER=0.3578 r1=0.030 (1s)
1279.5s 1147 [wrap/full e27] loss=0.098 m=0.20 | EER=0.3548 r1=0.037 (1s)
1280.6s 1148 [wrap/full e28] loss=0.078 m=0.20 | EER=0.3580 r1=0.045 (1s)
1281.7s 1149 [wrap/full e29] loss=0.068 m=0.20 | EER=0.3613 r1=0.038 (1s)
1282.7s 1150 [wrap/full e30] loss=0.058 m=0.20 | EER=0.3665 r1=0.042 (1s)
1283.8s 1151 [wrap/full e31] loss=0.053 m=0.20 | EER=0.3667 r1=0.041 (1s)
1284.9s 1152 [wrap/full e32] loss=0.052 m=0.20 | EER=0.3673 r1=0.037 (1s)
1285.9s 1153 [wrap/full e33] loss=0.045 m=0.20 | EER=0.3639 r1=0.040 (1s)
1287.0s 1154 [wrap/full e34] loss=0.044 m=0.20 | EER=0.3619 r1=0.039 (1s)
1288.0s 1155 [wrap/full e35] loss=0.044 m=0.20 | EER=0.3695 r1=0.037 (1s)
1289.1s 1156 [wrap/full e36] loss=0.044 m=0.20 | EER=0.3619 r1=0.040 (1s)
1290.2s 1157 [wrap/full e37] loss=0.044 m=0.20 | EER=0.3668 r1=0.039 (1s)
1291.3s 1158 [wrap/full e38] loss=0.044 m=0.20 | EER=0.3680 r1=0.040 (1s)
1292.4s 1159 [wrap/full e39] loss=0.045 m=0.20 | EER=0.3664 r1=0.043 (1s)
1293.6s 1160 [wrap/ratesonly e00] loss=8.131 m=0.00 | EER=0.4403 r1=0.014 (1s)
1294.7s 1161 [wrap/ratesonly e01] loss=7.540 m=0.01 | EER=0.3693 r1=0.027 (1s)
1295.8s 1162 [wrap/ratesonly e02] loss=7.342 m=0.03 | EER=0.3460 r1=0.041 (1s)
1296.9s 1163 [wrap/ratesonly e03] loss=7.000 m=0.04 | EER=0.3305 r1=0.060 (1s)
1297.9s 1164 [wrap/ratesonly e04] loss=6.334 m=0.05 | EER=0.3325 r1=0.067 (1s)
1299.0s 1165 [wrap/ratesonly e05] loss=5.740 m=0.07 | EER=0.3292 r1=0.058 (1s)
1300.1s 1166 [wrap/ratesonly e06] loss=5.172 m=0.08 | EER=0.3286 r1=0.068 (1s)
1301.2s 1167 [wrap/ratesonly e07] loss=4.817 m=0.09 | EER=0.3271 r1=0.056 (1s)
1302.3s 1168 [wrap/ratesonly e08] loss=4.566 m=0.11 | EER=0.3360 r1=0.058 (1s)
1303.4s 1169 [wrap/ratesonly e09] loss=4.270 m=0.12 | EER=0.3361 r1=0.056 (1s)
1304.5s 1170 [wrap/ratesonly e10] loss=3.977 m=0.13 | EER=0.3380 r1=0.038 (1s)
1305.5s 1171 [wrap/ratesonly e11] loss=3.736 m=0.15 | EER=0.3426 r1=0.045 (1s)
1306.6s 1172 [wrap/ratesonly e12] loss=3.445 m=0.16 | EER=0.3561 r1=0.044 (1s)
1307.7s 1173 [wrap/ratesonly e13] loss=3.142 m=0.17 | EER=0.3474 r1=0.032 (1s)
1308.7s 1174 [wrap/ratesonly e14] loss=2.870 m=0.19 | EER=0.3527 r1=0.037 (1s)
1309.8s 1175 [wrap/ratesonly e15] loss=2.599 m=0.20 | EER=0.3513 r1=0.042 (1s)
1310.9s 1176 [wrap/ratesonly e16] loss=2.107 m=0.20 | EER=0.3558 r1=0.039 (1s)
1312.0s 1177 [wrap/ratesonly e17] loss=1.700 m=0.20 | EER=0.3588 r1=0.034 (1s)
1313.1s 1178 [wrap/ratesonly e18] loss=1.208 m=0.20 | EER=0.3606 r1=0.046 (1s)
1314.2s 1179 [wrap/ratesonly e19] loss=0.900 m=0.20 | EER=0.3628 r1=0.039 (1s)
1315.2s 1180 [wrap/ratesonly e20] loss=0.616 m=0.20 | EER=0.3652 r1=0.035 (1s)
1316.3s 1181 [wrap/ratesonly e21] loss=0.403 m=0.20 | EER=0.3599 r1=0.038 (1s)
1317.4s 1182 [wrap/ratesonly e22] loss=0.276 m=0.20 | EER=0.3699 r1=0.030 (1s)
1318.5s 1183 [wrap/ratesonly e23] loss=0.200 m=0.20 | EER=0.3592 r1=0.032 (1s)
1319.6s 1184 [wrap/ratesonly e24] loss=0.146 m=0.20 | EER=0.3634 r1=0.031 (1s)
1320.6s 1185 [wrap/ratesonly e25] loss=0.102 m=0.20 | EER=0.3631 r1=0.028 (1s)
1321.8s 1186 [wrap/ratesonly e26] loss=0.081 m=0.20 | EER=0.3616 r1=0.027 (1s)
1322.9s 1187 [wrap/ratesonly e27] loss=0.065 m=0.20 | EER=0.3619 r1=0.027 (1s)
1324.0s 1188 [wrap/ratesonly e28] loss=0.059 m=0.20 | EER=0.3646 r1=0.026 (1s)
1325.1s 1189 [wrap/ratesonly e29] loss=0.051 m=0.20 | EER=0.3607 r1=0.029 (1s)
1326.2s 1190 [wrap/ratesonly e30] loss=0.047 m=0.20 | EER=0.3625 r1=0.025 (1s)
1327.3s 1191 [wrap/ratesonly e31] loss=0.040 m=0.20 | EER=0.3659 r1=0.028 (1s)
1328.4s 1192 [wrap/ratesonly e32] loss=0.042 m=0.20 | EER=0.3645 r1=0.025 (1s)
1329.4s 1193 [wrap/ratesonly e33] loss=0.040 m=0.20 | EER=0.3633 r1=0.029 (1s)
1330.5s 1194 [wrap/ratesonly e34] loss=0.036 m=0.20 | EER=0.3698 r1=0.026 (1s)
1331.6s 1195 [wrap/ratesonly e35] loss=0.036 m=0.20 | EER=0.3672 r1=0.028 (1s)
1332.8s 1196 [wrap/ratesonly e36] loss=0.035 m=0.20 | EER=0.3639 r1=0.030 (1s)
1333.8s 1197 [wrap/ratesonly e37] loss=0.034 m=0.20 | EER=0.3658 r1=0.026 (1s)
1334.9s 1198 [wrap/ratesonly e38] loss=0.035 m=0.20 | EER=0.3665 r1=0.024 (1s)
1335.9s 1199 [wrap/ratesonly e39] loss=0.036 m=0.20 | EER=0.3670 r1=0.026 (1s)
1337.1s 1200 [wrap/wshuf e00] loss=8.138 m=0.00 | EER=0.4426 r1=0.018 (1s)
1338.2s 1201 [wrap/wshuf e01] loss=7.623 m=0.01 | EER=0.3845 r1=0.031 (1s)
1339.2s 1202 [wrap/wshuf e02] loss=7.425 m=0.03 | EER=0.3494 r1=0.055 (1s)
1340.3s 1203 [wrap/wshuf e03] loss=7.093 m=0.04 | EER=0.3360 r1=0.050 (1s)
1341.4s 1204 [wrap/wshuf e04] loss=6.438 m=0.05 | EER=0.3360 r1=0.051 (1s)
1342.5s 1205 [wrap/wshuf e05] loss=5.751 m=0.07 | EER=0.3353 r1=0.057 (1s)
1343.6s 1206 [wrap/wshuf e06] loss=5.225 m=0.08 | EER=0.3260 r1=0.056 (1s)
1344.6s 1207 [wrap/wshuf e07] loss=4.859 m=0.09 | EER=0.3299 r1=0.059 (1s)
1345.7s 1208 [wrap/wshuf e08] loss=4.612 m=0.11 | EER=0.3326 r1=0.054 (1s)
1346.8s 1209 [wrap/wshuf e09] loss=4.318 m=0.12 | EER=0.3319 r1=0.054 (1s)
1347.9s 1210 [wrap/wshuf e10] loss=4.069 m=0.13 | EER=0.3367 r1=0.063 (1s)
1349.0s 1211 [wrap/wshuf e11] loss=3.875 m=0.15 | EER=0.3465 r1=0.048 (1s)
1350.0s 1212 [wrap/wshuf e12] loss=3.568 m=0.16 | EER=0.3513 r1=0.053 (1s)
1351.1s 1213 [wrap/wshuf e13] loss=3.342 m=0.17 | EER=0.3532 r1=0.053 (1s)
1352.2s 1214 [wrap/wshuf e14] loss=3.114 m=0.19 | EER=0.3532 r1=0.049 (1s)
1353.3s 1215 [wrap/wshuf e15] loss=2.813 m=0.20 | EER=0.3525 r1=0.051 (1s)
1354.3s 1216 [wrap/wshuf e16] loss=2.332 m=0.20 | EER=0.3519 r1=0.040 (1s)
1355.4s 1217 [wrap/wshuf e17] loss=1.841 m=0.20 | EER=0.3526 r1=0.041 (1s)
1356.5s 1218 [wrap/wshuf e18] loss=1.364 m=0.20 | EER=0.3543 r1=0.028 (1s)
1357.5s 1219 [wrap/wshuf e19] loss=0.985 m=0.20 | EER=0.3610 r1=0.037 (1s)
1358.6s 1220 [wrap/wshuf e20] loss=0.719 m=0.20 | EER=0.3637 r1=0.032 (1s)
1359.6s 1221 [wrap/wshuf e21] loss=0.472 m=0.20 | EER=0.3513 r1=0.030 (1s)
1360.7s 1222 [wrap/wshuf e22] loss=0.338 m=0.20 | EER=0.3592 r1=0.032 (1s)
1361.8s 1223 [wrap/wshuf e23] loss=0.232 m=0.20 | EER=0.3561 r1=0.034 (1s)
1363.0s 1224 [wrap/wshuf e24] loss=0.164 m=0.20 | EER=0.3638 r1=0.031 (1s)
1364.0s 1225 [wrap/wshuf e25] loss=0.115 m=0.20 | EER=0.3663 r1=0.029 (1s)
1365.1s 1226 [wrap/wshuf e26] loss=0.095 m=0.20 | EER=0.3645 r1=0.031 (1s)
1366.2s 1227 [wrap/wshuf e27] loss=0.075 m=0.20 | EER=0.3634 r1=0.034 (1s)
1367.3s 1228 [wrap/wshuf e28] loss=0.061 m=0.20 | EER=0.3612 r1=0.028 (1s)
1368.4s 1229 [wrap/wshuf e29] loss=0.057 m=0.20 | EER=0.3599 r1=0.032 (1s)
1369.5s 1230 [wrap/wshuf e30] loss=0.049 m=0.20 | EER=0.3614 r1=0.030 (1s)
1370.6s 1231 [wrap/wshuf e31] loss=0.047 m=0.20 | EER=0.3614 r1=0.030 (1s)
1371.7s 1232 [wrap/wshuf e32] loss=0.043 m=0.20 | EER=0.3618 r1=0.032 (1s)
1372.7s 1233 [wrap/wshuf e33] loss=0.039 m=0.20 | EER=0.3683 r1=0.030 (1s)
1373.8s 1234 [wrap/wshuf e34] loss=0.038 m=0.20 | EER=0.3627 r1=0.031 (1s)
1374.9s 1235 [wrap/wshuf e35] loss=0.037 m=0.20 | EER=0.3619 r1=0.031 (1s)
1376.0s 1236 [wrap/wshuf e36] loss=0.038 m=0.20 | EER=0.3652 r1=0.033 (1s)
1377.1s 1237 [wrap/wshuf e37] loss=0.037 m=0.20 | EER=0.3627 r1=0.030 (1s)
1378.1s 1238 [wrap/wshuf e38] loss=0.040 m=0.20 | EER=0.3626 r1=0.033 (1s)
1379.2s 1239 [wrap/wshuf e39] loss=0.037 m=0.20 | EER=0.3645 r1=0.033 (1s)
1379.4s 1240 SWEEP SUMMARY — session-free EER, plateau = mean over e15–39 (n = 25)
1379.4s 1241 
1379.4s 1242 variant        image hidHz |   full  rates  wshuf |  gap r-f      ±   f<r     d       p |     w-f   f<w | best full    r1
1379.4s 1243 ----------------------------------------------------------------------------------------------------------------------
1380.8s 1244 base   (4, 7, 80)   5.0 | 0.3589 0.3634 0.3609 | +0.0045 0.0008 22/25  1.09 1.3e-05 | +0.0020 18/25 | 0.3212 e08 0.036
1380.8s 1245 h160  (4, 7, 160)   5.0 | 0.3588 0.3559 0.3644 | -0.0029 0.0016  7/25 -0.37 7.7e-02 | +0.0056 25/25 | 0.3227 e07 0.047
1380.8s 1246 h40   (4, 7, 40)   5.0 | 0.3654 0.3520 0.3582 | -0.0134 0.0014  2/25 -1.87 1.7e-09 | -0.0073  2/25 | 0.3181 e07 0.047
1380.8s 1247 noinh   (4, 7, 80)   5.0 | 0.3628 0.3534 0.3594 | -0.0094 0.0011  1/25 -1.67 1.4e-08 | -0.0034  6/25 | 0.3267 e05 0.036
1380.8s 1248 pair   (4, 7, 80)   5.0 | 0.3600 0.3601 0.3633 | +0.0002 0.0008 12/25  0.04 8.3e-01 | +0.0033 19/25 | 0.3167 e07 0.045
1380.8s 1249 r1   (4, 3, 80)   5.0 | 0.3602 0.3651 0.3665 | +0.0049 0.0009 22/25  1.14 7.0e-06 | +0.0064 23/25 | 0.3194 e08 0.046
1380.8s 1250 r2   (4, 5, 80)   5.0 | 0.3632 0.3627 0.3614 | -0.0005 0.0008 11/25 -0.12 5.5e-01 | -0.0017  6/25 | 0.3214 e09 0.044
1380.8s 1251 r5  (4, 11, 80)   5.0 | 0.3598 0.3556 0.3583 | -0.0042 0.0010  4/25 -0.82 4.0e-04 | -0.0015  6/25 | 0.3197 e08 0.051
1380.8s 1252 typesplit   (4, 7, 80)   5.0 | 0.3540 0.3584 0.3560 | +0.0044 0.0012 19/25  0.73 1.2e-03 | +0.0021 14/25 | 0.3141 e04 0.051
1380.8s 1253 wrap   (4, 7, 80)   5.0 | 0.3609 0.3630 0.3606 | +0.0021 0.0008 16/25  0.52 1.6e-02 | -0.0004 11/25 | 0.3252 e07 0.041
1380.8s 1254 ----------------------------------------------------------------------------------------------------------------------
1380.8s 1255 ranking by plateau full EER: typesplit 0.3540  h160 0.3588  base 0.3589  r5 0.3598  pair 0.3600  r1 0.3602  wrap 0.3609  noinh 0.3628  r2 0.3632  h40 0.3654
1380.8s 1256 
1380.8s 1257 gap r-f : ratesonly − full (> 0: the STDP weights add identity beyond rates); f<r : epochs where full beats ratesonly
1380.8s 1258 w-f     : wshuf − full (> 0: the gain needs the clip's OWN weights)
1380.8s 1259 hidHz   : calibrated mean hidden rate on the drive-calibration clips
1380.8s 1260 Reference (Round 1, gammatone, full VoxCeleb2→1, 80 ep): gap +0.0212 ± 0.0007, 65/65
1386.7s 1261 /usr/local/lib/python3.13/dist-packages/mistune.py:435: SyntaxWarning: invalid escape sequence '\|'
1386.7s 1262 cells[i][c] = re.sub('\\\\\|', '|', cell)
1386.9s 1263 /usr/local/lib/python3.13/dist-packages/nbconvert/filters/filter_links.py:36: SyntaxWarning: invalid escape sequence '\_'
1386.9s 1264 text = re.sub(r'_', '\_', text) # Escape underscores in display text
1387.6s 1265 [NbConvertApp] Converting notebook __notebook__.ipynb to notebook
1387.9s 1266 [NbConvertApp] Writing 125689 bytes to __notebook__.ipynb
1390.2s 1267 [NbConvertApp] Converting notebook __notebook__.ipynb to html
1390.9s 1268 [NbConvertApp] Writing 480358 bytes to __results__.html
```

</details>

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

**Run:** `ann_backend.ipynb` on Kaggle GPU, raw log `round1_results.txt` (23 min for 30 runs,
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

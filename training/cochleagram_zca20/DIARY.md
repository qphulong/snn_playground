# Result diary — SNN architecture sweep on `cochleagram_zca20`

One entry per round. Written before the next round is proposed, so the history survives even if
the conversation does not.

Phase 2 of `../fingerprint_arch_search/` (`PLAN.md`, Phase 2): run the STDP weight-channel control
on the Phase 1 winning encoding, and find which SNN architecture gives the best fingerprint.
How to run: `RUNNING.md`.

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

⚠️ The old-pipeline rows are **not comparable** in level: full VoxCeleb2 training (~1M clips) and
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
  ~2–3M-parameter CNN that Round 1 trained on ~1M VoxCeleb2 clips. `PLATEAU_FROM = 15` was carried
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

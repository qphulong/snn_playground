# Result diary — fingerprint architecture search

One entry per round. Written before the next round is proposed, so the history survives even if
the conversation does not.

See `PLAN.md` for the question, the design, and the gate.

---

## Round 0 — where we start (2026-09-07, nothing run yet)

**Reference numbers** (full VoxCeleb2 train / VoxCeleb1 eval, open-set, session-free retrieval):

| config | EER |
|---|---|
| Piece-wise full | 0.2042 |
| Static full | 0.2221 |
| Rates only (ir + hr) | 0.2409 |
| Input rate only | 0.2440 |
| Weights only | 0.2795 |
| Hidden rate only | 0.3987 |
| ECAPA alone (5 s clips) | 0.0624 |

**The weight-channel gap, measured epoch-wise over the converged plateau:**

| pipeline | full | rates-only | gap | full better | d | p |
|---|---|---|---|---|---|---|
| Static (whole clip, 1 rate snapshot) | 0.2320 | 0.2539 | **+0.0219 ± 0.0020** | 38/38 | 3.49 | 7×10⁻¹² |
| Piece-wise (200 ms, ~48 snapshots) | 0.2141 | 0.2197 | +0.0055 ± 0.0026 | 28/36 | 0.70 | 0.0012 |

**Open question this directory exists to answer:** the gap shrank 4× when the rate channel gained
temporal resolution. Either the weights encode something rate cannot **(A)**, or they were only
recovering rate-over-time detail the 5-second average discarded **(C)**.

**Starting config** (`../fingerprint_sweep/` champion, closed 2026-09-03 after 6 rounds /
54 variants): `n_epochs=2, r_exc=5, vth_rest=0.45, clip_ms=8000, sust_gain=1.0`.
Pooled noise floor from that loop: **0.0031**.

**Known confound carried in:** the previous FiLM experiment encoded the weight blocks with a flat
`Linear(2816, 64)`, discarding their `(2, 11, 128)` geometry. Its shuffle control came back null.
That null covers *that encoder*, not the fingerprint — see `PLAN.md` rules.

**First thing to verify, before anything else:** whether `ann_backend`'s 0.2042 and
`ecapa_film_snn`'s 0.345 were measured on the same evaluation protocol. `ann_backend` reports
EER 0.2042 with R@1 0.183; the `temp.py` probe reports EER 0.345 with R@1 0.0086 — the R@1 gap is
far larger than the EER gap implies, so the galleries may differ. Everything in `PLAN.md` that
compares the two depends on this.

---

## Round 1 — weight-channel shuffle control on the reference fingerprints (2026-09-15)

**Notebook:** `ann-backend-triplet-fingerprints.ipynb` (deleted 2026-09-15). Full VoxCeleb2 train / VoxCeleb1 eval,
triplet-STDP fingerprints `(3,23,192)` + input/hidden rates, one fingerprint per session, 80
epochs, seed 1234. Not the 300/200 subset screen `PLAN.md` describes — this is the reference-scale
protocol.

**Variants:** one factor — what fills the three weight channels.

| config | weight channels | rates |
|---|---|---|
| `full` | the sample's own | own |
| `wshuf` | another speaker's (fixed seeded donor map, speaker-disjoint, dev + test) | own |
| `ratesonly` | `NEUTRAL_FILL` constant | own |

Channel count and parameter count are identical across all three. Same seed → identical PK
batches and augmentation draws, so the runs are paired epoch-for-epoch (epoch-to-epoch EER
changes correlate r ≈ 0.55 between runs).

**Results** (session-free EER; mean over e15–79, i.e. after margin warmup, n = 65):

| variant | full | rates-only | gap | weights-only | shuffle |
|---|---|---|---|---|---|
| mean e15–79 | **0.2381** | 0.2593 | **+0.0212** | — (not run) | 0.2582 |
| best epoch | 0.2221 (e18) | 0.2409 (e31) | — | — | 0.2404 (e29) |

Paired epoch-wise comparisons, e15–79:

| comparison | gap | better | d | p (t) |
|---|---|---|---|---|
| rates-only − full | +0.0212 ± 0.0007 | 65/65 | 3.98 | 4×10⁻⁴¹ |
| shuffle − full | +0.0201 ± 0.0006 | 65/65 | 3.91 | 1×10⁻⁴⁰ |
| rates-only − shuffle | +0.0011 ± 0.0006 | 37/65 | 0.22 | 0.09 (tie) |

Gap by 10-epoch block:

| epochs | full | shuffle | rates-only | rates − full | shuffle − full |
|---|---|---|---|---|---|
| e00–09 | 0.2761 | 0.2912 | 0.2822 | +0.0062 | +0.0151 |
| e10–19 | 0.2317 | 0.2548 | 0.2591 | +0.0274 | +0.0231 |
| e20–29 | 0.2345 | 0.2507 | 0.2555 | +0.0210 | +0.0162 |
| e30–39 | 0.2310 | 0.2504 | 0.2505 | +0.0195 | +0.0194 |
| e40–49 | 0.2316 | 0.2546 | 0.2559 | +0.0243 | +0.0230 |
| e50–59 | 0.2410 | 0.2607 | 0.2622 | +0.0212 | +0.0197 |
| e60–69 | 0.2445 | 0.2653 | 0.2650 | +0.0205 | +0.0208 |
| e70–79 | 0.2499 | 0.2703 | 0.2686 | +0.0187 | +0.0204 |

**Reading:**
- **The STDP weights carry the clip's speaker identity beyond clip-level firing rates.** `full`
  beats `ratesonly` at 65/65 epochs and beats `wshuf` by the same margin. `wshuf` keeps channel
  count, parameter count and the weight planes' statistics intact, so the gain is not extra
  capacity or generic texture — it requires the weights to belong to the clip.
- **It is identity, not session.** Eval is open-set on disjoint VoxCeleb1 speakers with
  same-session pairs excluded, so the gain can only come from matching a speaker across different
  recordings.
- **Mismatched weights are ignored, not harmful.** `wshuf` is worse than `ratesonly` for the first
  ~10 epochs, then the network learns to discard the channel and ties it for the rest of the run.
- **Robust to window choice.** The gap sits between +0.019 and +0.027 in every block from e10 on,
  including the overfitting tail.
- **Reproduces the reference table exactly.** Best `full` 0.2221 and best `ratesonly` 0.2409 match
  the 2026-07-23 numbers; over e15–52 the gap is +0.0222, 38/38, d = 3.48 (reported: +0.0219,
  38/38, d = 3.49). This settles Round 0's open question for these two rows: the reference numbers
  come from this notebook's protocol and these triplet fingerprints.
- **All three runs overfit after ~e35.** Train loss 10 → 4.2 while test R@1 falls 0.17 → 0.107
  and EER climbs. The gap survives it, but 80 epochs is roughly twice what's needed.
- **Limit: one seed per config.** The ± above are paired standard errors over epochs, not
  run-to-run variance. 0.0212 is ~7× the 0.0031 floor from `../fingerprint_sweep/`, but that
  floor was measured on a different pipeline.
- **Scope of the claim.** This is against a whole-clip (single-snapshot) rate baseline. It says
  nothing about whether the gap survives time-binned rates — that is the (A)/(C) question and
  Round 3's job.

**Decision:** (proposed) the weight-channel result is established at clip-level rates; close it
with a second seed rather than more configs.

**Changed for next round:** (proposed)
- Second seed of `full` and `ratesonly` to put a run-to-run error bar on the gap. `wshuf` does not
  need one.
- `EPOCHS` 80 → ~40.
- Add `weightsonly` to complete the `PLAN.md` metric table.
- Checkpoint the PK sampler / Python / torch RNG state so a resumed run stays paired.

---

## Round 2 — Phase 1 encoding sweep, `rate_backend.ipynb` (2026-09-23)

**Variants:** 7 input encodings (see `PLAN.md` Phase 1 table), ranked on clip-level input spike
rates. VoxCeleb1, 2 s clips, 8000 train clips / 1000 speakers, 1004 test clips / 251 speakers,
503506 test pairs (1506 same-speaker). Seeds (0, 1), 60 epochs, MLP EER = mean over last 20
epochs averaged over seeds.

**Results (spike-rate EER):**

| variant | neurons | cos | LDA | MLP | ±seed | R@1 | spike cost |
|---|---|---|---|---|---|---|---|
| `gamma_phase` | 192 | 0.4003 | 0.3916 | 0.3483 | 0.0040 | 0.045 | +0.0173 |
| `gamma` (ref) | 128 | 0.3997 | 0.3797 | 0.3521 | 0.0053 | 0.052 | +0.0172 |
| `cochleagram` | 128 | 0.4163 | 0.3712 | 0.3416 | 0.0043 | 0.041 | +0.0156 |
| `logmel` | 128 | 0.4250 | 0.4004 | 0.3653 | 0.0010 | 0.033 | +0.0300 |
| `stft` | 128 | 0.4263 | 0.3758 | 0.3597 | 0.0020 | 0.032 | +0.0197 |
| `mfcc` | 80 | 0.3127 | 0.3280 | 0.3342 | 0.0026 | 0.060 | -0.0004 |
| `gfcc` | 80 | 0.3645 | 0.3314 | 0.3379 | 0.0032 | 0.047 | +0.0083 |

**Ranking vs `gamma` — LDA-rate, speaker bootstrap (B = 500):**

| variant | LDA EER | ΔEER | 95% CI | P(better) | verdict |
|---|---|---|---|---|---|
| `mfcc` | 0.3280 | -0.0517 | [-0.0794, -0.0242] | 1.00 | **better** |
| `gfcc` | 0.3314 | -0.0483 | [-0.0745, -0.0175] | 1.00 | **better** |
| `cochleagram` | 0.3712 | -0.0085 | [-0.0356, +0.0218] | 0.71 | tie |
| `stft` | 0.3758 | -0.0039 | [-0.0285, +0.0245] | 0.54 | tie |
| `gamma_phase` | 0.3916 | +0.0119 | [-0.0051, +0.0290] | 0.08 | tie |
| `logmel` | 0.4004 | +0.0207 | [-0.0073, +0.0500] | 0.06 | tie |

**Reading:**
- **`mfcc` and `gfcc` clearly beat the `gamma` reference** on the ranking metric (LDA-rate,
  whole CI below 0) — the only two variants that clear the bootstrap bar. Everything else
  (`cochleagram`, `stft`, `gamma_phase`, `logmel`) ties `gamma`.
- **`mfcc` has the best MLP-rate EER of all seven (0.3342) and near-zero spike cost (-0.0004)**
  — spiking loses essentially nothing over mean input current for MFCC, unlike every frame/filter
  variant (+0.016 to +0.030). `mfcc` also has the best R@1 (0.060).
- **`gamma_phase` (the original Round-1 encoder, with phase neurons) is not better than plain
  `gamma`** on this metric — phase neurons tie the reference, don't beat it.
- This activates the open question flagged in `PLAN.md`: cepstral features (`mfcc`/`gfcc`) have
  no frequency ordering, so `R_EXC_CHANNEL=11` tonotopic STDP connectivity has no meaning on them.
  A cepstral variant won, so Phase 2 needs a connectivity decision before it can start.
- Raw run also wrote `rate_backend_results.json`, not committed to the repo (remote/cloud run
  environment — path shows `/usr/local/lib/python3.12/...`, not local).

**Decision:** Phase 1 winner is `mfcc` (or `gfcc` as a close second, same bootstrap tier).
Before Phase 2 (STDP shuffle control on the winner): decide non-tonotopic connectivity for
cepstral input — this was left open in `PLAN.md` and is now live.

**Changed for next round:** Resolve the tonotopic-connectivity-on-cepstral-input question, then
run Phase 2 (`full`/`wshuf`/`ratesonly`) on `mfcc` per the Round 1 protocol.

---

## Round 3 — frequency-ordered ON/OFF follow-up (2026-09-24)

**Question:** can `mfcc`'s Round 2 win be kept without losing the frequency axis (needed for the
tonotopic STDP neighbourhood)? Three variants added after the original seven (see `PLAN.md`).
Same protocol as Round 2. **The original seven rows reproduced Round 2 digit for digit.**

**Results (new rows; `mfcc` for reference):**

| variant | neurons | cos | LDA | MLP | ±seed | R@1 | LDA-cur | MLP-cur | spike cost |
|---|---|---|---|---|---|---|---|---|---|
| `mfcc` | 80 | 0.3127 | **0.3280** | 0.3342 | 0.0026 | 0.060 | 0.3327 | 0.3346 | -0.0004 |
| `logmel_onoff` | 256 | 0.4191 | 0.3771 | **0.3262** | 0.0062 | 0.069 | 0.3679 | 0.3125 | +0.0137 |
| `cochleagram_onoff` | 256 | 0.4129 | 0.3653 | **0.3273** | 0.0002 | 0.057 | 0.3446 | 0.3232 | +0.0041 |
| `logmel_lifter` | 256 | 0.4177 | 0.3892 | 0.3334 | 0.0010 | 0.061 | 0.3612 | 0.3257 | +0.0077 |

Ranking vs `gamma` (LDA-rate): all three new variants **tie** (`cochleagram_onoff` -0.0144,
P = 0.84; `logmel_onoff` -0.0026; `logmel_lifter` +0.0095).

One-factor comparisons (LDA-rate, speaker bootstrap B = 500):

| variant | vs | factor | ΔEER | 95% CI | verdict | MLP ΔEER | Δcost |
|---|---|---|---|---|---|---|---|
| `logmel_onoff` | `logmel` | z-score + ON/OFF | -0.0233 | [-0.0504, +0.0024] | tie (P = 0.97) | -0.0390 | -0.0163 |
| `cochleagram_onoff` | `cochleagram` | z-score + ON/OFF | -0.0058 | [-0.0343, +0.0204] | tie | -0.0143 | -0.0114 |
| `logmel_lifter` | `logmel_onoff` | DCT truncation | +0.0121 | [-0.0153, +0.0359] | tie | +0.0072 | -0.0060 |
| `logmel_lifter` | `mfcc` | frequency layout | +0.0612 | [+0.0345, +0.0846] | **worse** | -0.0008 | +0.0081 |
| `logmel_onoff` | `mfcc` | DCT (both ON/OFF) | +0.0491 | [+0.0244, +0.0700] | **worse** | -0.0080 | +0.0141 |

**Reading:**
- **The readouts disagree.** On the nonlinear MLP, frequency order costs nothing: `logmel_lifter`
  ties `mfcc` exactly (-0.0008), and `logmel_onoff` / `cochleagram_onoff` are slightly better
  (-0.008 / -0.007; 2 seeds, no MLP bootstrap, so suggestive only). On linear readouts (LDA, and
  cosine by an even wider margin), `mfcc` keeps a clear +0.05–0.06 lead.
- **Likely mechanism:** the DCT decorrelates the bands and each coefficient is z-scored
  separately, so `mfcc`'s rate vector is close to whitened, which linear readouts need.
  Frequency-ordered bands are strongly correlated with their neighbours, and after rectification
  and spiking that correlation is nonlinear: an MLP can undo it, LDA cannot. Even though
  `logmel_lifter` holds the same information as `mfcc`, it is not a linear transform of it after
  ON/OFF rectification (its LDA-current is already 0.3612 vs 0.3327).
- **DCT truncation doesn't matter** (`logmel_lifter` ties `logmel_onoff` on both readouts).
- **The z-score + ON/OFF encoding is the active ingredient for the nonlinear readout.** On
  `logmel` it cuts MLP EER by 0.039 and roughly halves the spike cost.
- **Confound:** the ON/OFF band variants have 256 neurons vs `mfcc`'s 80. Some of the MLP gain
  may be capacity.

**Decision:** (proposed) `ann_backend` is a nonlinear reader, so the MLP column is the better
proxy for Phase 2. `cochleagram_onoff` is the frequency-ordered candidate: one of the two best
MLP EERs, near-zero seed variance, lowest spike cost of the ordered variants, and the same gammatone
filters as Round 1, so `R_EXC_CHANNEL` keeps its meaning. The write-up must state that this
departs from the pre-registered LDA ranking, where `mfcc` wins.

**Changed for next round:** (proposed) a paired speaker bootstrap on the final MLP scores
before committing; Phase 2 on `cochleagram_onoff` (input layer 192 → 256 neurons, which changes
the weight geometry), with `mfcc` + non-tonotopic connectivity as the alternative if the
MLP bootstrap does not hold up.

---

## Round 4 — ZCA: remove band repetition, keep frequency order (2026-09-24)

**Goal:** an encoding that matches `mfcc` and keeps frequency order. New variant
`cochleagram_zca` (ZCA across the 64 bands, `ZCA_EPS` 1e-3, then ON/OFF; all 64 filters peak on
their own band). 5 MLP seeds for `gamma`, `mfcc`, `logmel_onoff`, `cochleagram_onoff` and
`cochleagram_zca`; a paired speaker bootstrap on both readouts. Non-focus rows reproduced
Round 3 exactly. Focus rows' MLP numbers moved because they are now 5-seed means.

**Results (spike rates):**

| variant | neurons | cos | LDA | MLP (5 seeds) | ±seed | R@1 | spike cost |
|---|---|---|---|---|---|---|---|
| `mfcc` | 80 | 0.3127 | **0.3280** | 0.3302 | 0.0072 | 0.059 | -0.0055 |
| `cochleagram_onoff` | 256 | 0.4129 | 0.3653 | 0.3274 | 0.0005 | 0.056 | +0.0133 |
| `logmel_onoff` | 256 | 0.4191 | 0.3771 | 0.3270 | 0.0040 | 0.062 | +0.0166 |
| `cochleagram_zca` | 256 | **0.3068** | 0.3578 | **0.3247** | 0.0065 | 0.060 | +0.0036 |

**vs `mfcc` (bootstrap, B = 500):**

| variant | LDA ΔEER [95% CI] | verdict | MLP ΔEER [95% CI] | verdict |
|---|---|---|---|---|
| `logmel_lifter` | +0.0612 [+0.0345, +0.0846] | worse | +0.0027 [-0.0149, +0.0228] | tie |
| `logmel_onoff` | +0.0491 [+0.0244, +0.0700] | worse | -0.0027 [-0.0191, +0.0137] | tie |
| `cochleagram_onoff` | +0.0373 [+0.0108, +0.0610] | worse | -0.0008 [-0.0198, +0.0153] | tie |
| `cochleagram_zca` (goal) | +0.0297 [+0.0022, +0.0541] | worse (barely) | -0.0044 [-0.0209, +0.0105] | tie |

`cochleagram_zca` vs `cochleagram_onoff` (ZCA's own effect): LDA -0.0076, MLP -0.0036, both tie.
`logmel_onoff` vs `logmel` (z-score + ON/OFF) is now **better on the MLP** (-0.0368 [-0.0563,
-0.0191]).

**Reading:**
- **Goal verdict: PARTLY.** With a trained-network reader, `cochleagram_zca` matches `mfcc`
  (now confirmed with 5 seeds + bootstrap), and so does every frequency-ordered ON/OFF variant.
  With the linear reader it is still behind, but by the smallest margin of any ordered variant,
  and the CI only just excludes 0.
- **ZCA did what it was designed to do for the simplest reader.** On plain cosine (no training)
  `cochleagram_zca` (0.3068) is now *better* than `mfcc` (0.3127), where every other ordered
  variant was ~0.41. Removing the repetition between bands fixed the untrained comparison.
- **The remaining LDA gap is likely neuron count, not information.** LDA whitens the features
  itself, so ZCA helps it less. It also estimates a 256×256 covariance from 8000 clips against
  `mfcc`'s 80×80. The size confound flagged in Round 3 is the prime suspect. Not tested yet.
- **Lowest spike cost of any frequency-ordered variant** (+0.0036; `cochleagram_onoff` +0.0133).
- **MLP run-to-run noise is larger than 2 seeds suggested.** `mfcc` ±0.0072 over 5 seeds. The
  Round 3 "slightly better than `mfcc`" MLP margins were within that noise; they are ties.

**Decision:** (proposed) `cochleagram_zca` is the frequency-ordered encoding for Phase 2.
`ann_backend` is a trained network, and there it matches `mfcc`. Open for the write-up: the
linear-reader gap, and whether a size-matched version (fewer bands → 80 neurons) closes it.

**Changed for next round:** (proposed, user to choose) Phase 2 on `cochleagram_zca`, or first a
size-matched `cochleagram_zca` (20 bands, 80 neurons) to test the LDA gap.

---

## Round 5 — size-matched ZCA: goal met (2026-09-24)

**Goal:** an encoding that matches `mfcc` and keeps frequency order. New variant
`cochleagram_zca20`: the 64 gammatone bands pooled into 20 neighbouring groups, log, ZCA
(`ZCA_EPS` 1e-3), ON/OFF → **80 neurons, same as `mfcc`**. All 20 filters peak on their own band.
Held-out redundancy: neighbour corr -0.07, mean |corr| 0.08 (`mfcc` 0.09 / 0.10). All earlier
rows reproduced Round 4 exactly.

**Results (spike rates):**

| variant | neurons | cos | LDA | MLP (5 seeds) | ±seed | R@1 | spike cost |
|---|---|---|---|---|---|---|---|
| `mfcc` | 80 | **0.3127** | 0.3280 | **0.3302** | 0.0072 | 0.059 | -0.0055 |
| `cochleagram_zca` | 256 | 0.3068 | 0.3578 | 0.3247 | 0.0065 | 0.060 | +0.0036 |
| `cochleagram_zca20` | 80 | 0.3267 | **0.3260** | 0.3335 | 0.0031 | **0.065** | +0.0094 |

**Bootstrap (B = 500):**

| comparison | LDA ΔEER [95% CI] | verdict | MLP ΔEER [95% CI] | verdict |
|---|---|---|---|---|
| `cochleagram_zca20` vs `mfcc` (goal) | -0.0020 [-0.0255, +0.0267] | tie | +0.0039 [-0.0135, +0.0221] | tie |
| `cochleagram_zca20` vs `cochleagram_zca` (64 → 20 bands) | -0.0318 [-0.0571, -0.0027] | **better** | +0.0084 [-0.0092, +0.0279] | tie |
| `cochleagram_zca20` vs `gamma` (ranking) | -0.0537 [-0.0824, -0.0248] | **better** | -0.0165 | — |

**Reading:**
- **Goal met: FOUND.** `cochleagram_zca20` ties `mfcc` on both readers with the same neuron count,
  and keeps frequency order. It is now **first of all 12 variants on the pre-registered
  LDA ranking** (0.3260 vs `mfcc` 0.3280).
- **Round 4's LDA gap was size.** Going from 256 to 80 neurons improved LDA significantly
  (-0.0318) at no MLP cost.
- **What MFCC's advantage turned out to be (Rounds 3–5):** (1) removing the repetition between
  neighbouring bands, which ZCA does while keeping the band layout; (2) a compact 80-neuron
  representation. It was not the extra information and not the DCT truncation.
- **Caveats:** "tie" means any difference is below ~0.025 EER, not that the two are identical.
  Untrained cosine is still a bit behind `mfcc` (0.3267 vs 0.3127; no CI). Spike cost is
  slightly higher than `mfcc`'s (Δcost +0.0149 on the MLP), but the rate-level result ties.

**Decision:** (proposed) Phase 1 closed. Phase 2 encoding = `cochleagram_zca20`.

**Changed for next round:** (proposed) Phase 2 — Round 1's `full` / `wshuf` / `ratesonly`
STDP control on `cochleagram_zca20`. Needs: the tonotopic neighbourhood `R_EXC_CHANNEL = 11`
(set for 64 bands) rescaled to 20 bands (~3–4), and the ON/OFF neuron pairs placed on the band
axis. The input layer is 80 neurons vs Round 1's 192, so the weight geometry changes.

---

<!-- ─────────────────────────────────────────────────────────────────────────────
TEMPLATE for each new round — copy below and fill in.

## Round N — <one-line summary of what was tested> (date)

**Variants:** <table — one factor changed per variant>

**Results:**
| variant | full | rates-only | gap | weights-only | shuffle |
|---|---|---|---|---|---|

**Reading:**
- <what moved, what didn't, what that implies mechanistically>
- <gap vs the 0.0031 noise floor — is it real?>

**Decision:** <next round / promote / stop> — <why>

**Changed for next round:** <what and why>
────────────────────────────────────────────────────────────────────────────── -->

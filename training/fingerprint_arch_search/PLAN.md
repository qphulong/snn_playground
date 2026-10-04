# Fingerprint input-encoding search

**Started:** 2026-09-07 · **Re-planned:** 2026-09-15 (binned-rate control dropped, see below)

## The question

Which **input representation** gives the SNN the best speaker fingerprint — and does the STDP
weight channel still carry speaker identity beyond firing rates when the SNN is fed that
representation?

## Why the plan changed

Professor's direction (2026-09-15):

> Trong số các phép thử, em thử giúp tôi SNN tìm fingerprint với dữ liệu đầu vào ở miền tần số
> MFCC/GFCC/STFT xem. Do khi nhận dạng tiếng nói nếu thử trên dữ liệu thô dưới dạng time series
> thì kết quả lúc nào cũng xấu hơn dữ liệu đã qua biến đổi ở dạng tần số.

*(Try having the SNN find fingerprints from frequency-domain input — MFCC/GFCC/STFT. In speech
recognition, raw time-series input always does worse than frequency-transformed input.)*

So: **sweep the encoding first, then run STDP on the winner** with the Round 1 protocol.
The binned-rate (A)/(C) control is **dropped**; it is no longer part of this directory.

⚠️ **Framing note for the write-up.** The current input is not raw waveform: it is a 64-channel
ERB-spaced gammatone filterbank, i.e. already a frequency decomposition (a cochleagram, before
the log + DCT that would make it GFCC). The sweep therefore compares *gammatone envelopes* against
STFT / mel / cepstral features, not *time series vs frequency*. Worth stating that way to avoid
a reviewer's objection.

## Where we start

Established on the current (gammatone) encoding. Don't re-measure except as the per-round
reference run.

| what | EER | where |
|---|---|---|
| Full fingerprint (weights + rates), best epoch | **0.2221** | `DIARY.md` Round 1 |
| Rates only (input + hidden), best epoch | 0.2409 | `DIARY.md` Round 1 |
| Weights shuffled across speakers, best epoch | 0.2404 | `DIARY.md` Round 1 |
| Input rate only | 0.2440 | 2026-07-23 report |
| Weights only | 0.2795 | 2026-07-23 report |
| ECAPA alone, 5 s clips | **0.0624** | `../ecapa_film_snn/RESULTS.md` §11 |

**Round 1 result (the template for Phase 2):** full beats rates-only at 65/65 epochs, gap
+0.0212 ± 0.0007 (d = 3.98); weight-shuffled ties rates-only (+0.0011, p = 0.09). The STDP weights
carry clip speaker identity beyond clip-level firing rates — on gammatone input, single seed.

## Phases

### Phase 1 — encoding sweep

Rank input representations by how well the SNN's **input-layer spike rates** identify speakers.
Two notebooks: `encode_spikes.ipynb` (audio → spike counts, CPU) and `rate_backend.ipynb`
(speaker verification on the clip-level rate vector).

**Data:** VoxCeleb1 only, first 2 s of each utterance, 1 utterance per session. 1000 train
speakers (≤ 8 sessions) / 251 test speakers (≤ 4 sessions), disjoint.

**Input layer:** Round 1's adaptive LIF (τm 40 ms, τa 100 ms, β 1, threshold 1, 2 ms refractory),
simulated in numpy — no hidden layer, no STDP (nothing connects back into the input layer).
The numpy port matches Brian2 exactly (400/400 neurons, identical spike counts; checked
2026-09-15).

| variant | front end | channels | neurons | one factor vs |
|---|---|---|---|---|
| `gamma_phase` | Round 1's encoder exactly (sustained + onset + phase) | 64 | 192 | — |
| `gamma` | same, phase dropped — **ranking reference** | 64 | 128 | `gamma_phase`: phase |
| `cochleagram` | same gammatone filters, 25 ms / 10 ms frame energy, log | 64 | 128 | `gamma`: framing |
| `logmel` | 64 mel bands, log | 64 | 128 | `cochleagram`: filter shape |
| `stft` | STFT power pooled to 64 equal-width bands, log | 64 | 128 | `logmel`: mel warping |
| `mfcc` | 20 MFCCs, ON/OFF neuron pairs | 40 | 80 | `logmel`: DCT + ON/OFF |
| `gfcc` | 20 GFCCs (cube-root), ON/OFF neuron pairs | 40 | 80 | `cochleagram`: cube root + DCT + ON/OFF |
| `logmel_onoff` | 64 log-mel bands, z-scored, ON/OFF pairs | 128 | 256 | `logmel`: z-score + ON/OFF |
| `cochleagram_onoff` | 64 log cochleagram bands, z-scored, ON/OFF pairs | 128 | 256 | `cochleagram`: z-score + ON/OFF |
| `logmel_lifter` | 20 MFCCs inverse-DCT'd to 64 mel bands, z-scored, ON/OFF | 128 | 256 | `logmel_onoff`: DCT truncation; vs `mfcc`: frequency layout only |

The last three rows (added 2026-09-23, after Round 2) are frequency-ordered and test whether
`mfcc`'s win comes from its encoding (z-score + ON/OFF) or from the DCT. If `logmel_lifter` or
`logmel_onoff` ties `mfcc`, Phase 2 can keep the tonotopic STDP neighbourhood unchanged.
Confound: they have 256 neurons vs `mfcc`'s 80.

| variant | front end | channels | neurons | one factor vs |
|---|---|---|---|---|
| `cochleagram_zca` | 64 log cochleagram bands, ZCA-whitened across bands (`ZCA_EPS` 1e-3), ON/OFF | 128 | 256 | `cochleagram_onoff`: ZCA instead of per-band z-score |
| `cochleagram_zca20` | the 64 gammatone bands pooled into 20 neighbouring groups, log, ZCA, ON/OFF | 40 | 80 | `cochleagram_zca`: 64 → 20 bands (same size as `mfcc`) — Round 5 |

Round 4 (set up 2026-09-24). **Goal: an encoding that matches `mfcc` and keeps frequency order.**
Round 3 showed MFCC's edge comes from removing the repetition between neighbouring bands, not
from extra information. ZCA removes that repetition while each output stays on its own band
(held-out check: all 64 filters peak on their own band; mean |corr| between channels 0.07 vs
`mfcc` 0.10 and `cochleagram_onoff` 0.51). `rate_backend.ipynb` now bootstraps both readouts,
gives 5 MLP seeds to `gamma`, `mfcc`, `logmel_onoff`, `cochleagram_onoff` and `cochleagram_zca`,
and prints a one-line verdict on `cochleagram_zca` vs `mfcc`.

Round 5 (set up 2026-09-24): Round 4 was PARTLY — `cochleagram_zca` tied `mfcc` on the MLP but
was slightly worse on LDA; suspected cause is 256 vs 80 neurons. `cochleagram_zca20` has exactly
80 neurons (held-out check: 20/20 filters on their own band; neighbour corr -0.07, mean |corr|
0.08, vs `mfcc` 0.09 / 0.10). Added to `FOCUS` (5 MLP seeds); a verdict is printed for both
ZCA candidates.

**Decisions taken (2026-09-15):**

1. **Readout = clip-level rate vector only** (one number per input neuron), matching Round 1's
   `input_activity`. No binned sequences.
2. **Sustained + onset for every variant**; `gamma_phase` kept as a reference row to measure
   what dropping phase costs.
3. **MFCC/GFCC: 20 coefficients, ON/OFF pairs** after standardising with training-clip
   statistics → 40 channels.
4. **Rate matching:** each frame variant's sustained and onset gains are calibrated so its mean
   firing rate per neuron type equals `gamma_phase`'s. Variants differ in spike pattern, not
   firing level.

**Reported per variant** (`rate_backend.ipynb`):

| metric | why |
|---|---|
| EER on spike rates: cosine, LDA, MLP (2 seeds) | **the ranking metric** (LDA-rate with speaker bootstrap vs `gamma`) |
| EER on mean input current, same neurons | the no-spike control |
| spike cost = MLP rate − MLP current | how much spiking loses for that encoding |

**Still open for Phase 2:** cepstral features have no frequency ordering, so the tonotopic STDP
neighbourhood (`R_EXC_CHANNEL = 11`) has no meaning on `mfcc`/`gfcc`. If a cepstral variant wins
Phase 1, decide then whether to use it with non-tonotopic connectivity (a separate factor).

### Phase 2 — STDP on the winning encoding

Replicate Round 1 exactly on the Phase 1 winner (plus `gamma` as reference if the winner changes
the network):

| config | weight channels | rates |
|---|---|---|
| `full` | own | own |
| `wshuf` | another speaker's (fixed, speaker-disjoint) | own |
| `ratesonly` | neutral fill | own |

Headline: **full EER** (does the new encoding give a better fingerprint?) and **gap =
rates-only − full** (does the weight result survive the encoding change?).

### Phase 3 — ECAPA fusion (unchanged, optional)

Best fingerprint + existing ECAPA checkpoint, real vs shuffled fingerprint, 2D CNN weight
encoder.

## Rules

- **One factor per variant.** If a variant needs two changes (e.g. MFCC *and* non-tonotopic
  connectivity), it is two variants.
- **Re-run the reference every round** (`gamma` in Phase 1, the champion after) — it is the
  run-to-run noise floor.
- **Shuffle control on every STDP run.**
- **Two seeds** for any comparison that goes into the paper; one seed is for screening.
- **Rank on epoch-wise means over the plateau, not best epoch** — best epoch is selected on the
  test set.
- **~40 epochs**, not 80: all Round 1 runs overfit after ~e35.
- **Never retrain ECAPA** on this data; use the existing checkpoint.
- **Same eval protocol for everything:** VoxCeleb2 train / VoxCeleb1 eval, disjoint speakers, one
  fingerprint per session, session-free retrieval EER.

## Risk to keep in view

**The best encoding for input rates may not be the best for STDP.** Phase 1 ranks on input-rate
EER because it is cheap; the weight channel's gap could be largest on a different encoding. If
the top two Phase 1 variants are within the noise floor of each other, take both into Phase 2.

## Open

- Corpus scale for Phase 1: full VoxCeleb2 (comparable to Round 1) or a subset (cheaper; then
  `gamma` must be re-run on the same subset).
- Whether the sweep champion config (`r_exc=5`) or the Round 1 fingerprints' `R_EXC_CHANNEL=11`
  is the baseline network — they differ (see `DIARY.md` review flags).

## Files

| file | what |
|---|---|
| `PLAN.md` | this file |
| `DIARY.md` | one entry per round: what was tried, what came back, what it meant |
| `encode_spikes.ipynb` | Phase 1, step 1: VoxCeleb1 2 s clips → input-layer spike counts per encoding variant (CPU) |
| `rate_backend.ipynb` | Phase 1, step 2: speaker verification on the clip-level rate vectors; prints the two tables to paste back |

The Round 1 backend notebook (`ann-backend-triplet-fingerprints.ipynb`) was deleted on
2026-09-15; its results are recorded in `DIARY.md`.

## Background

- `DIARY.md` Round 1 — the weight-channel shuffle control this plan's Phase 2 repeats
- `../fingerprint_sweep/DIARY.md` — the closed hyperparameter loop and its noise floor
- `../ecapa_film_snn/RESULTS.md` §11 — the 0.0624 ECAPA baseline
- `../../all_reports/20260723.pdf` — the five-way channel ablation

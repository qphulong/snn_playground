# Diary — choosing the two SNN versions for the full-scale run

Goal (user, 2026-10-08): from the two SNN families — **A** the old tonotopic network on the
gammatone encoder, **B** the same network on `cochleagram_zca20` — pick the best version of each
(heuristically) to extract fingerprints at full scale (VoxCeleb2 train + VoxCeleb1 eval), with
audio augmentation, for an ANN backend that will get an attention mechanism.

Entries are written before the next step is taken.

---

## Entry 0 — setup and the pre-registered selection rule (2026-10-08, before any result)

**What changed in this directory.** The old contents (a 30-clip heatmap analysis of the Round 1
network) moved to `legacy/`. The directory is now a self-contained toolkit:

| file | role |
|---|---|
| `snnfp/network.py` | the network as a numba kernel, every knob a parameter |
| `snnfp/encoders.py` | gammatone (family A) and zca20 (family B) encoders, any clip length |
| `snnfp/audio.py` | ffmpeg decode + waveform augmentation (noise, babble, reverb) |
| `snnfp/extract.py` | clip -> fingerprint (weight image, rates, per-50 ms spike frames) |
| `snnfp/variants.py` | every version screened, and the two final picks |
| `validate_brian2.py` | numba vs Brian2 on identical input |
| `screen.py` | feature cache + run versions on the local split |
| `evaluate.py` | readers, controls, session convergence, robustness, health |

**Numba port = Brian2, exactly.** With the hidden noise off (the only random part), on the same
2 s clip, the three anchor versions give identical input and hidden spike counts and weights
equal to 1e-15 (`results/validate_brian2.json`). Brian2's per-step order is reproduced:
state update -> thresholds -> all on_pre -> all on_post -> resets -> normalisation. The
per-synapse traces collapse to per-neuron traces because every STDP amplitude is
`constant x topo_ij`. Speed: 170-775x faster than Brian2 (A_champ: 0.04 s vs 29 s for 2 s of
audio x 2 epochs). This is what makes full scale affordable — both earlier diaries said the
scale-up needed this port.

**Local split** (`results/split.json`, VoxCeleb1 dev on disk, seed 1234, speaker-disjoint):
- train: 600 speakers x up to 6 sessions x 1 utterance = 3600 clips (the full-scale protocol)
- test: 200 speakers x 4 sessions x 2 utterances = 1600 clips, + 800 augmented copies
  (first utterance of each test session, one random corruption: white/pink noise 0-15 dB,
  babble 13-20 dB, synthetic reverb RT60 0.2-0.8 s, or reverb + noise)
- whole clips (VoxCeleb1 clips here are <= ~5 s), not the 2 s crops of the zca20 sweep.

**Anchors** (the three existing lineages):
- `A_r1ref` — Round 1 network (be_ann_w_fingerprints/prepare_fingerprints.ipynb): 192 inputs with
  phase, R = 11, wrap, reset per epoch, 8 epochs, weights averaged from epoch 4. The network
  behind the paper's +0.021 weight result.
- `A_champ` — fingerprint_sweep champion: 128 inputs (no phase), sust gain 1.0, R = 5, wrap,
  tuned dynamics, continuous state, 2 epochs, end weights.
- `B_r5` — cochleagram_zca20 Round 4b pick: 80 inputs, 80 hidden, R = 5, no wrap, Round 1
  dynamics, hidden drive rate-matched to 5 Hz.

**Pre-registered selection rule** (per family):
1. Health gate: dead hidden units (silent on > 90% of clips) <= 10%, mean hidden rate 1-20 Hz.
2. Primary score: `full` EER under the lda reader (the fingerprint as the backend will see it).
   Noise floor = the larger of (a) the half-sample SD and (b) |replicate - original| for the
   anchor replicate runs. "Tie" = within 2 x floor.
3. Among ties, prefer in this order: (a) the weights contribute (`rates - full > 0`, lower
   weights-only EER) — the paper's claim needs the weights to matter; (b) robustness (EER with
   augmented queries); (c) session convergence (same-session fingerprints closer than other
   speakers'); (d) lower cost per clip.
4. Confirm the top candidates of each family with the trained MLP reader (3 seeds). The pick
   must not be worse than the runner-up by more than the floor there.

Known limits of this screen, stated up front:
- Small scale (600 training speakers). Both earlier diaries found that the weight effect seen at
  full scale (+0.021) is NOT visible at this size, so the `rates - full` gap here is expected to
  be ~0 for every version; the weights-only EER is the more informative weight signal.
- The lda / mlp readers read one clip-level vector. The full-scale backend will read the
  per-50 ms frames with attention; this screen does not test that reader.

---

## Entry 1 — screen results and the two picks (2026-10-08)

25 runs (22 versions + 2 replicates + the picks' combinations) on the local split, scored
with the lda reader; the finalists also with the MLP reader and the attention frame reader
(3 seeds each). Full table: `python evaluate.py --table`.

**Noise.** Replicates: A_champ 0.3488 / 0.3490, B_r5 0.3265 / 0.3280 -> run-to-run noise
<= 0.0015. Half-sample SD ~0.004. Paired SD (same test clips) 0.0015-0.0038 -> paired
differences of >= ~0.006 (2 paired SD) are taken as real.

### Family A (gammatone, lda `full` EER; paired diff vs A_champ)

| version | full | paired Δ | weights-only | augQ | sessA | s/clip |
|---|---|---|---|---|---|---|
| A_champ (anchor) | 0.3488 | — | 0.3710 | 0.3775 | 0.935 | 0.30 |
| A_nexc | 0.3417 | -0.0071 ± 0.0031 | 0.3688 | 0.3752 | 0.945 | 0.37 |
| A_nowrap | 0.3422 | -0.0065 ± 0.0027 | 0.3746 | 0.3750 | 0.928 | 0.35 |
| A_snap | 0.3415 | -0.0073 ± 0.0020 | 0.3592 | 0.3760 | 0.941 | 0.36 |
| A_e4 | 0.3412 | (vs nexc -0.0004) | 0.3688 | 0.3773 | 0.938 | 0.73 |
| A_nexc_nowrap | 0.3402 | -0.0086 ± 0.0026 | 0.3692 | 0.3769 | 0.946 | 0.45 |
| **A_nexc_snap** | **0.3363** | **-0.0125 ± 0.0032** | **0.3554** | **0.3707** | **0.952** | 0.25 |
| A_r3 / A_r8 / A_r11 | 0.345 / 0.352 / 0.358 | | | | | |
| A_r1ref / A_r1ref_r5 | 0.354 / 0.361 | | | | 0.867 | 1.6 / 0.8 |

- Two independent improvements on the champion: lower resting threshold + larger excitatory
  budget (`nexc`, the sweep's promotion pick), and reading the weights as the mean over the
  final epoch (`snap`, a free readout change that mainly sharpens the weights). They stack:
  A_nexc_snap beats A_nexc by -0.0054 ± 0.0021 and A_snap by -0.0052 ± 0.0027.
- Radius 5 is right for gammatone too (3 slightly worse in weights, 8/11 clearly worse).
- Dropping the wrap adds ~nothing on top of nexc (-0.0015 ± 0.0022) and costs more.
- The Round 1 network (A_r1ref) is worse at this scale, 5x slower, 3% dead hidden units.

### Family B (zca20)

| version | full | paired Δ vs B_r5 | weights-only | input | augQ | sessA |
|---|---|---|---|---|---|---|
| B_r5 (anchor) | 0.3265 | — | 0.3661 | 0.2954 | 0.3979 | 0.983 |
| B_r3 / B_r7 / B_r10 | 0.332 / 0.331 / 0.330 | +0.005 / +0.005 / — | | | | |
| B_r5_e4 | 0.3323 | | 0.3696 | | 0.4023 | |
| B_r5_dyn | 0.3298 | +0.0033 ± 0.0030 | 0.3479 | 0.3044 | 0.3877 | 0.988 |
| B_r5_dyn_snap | 0.3275 | +0.0010 ± 0.0028 | 0.3490 | 0.3044 | 0.3894 | 0.986 |
| **B_r5_h40** | **0.3229** | -0.0035 ± 0.0021 | 0.3682 | 0.2954 | 0.3915 | 0.983 |

- The input spikes alone (0.295) beat every network output (>= 0.323) under lda: for zca20
  the network does not add identity on top of its input at this scale (as Round 4 found).

### Trained readers on the finalists (3 seeds; EER)

| version | MLP full | MLP weights | MLP rates | MLP input | attn frames | attn frames+weights |
|---|---|---|---|---|---|---|
| **A_nexc_snap** | **0.259** | **0.267** | 0.307 | 0.291 | 0.236 | 0.234 |
| A_nexc_nowrap | 0.270 | 0.280 | 0.310 | 0.291 | 0.234 | 0.235 |
| B_r5 | 0.265 | 0.275 | 0.240 | 0.240 | 0.225 | 0.229 |
| B_r5_dyn_snap | 0.263 | 0.266 | 0.245 | 0.239 | 0.229 | 0.237 |
| **B_r5_h40** | **0.262** | 0.273 | 0.242 | 0.240 | **0.221** | **0.224** |

Seed SDs 0.001-0.006.

### Decision

- **A_final = A_nexc_snap.** Best on the primary score by a real margin, best on every
  secondary metric, cheapest gammatone version, and confirmed by the MLP reader (beats the
  runner-up by 0.011). Its weights carry identity the rates do not: MLP weights-only 0.267 vs
  rates 0.307 vs input spikes 0.291 — the clearest weight signal in this project at small
  scale.
- **B_final = B_r5_h40.** **Deviation from the pre-registered rule, stated:** under lda,
  B_r5 / B_r5_h40 / B_r5_dyn_snap tie, and tie-break (a) (weights matter) favoured
  B_r5_dyn_snap. But the trained readers separate them: under the attention frame reader —
  the reader the full-scale backend will be — B_r5_h40 beats B_r5_dyn_snap by 0.008 (frames)
  / 0.013 (frames+weights), several seed SDs, and it is also best under the MLP. B_r5_dyn_snap's
  weight advantage does not survive a trained reader in a useful way (its weights-only 0.266 is
  still worse than its own input 0.239). Rule step 4 (pick not worse than the runner-up on the
  trained reader) is what decides here. Half the hidden cells also halves the network cost.
- For zca20 adding the weight image to the attention reader slightly hurts (0.221 -> 0.224);
  for gammatone it is neutral (0.236 -> 0.234). The weights are kept in the output anyway.

### Full-scale cost (local smoke test, vox1 dev_07, 80 utterances x 2, 4 workers)

After moving reverb to FFT convolution and skipping unused gammatone feature types (features
unchanged, checked against the cache to f16 rounding): A_final 1.04 s, B_final ~0.9 s per
fingerprint per worker, with ffmpeg decode, augmentation and features included (the screen's
0.25-0.4 s/clip used cached features). Encoder, not the SNN, is now most of the cost.
VoxCeleb2 clips are longer (capped at 8 s) -> expect ~1.5 s/fp/worker on Kaggle, i.e.
~145k utterances x 2 (clean + 1 augmented) ≈ 30 h per version on 4 CPUs -> split over
several parallel sessions with `PART`.

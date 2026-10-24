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

## Entry 2 — attention backend on the k=8 extraction (2026-10-14/15)

Data: Kaggle dataset `qphulong/vox1and2-fingerprints-tripletstdp` (version of 2026-10-10;
superseded on 2026-10-16, see Entry 3): vox2 <= 8 clips per session, each clean + 1 augmented
copy (781,009 x 2 rows, 6,112 speakers; first written as 780,009, corrected 2026-10-24); vox1 <= 8 per session, clean (116,855 rows, 1,251
speakers, 22,496 sessions). Backend `ann_backend.py` (tokens = hidden neurons: incoming weights +
rates of the inputs behind them + own rate; 4-layer transformer, attentive stats pooling,
AAM-softmax). Eval every epoch on vox1 over all pairs, same-session pairs excluded. One seed.
Notebook `qphulong/ann-backend-triplet-fingerprints`. Write-up: `all_reports/20261014.tex`.

| ver | family | setting | best (ep) | final | mean ep 11-39 | rank-1 final |
|---|---|---|---|---|---|---|
| v41 | A | full | 0.176 (22) | 0.181 | 0.180 | 0.345 |
| v43 | A | shuffled weights | 0.192 (21) | 0.198 | 0.196 | 0.309 |
| v42 | B | full | 0.174 (33) | 0.176 | 0.176 | 0.368 |
| v44 | B | shuffled weights | 0.186 (17) | 0.190 | 0.189 | 0.344 |
| v45 | B | clean only, 80 ep (= v42 updates) | 0.178 (11) | 0.1835 | 0.182 | 0.362 |

- Weight effect (shuffled - full, mean of epochs): A +0.016, B +0.013, worse at every epoch.
- Augmented copies help B a little (v45 - v42 ≈ +0.006 at matched updates), mostly by delaying
  overfitting. Decision (user): no spike-frame reader (focus is the weights); next = all vox2
  clips, clean, B only.

## Entry 3 — all-clips extraction for B and the four-way feature control (2026-10-15/16)

### Extraction

`B_final` only, vox2 ALL clips clean (`--per-session 0`, no augmentation), vox1 unchanged
(k = 8, picks identical to the local `datasets/vox1/dev_0N` = same test set as Entry 2). Same
38-session / 8-account split (`kernels/schedule_allclips_B.json`). Result: vox2 **1,751,218**
rows / 6,112 speakers (2.2x the clean rows of Entry 2), vox1 116,855 / 1,251. All 38 files
pass `verify_outputs.py`, calibration identical to the k=8 run; uploaded as the new version of
the dataset (38 files only — the A and k=8 files are in its older versions); names + byte sizes
match the local copies, dev_07 md5 identical.

Six of 43 pushes hung silently (no log, no output): shards 21/26 never started, vox1 dev_02-04
stuck; reruns `schedule_rerun{,2,3}_B.json`. Shard 26 hung three times until the setup cell was
changed to print `session started` first and run `pip install gammatone` under `timeout 300`
with a git fallback (`build_kaggle_notebook.py`); it then ran first time (qphulong v64). The ANN
notebook got the same first-line print (`build_ann_notebook.py`).

### Backend runs (v47-v50; B, 40 epochs, all other settings = v42)

New flag `--features {all, weights, rates}`: tokens keep all 89 columns, only the 44 weight
columns, or only the 44 input-rate columns + the hidden rate (wiring `in_idx` and band/slot
embeddings unchanged). Smoke v46: load 37-52 s, 22-23 ms/step (6,840 steps/epoch, ~2.7 min
with eval), peak RAM 8.8 GB.

| ver | tokens | best (ep) | final | mean ep 11-39 | rank-1 final | train acc final |
|---|---|---|---|---|---|---|
| v47 | weights + rates | 0.1868 (4) | 0.1905 | **0.1897** | **0.353** | 0.766 |
| v48 | rates + shuffled weights | 0.1978 (5) | 0.2051 | 0.2039 | 0.330 | 0.747 |
| v49 | rates only | 0.1976 (4) | 0.2053 | 0.2039 | 0.330 | 0.745 |
| v50 | weights only | 0.2118 (10) | 0.2164 | 0.2155 | 0.246 | 0.623 |

Paired by epoch vs v47 (epoch-to-epoch SD of v47 ≈ 0.002):
v48 +0.0142 (40/40 worse, range +0.007..+0.016), v49 +0.0142 (40/40, +0.006..+0.016),
v50 +0.0258 (40/40, +0.023..+0.031). v48 - v49: +0.0000, v48 worse at 17/40 epochs.

- **Shuffled weights = no weights.** v48 and v49 are indistinguishable, so mismatched weights
  are ignored rather than distracting: the shuffle control measures exactly the weights'
  contribution (resolves the limitation stated in the 2026-10-14 report).
- **Weights alone carry identity**: 0.216 with no rates at all (chance 0.5), close to rates
  alone (0.204). Strongest direct evidence so far that the STDP weights encode the speaker.
- **Complementary**: weights add -0.014 to rates, rates add -0.026 to weights, at every epoch.
  Rates are the stronger single source (rank-1 0.330 vs 0.246).
- One seed per run; EER over all vox1 pairs, not the official trial lists.

### All clips is worse than <= 8 per session

v47 (0.190) is worse than v45 (0.182, clean k=8) and v42 (0.176, k=8 + aug). At matched
training samples seen (3M / 10M / 30M / 60M): v45 0.184 / 0.181 / 0.181 / 0.183, v47 0.191 /
0.189 / 0.188 / 0.190 — worse from the start, not overtraining. Train accuracy is higher (0.77
vs 0.73), vox1 worse.

Imbalance measured on vox2 shard 31 (112 speakers, 2,389 sessions, 25,868 clips): clips per
session median 5, max 284; sessions with > 8 clips are 33% of sessions but 80% of clips.
Speaker imbalance grows moderately (max/min clips per speaker 20x -> 43x; top 10% of speakers
hold 28% -> 35% of rows). Within-speaker session concentration grows a lot (biggest session's
share of its speaker's rows: median 10% -> 24%, 90th pct 24% -> 44%).

Hypothesis (untested): the backend learns session/channel cues of the large sessions, which do
not transfer to vox1's cross-session pairs. Proposed test: cap at <= 8 clips per session,
resampled each epoch (optionally + speaker-balanced sampling as a second arm); then repeat the
rates-only / weights-only controls on whichever data setup is best.

## 2026-10-17 — Reader diagnostics and train-time weight regularisation (negative)

Question: does the attention backend read all the identity in the B weights? Local CPU
diagnostics on a subset (vox2 shards 02/05/10/31, 174k rows, 712 spk -> vox1 dev_01+dev_07,
22,948 rows, 251 spk), weights only, single seed:

- Linear: LDA weights 0.241, rates 0.218, rates + top-50 weight PCs 0.213; rates explain 65%
  of weight variance linearly, and the residual is useless -> the weights' extra identity is
  nonlinear. Per-clip weight scale is not a nuisance.
- Nonlinear readers (6 epochs): 1-D conv along bands 0.239 (≈ LDA); flat MLP 0.2295 at ep 0,
  then overfits to 0.2705 (train acc 0.88); attention (= v50 reader) 0.2320 final;
  attention + train-time weight noise (0.1 x raw weight sd) + 15% hidden-neuron weight drop
  0.2265 final (train acc 0.673).

The subset gain motivated `--w-noise` / `--neuron-drop` in ann_backend.py (train only, weights
only, torch RNG so batch order matches the earlier runs). Full data, all-clips B, 40 epochs,
wn 0.1, nd 0.15 (smoke v51 OK: 22 ms/step, peak RAM 7.8 GB):

| ver | tokens | best (ep) | final | mean ep 11-39 | rank-1 final | train acc final | paired vs unreg |
|---|---|---|---|---|---|---|---|
| v52 | weights + rates | 0.1864 (11) | 0.1943 | 0.1925 | 0.349 | 0.763 | vs v47 +0.0019, worse 32/40 |
| v53 | rates + shuffled weights | 0.1962 (9) | 0.2056 | 0.2032 | 0.329 | 0.749 | vs v48 -0.0013, worse 10/40 |
| v54 | weights only | 0.2144 (10) | 0.2212 | 0.2189 | 0.238 | 0.607 | vs v50 +0.0027, worse 37/40 |

- **No gain on full data.** Weights only (the setting where the subset gained -0.0055) is
  +0.0027 worse at 37/40 epochs; full fingerprint +0.0019. The subset gain did not transfer
  (one seed, 4 of 31 shards); with all data the plain reader overfits less and the noise mainly
  lowers train accuracy (0.61 vs 0.62 v50; 0.67 subset).
- Curves still drift upward after ep ~10, so the regulariser did not fix the late degradation.
- Weights' contribution is unchanged: v52 - v53 = -0.0104 (40/40 better), vs v47 - v48 -0.0142.
- Conclusion: the shortfall is not reader looseness/overfitting of this kind. Direction
  closed; the flags stay in ann_backend.py, default off.

## 2026-10-17/18 — Neural-graph (GNN) reader (negative)

Idea (user): the final weights are a snapshot of the clip's STDP history; read them with a
network built for weight spaces. Over-time weight snapshots were tried earlier and matched rates,
so not repeated. Chosen: neural-graph reader after Kofinas et al., ICLR 2024
(arXiv 2403.12143; related: Zhou et al. NeurIPS 2023 NFNs, Navon et al. 2023 DWSNets).

`ann_backend.py --model graph` (GraphNet, default stays `attn`): nodes = 80 input + 40 hidden
neurons, edges = the 1,520 real synapses carrying their weight (+ type / band-offset embedding).
Per layer (4): edge update from (edge, its input node, its hidden node), mean messages into both
end nodes, self-attention over all 120 nodes; attentive stats pooling over all nodes. Unlike
AttnNet each input neuron is its own node and sees all its outgoing weights. 1.67M params.
--features / --shuffle-weights behave as in AttnNet (checked: rates-only ignores w, weights-only
ignores rates). Gather / mean-scatter are matmuls with fixed 0/1 wiring matrices (equal to the
index version to 6e-7).

Speed (T4, batch 256): v55 251 ms/step with index gather/index_add, v57 221 ms/step with matmuls
(vs 22 ms for AttnNet) -> ~26 min/epoch, so 20 epochs (40 would exceed the 12 h limit). Smoke
EER after 2 x 40k rows: 0.268 both. Peak RAM 7.8 GB.

All-clips B, 20 epochs (cosine over 20, so not schedule-matched to the 40-epoch attn runs):

| ver | reader | tokens | best (ep) | final | rank-1 final | train acc final |
|---|---|---|---|---|---|---|
| v58 | graph | weights + rates | 0.1883 (4) | 0.2131 | 0.323 | 0.810 |
| v59 | graph | rates + shuffled weights | 0.1993 (4) | 0.2327 | 0.296 | 0.788 |
| v47 | attn | weights + rates | 0.1868 (4) | 0.1905 | 0.353 | 0.766 |
| v48 | attn | rates + shuffled weights | 0.1978 (5) | 0.2051 | 0.330 | 0.747 |

- **Best equals attn**: 0.1883 vs 0.1868 (full), 0.1993 vs 0.1978 (shuffled).
- **Weight contribution unchanged**: at the best epoch real - shuffled = -0.011 for both readers.
  Paired by epoch v58 - v59 = -0.0155 (20/20 better) vs attn -0.0126 over its first 20 epochs,
  but the extra gap comes from v59 overfitting faster, not from the weights being read better.
- **Overfits hard after ep 4**: train acc rises to 0.81 (highest of all runs) while vox1 EER climbs
  0.188 -> 0.213. More capacity goes into memorising training speakers/sessions.
- Three readers (attn, attn + weight noise/neuron drop, graph) peak at ~0.187 with the same
  ~0.011 weight gain. Reading is not the bottleneck; most likely the speaker information kept in
  the fingerprint (it converges per session by design, so session cues dominate what readers can
  memorise). Raw-audio ECAPA on the same vox2 speakers reaches ~0.06, so the number of training
  speakers is not the limit by itself. Proposed check: speaker-count scaling (25/50/100% of vox2
  speakers) with the attn reader. Reader search closed.

## 2026-10-18 — Speaker-count scaling (attention reader)

Question: is the ~0.187 plateau shared by all readers set by the number of training speakers or
by what the fingerprint holds? `ann_backend.py --speaker-frac F` trains on a nested random
fraction of the vox2 speakers (one seeded speaker order, own RNG stream; all their rows kept);
vox1 eval unchanged. `build_ann_notebook.py --runs` runs several configurations one after the
other in one Kaggle session. All-clips B, attn reader, 40 epochs, otherwise v47 settings.
v60 = 25% then 100%, v61 = 50% then 75% (~2.4 h each, run in parallel).

| speakers | train rows | best (ep) | final | mean ep 11-39 | rank-1 final | train acc final |
|---|---|---|---|---|---|---|
| 25% (1,528) | 450,125 | 0.2011 (2) | 0.2314 | 0.2249 | 0.287 | 0.911 |
| 50% (3,056) | | 0.1963 (4) | 0.2103 | 0.2069 | 0.322 | 0.839 |
| 75% (4,584) | | 0.1886 (4) | 0.1981 | 0.1957 | 0.343 | 0.795 |
| 100% (6,112) | 1,751,218 | 0.1868 (4) | 0.1905 | 0.1897 | 0.353 | 0.766 |

- **100% rerun = v47 exactly** at every epoch: the code changes since v47 (fit_norm refactor,
  GraphNet, --speaker-frac, multi-run builder) leave the default path unchanged, and runs are
  deterministic. Consequence: seed variance is still unmeasured.
- **Best EER flattens**: -0.0143 over 4x speakers; the last step (75 -> 100%, 0.42 doublings)
  -0.0018 ≈ 0.004 per doubling. Extrapolated, more speakers would not approach ECAPA (~0.06).
- **Mean EER still falls** (0.225 -> 0.190; last step ≈ 0.015 per doubling): more speakers
  mainly slow the post-peak memorisation (train acc 0.91 -> 0.77, best epoch 2 -> 4), not the ceiling.
- vox2 is already fully used, so more speakers are not available anyway.
- Conclusion with the reader results (attn, attn + reg, graph all ~0.187, weights +0.011 each):
  the limit is mainly the speaker information in the fingerprint; training-speaker count is a
  secondary factor. Next gains need the SNN side (what STDP stores: less session, more voice).

## 2026-10-23 — lab_01 opened

Code copied from `training/tonotopic_plasticity_bound_fingerprint_analysis/` at commit 3b00b6b
(that directory stays as the archive; `legacy/` and the obsolete `fullscale_kaggle.ipynb` were not
copied, nor the local `cache/` and `runs/`). All entries above were written there.
Goal of this lab: lower the EER by changing the STDP network, since the reader and the amount of
training data are not the limit (entries above). Already known, so not to be re-screened:
wiring radius beyond 5 does not help B (local screen r3 / r5 / r7 / r10: 0.332 / 0.331 / 0.331 / 0.330).

## 2026-10-23 — Experiment 1: is there an optimal firing rate? (yes: ~14-20 Hz hidden, >=10-20 Hz input)

**Question (user).** B_final's hidden layer was calibrated to 5 Hz (inherited from the zca20 sweep,
where it only served to keep variants comparable; never tuned). Too few spikes might carry too
little information, too many might saturate -> is there an optimal rate per layer?

**Setup.** Local screen of Entry 0/1 (600 train / 200 test VoxCeleb1 speakers, 6000 clips incl.
aug copies, same split and cache), B_final with only the rates changed; readers lda + mlp (3 seeds) +
attn (3 seeds) via `evaluate.py --mlp --attn`. Run on Kaggle CPU (`build_screen_notebook.py`,
notebook `fp-rate-screen` on qphulong + phlongquan, cache = public dataset
`qphulong/fp-screen-zca20-cache`) plus locally; version map `results/logs/exp1_sessions.txt`.
Kaggle and local agree (B_hz5: lda identical, mlp 0.2612 vs 0.2615); B_hz5 reproduces the
archive's B_final to every digit. Knobs: hidden rate = `rate_match` (exc_scale; NB it also scales
the weight budget cap_exc) or `rate_via="vth_rest"` (threshold at fixed exc_scale 2.605);
input rate = `in_hz` (one multiplier `in_gain` on both encoder gains). Noise floor (replicate
seeds): 0.002-0.004 on mlp EERs.

**Results** (EER; mlpF = full fingerprint, mlpW = weights only, mlpIn = input rates only):

| run | in Hz | hid Hz | mlpF | mlpW | mlpIn | ldaF | ldaW |
|---|---|---|---|---|---|---|---|
| B_hz1 | 5.3 | 1.3 | 0.276 | 0.351 | 0.237 | 0.338 | 0.418 |
| B_hz2 | 5.3 | 2.4 | 0.279 | 0.311 | 0.240 | 0.334 | 0.400 |
| B_hz3 | 5.3 | 3.4 | 0.272 | 0.290 | 0.240 | 0.330 | 0.386 |
| **B_hz5 = B_final** | 5.3 | 5.4 | 0.262 | 0.273 | 0.240 | 0.323 | 0.368 |
| B_hz7 | 5.3 | 7.4 | 0.252 | 0.259 | 0.237 | 0.324 | 0.362 |
| B_hz10 | 5.3 | 10.3 | 0.248 | 0.248 | 0.237 | 0.318 | 0.360 |
| B_hz14 (rep1) | 5.3 | 14.3 | 0.242 (0.245) | 0.243 (0.245) | 0.237 | 0.320 | 0.354 |
| B_hz17 | 5.3 | 17.3 | 0.243 | 0.244 | 0.237 | 0.320 | 0.351 |
| B_hz20 (rep1) | 5.3 | 20.3 | 0.245 (0.241) | 0.241 (0.245) | 0.237 | 0.313 | 0.349 |
| B_hz24 | 5.3 | 24.3 | 0.249 | 0.252 | 0.240 | 0.319 | 0.357 |
| B_hz28 | 5.3 | 28.3 | 0.260 | 0.265 | 0.237 | 0.324 | 0.373 |
| B_hz40 (max reachable) | 5.3 | 31.3 | 0.271 | 0.308 | 0.237 | 0.338 | 0.418 |
| B_hz14_in2.5 | 2.6 | 14.4 | 0.267 | 0.289 | 0.245 | 0.331 | 0.385 |
| B_hz14_in10 | 10.2 | 14.3 | 0.239 | 0.240 | 0.239 | 0.312 | 0.340 |
| B_hz14_in20 (rep1) | 20.3 | 14.3 | 0.238 (0.238) | 0.239 (0.239) | 0.237 | 0.310 | 0.335 |
| B_hz14_in30 | 30.6 | 14.4 | 0.239 | 0.238 | 0.237 | 0.310 | 0.338 |
| B_hz14_in40 | 40.6 | 14.4 | 0.238 | 0.238 | 0.237 | 0.313 | 0.336 |
| B_hz10_in20 | 20.3 | 10.3 | 0.241 | 0.243 | 0.237 | 0.313 | 0.344 |
| **B_hz20_in20** | 20.3 | 20.4 | **0.234** | **0.234** | 0.237 | **0.306** | **0.332** |
| controls: B_hz5_lrx2.8 (5 Hz, all STDP rates x2.8) | 5.3 | 5.3 | 0.268 | 0.275 | 0.237 | 0.322 | 0.367 |
| B_hz14_lrx0.36 (14 Hz, STDP rates /2.8) | 5.3 | 14.3 | 0.245 | 0.250 | 0.240 | 0.318 | 0.358 |
| B_hz14_vth (14 Hz via threshold, 5 Hz budget) | 5.3 | 14.2 | 0.239 | 0.240 | 0.237 | 0.317 | 0.344 |
| B_hz14_in20_vth | 20.3 | 14.4 | 0.237 | 0.242 | 0.237 | 0.309 | 0.338 |

attn (frames) reader: 0.221-0.224 at 5 Hz -> 0.216-0.220 at the best settings (small).

**Findings.**
- **Inverted U for the hidden rate**, broad optimum 14-20 Hz: weights-only mlp 0.273 -> 0.241
  (-12%), lda 0.368 -> 0.349; both ends worse (1 Hz 0.351; 31 Hz 0.308). Both replicates hold.
- **Input rate: more is better up to ~10-20 Hz, then flat to 40 Hz**; 2.5 Hz clearly worse.
- **It is the rate, not the learning amount or the weight budget**: 5 Hz with 2.8x STDP gains no
  gain (0.275); 14 Hz with STDP /2.8 keeps most of it (0.250); 14 Hz via the threshold at the 5 Hz
  budget is as good or better (0.240), and at input 20 the budget route even uses exc_scale 1.58 < 2.6.
- **Best: B_hz20_in20**: full 0.262 -> 0.234 (-0.027), weights 0.273 -> 0.234 (-0.039),
  lda weights 0.368 -> 0.332, all 7-15x the replicate noise. Same-session weight cosine 0.49 -> 0.69
  (weights converge more per session = the network's design goal).
- **Caveat that matters**: on this screen the full fingerprint only reaches the input-rates-only
  control (mlpIn 0.237); 0.234 is within noise of it. What improved is the WEIGHTS (now as
  informative as the input rates). At full scale weights complemented rates (Entry 3: -0.014), so the
  test that counts is a full-scale extraction of B_hz20_in20 + the attention backend.
- Stopped by the rule (wave 3 gained 0.004 < 0.01 over wave 2). Cost: 24 Kaggle CPU sessions + 4
  local runs, ~3 h wall. qphulong v2 (B_hz3) hung without output; rerun locally.

**Next (to be decided by the user).** Full-scale B_hz20_in20 extraction (vox2 all clips + vox1
k=8, ~40 h Kaggle CPU as before; sim time per clip is about unchanged: local 0.20 s at 5 Hz, 0.17 s at 24 Hz) -> backend v47 setup,
with the shuffled-weights control. Optional cheap first: 2-D refinement around 17-24 Hz hidden x
20 Hz input (expected < 0.01).

**Status (2026-10-23, end of session).** Experiment 1 closed. All lab_01 code, results JSON, logs and
PUSH_LOG committed. Nothing running on Kaggle from this lab except possibly the hung qphulong
fp-rate-screen v2 (stop it on the website; the API cannot). The full-scale B_hz20_in20 run needs a
new approval (the 8 h window covered experiment 1 only).

## 2026-10-23/24 — Full scale B_hz20_in20 + attention backend (weights carry more identity)

**Extraction (approved 2026-10-23).** Setup = Entry 2 (v42), so the only change vs B_final is the
two rates: vox2 <= 8 clips per session, clean + 1 augmented copy; vox1 <= 8 per session, clean.
Code 4c657f4: `calibrate_version` now bisects the input gain to `in_hz` before the hidden-drive
calibration, on vox2 shard01 training clips -> in_gain 3.1908, exc_scale 2.30685 (file
`calibration/calibration_B_hz20_in20.json`). Smoke first (qphulong `snnfp-vox2-s31-k8-hz20smoke`,
1000 clips; `snnfp-vox1-s07-k8-hz20smoke`, all of dev_07): hidden 20.1 Hz, input 20.3-20.6 Hz,
vox1 picks identical to local. The smoke recalibrated on another Kaggle CPU and got exc_scale
2.30705 (float rounding differs across CPUs), so dev_07 was rerun in the main batch.
Launch 14:00-14:10 (`launch.py --schedule kernels/schedule_hz20_B.json`, log
`kernels/launch_hz20_B.log`), 37 sessions on 8 accounts. 4 died with ERRORED_MOUNTING_DATASET
(random, Kaggle side; one rerun failed again mounting a different shard). Reruns ship the
calibration json inside the notebook (`build_kaggle_notebook.py --calibration`), so they no
longer mount shard01. All done by 20:35; version map = `fetch_outputs.py --set hz20_B`.

**Verification (`verify_outputs.py`, ALL OK).** vox2 31 files, 1,562,018 rows (781,009 clean x 2,
per-shard counts = the Entry 2 extraction exactly), 6,112 speakers; vox1 7 files, 116,855 rows,
1,251 speakers, picks identical to local (= same test set as v42). Hidden 19.85-20.44 Hz, input
20.31-20.98 Hz, 0% silent; calibration identical in all 38 sessions. 27 GB in `outputs_hz20_B/`,
uploaded by the user as the new version of `qphulong/vox1and2-fingerprints-tripletstdp` (38 files,
names and byte sizes = local; the old A_final / B_final files are no longer in the latest version).

**Backend.** `ann_backend.py --version B_hz20_in20` (new flag; default `<family>_final`), all other
settings = v42 / v44, 40 epochs, one seed. v62 died mounting the dataset -> rerun as v64.
Results in `results/ann_hz20/v6{3,4}/`.

| ver | fingerprints | setting | best (ep) | final | mean ep 10-39 | rank-1 final |
|---|---|---|---|---|---|---|
| v42 | B_final (5 Hz) | full | 0.174 (33) | 0.176 | 0.176 | 0.368 |
| v44 | B_final (5 Hz) | shuffled weights | 0.186 (17) | 0.190 | 0.189 | 0.344 |
| **v64** | **B_hz20_in20** | full | **0.163 (33)** | **0.165** | **0.167** | **0.402** |
| v63 | B_hz20_in20 | shuffled weights | 0.183 (33) | 0.185 | 0.185 | 0.356 |

**Findings.**
- Full fingerprint 0.174 -> 0.163 best (-0.011), 0.176 -> 0.167 mean (-0.009, ~6x the epoch sd
  0.0015); rank-1 0.368 -> 0.402. Inside the pre-run expectation (0.160-0.170).
- **The gain is in the weights.** With shuffled weights the new fingerprints barely improve
  (0.189 -> 0.185 mean), so rates gain ~0.004 and the weights the rest. Weight effect (shuffled -
  full): best 0.012 -> 0.020, mean 0.013 -> 0.0185 (+~45%); real better at 40/40 epochs.
- Screen-to-full-scale check: on the screen the full fingerprint only tied input-rates-only; at
  full scale the weights now add clearly more than before -> the screen caveat did not hold.
- Same curve shape as v42 (EER flat from ~ep 10, train accuracy keeps rising) -> the reader still
  overfits; the extra identity came from the network, not the reader.

**Notes.** kagglesdk has a per-version status call (`ApiGetKernelSessionStatusRequest` with
`version_label`) and `cancel_kernel_session` (needs the session id), so the "API cannot stop it"
remark above is not quite right. Next step: the user decides (candidate: experiment 2, the
greedy layer-wise tonotopic pyramid, each layer calibrated to ~20 Hz).

## 2026-10-24 — lab_01 closed (continues in lab_02)

**Final result.** B_hz20_in20 (B_final with hidden and input calibrated to ~20 Hz) at full scale,
attention backend v64: vox1 EER best 0.163 (ep 33), mean ep 10-39 0.167, rank-1 0.402, vs the
lab's starting point B_final v42 0.174 / 0.176 / 0.368. Real vs shuffled weights (v63) 0.020 best,
0.0185 mean (was 0.012 / 0.013), real better at 40/40 epochs. One seed per arm: the gain is ~6x
the epoch-to-epoch sd, but run-to-run seed noise was never measured (the gap increase is the
less certain number).

**Committed.** f71b6f2 (full-scale extraction tools, `--version` in ann_backend.py, calibration
json, backend histories in `results/ann_hz20/`, the entry above), 39d20ef (full-scale extraction
no longer saves the per-frame spike counts, `--frames` keeps them; ~70% smaller files).
Not kept locally: the 38 full-scale npz (27 GB; on Kaggle as the current version of
`qphulong/vox1and2-fingerprints-tripletstdp`) and the screen's `runs/*.npz` / `results/emb_*.npz`
(deleted 2026-10-24 to free space; the eval JSONs hold the numbers). `cache/zca20_cal.npz` was
deleted too and restored from `qphulong/fp-screen-zca20-cache` (same 4,868 bytes).

**Continues in lab_02** (opened by the user): other SNN architectures, starting from B_hz20_in20
as the baseline and every layer calibrated to ~20 Hz. lab_01 is not edited after this entry.

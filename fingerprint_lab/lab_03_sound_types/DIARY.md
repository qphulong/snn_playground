# lab_03_sound_types — diary

## 2026-10-30 — lab opened; experiment 1: co-activation per sound type (`sound_types.py`)

User's call to open lab 3 with this test (discussion 2026-10-30): the current lateral inhibition is
local in frequency and soft, and the adaptive threshold keeps every hidden neuron at ~20 Hz, so hidden
neurons differ by WHERE they listen, not WHAT sound they respond to. Before building strong
competition into STDP, check without STDP whether sound-type-specific co-activation carries more
identity.

Setup (fixed before the run):
- Input spikes of B_hz20_in20 at 10 ms bins, exactly as lab_02 step0 (C0 reproduced and checked).
- Sound types: one k-means, K = 8, fitted once on ~300k frames from train clips. Frame descriptor =
  spikes in a centred 50 ms window, sqrt, L2-normalised (pattern, not loudness); empty window = silence,
  in no type.
- Per type: mean of z_i z_j over the clip's frames of that type (z = whole-clip standardisation),
  3040 pairs (<= 5 bands apart, as C0); plus occupancy (fraction of frames per type).
- Random control: labels shuffled within the clip (same occupancy, no sound-type meaning).
- Sets: lag0 = IA + C0; types = IA + T + occ; random = IA + T_random + occ. Readers lda + mlp (3 seeds).
- Pass: mlp types <= lag0 - 0.01 AND <= random - 0.01. Pass -> sound-type specialisation is worth
  building into the STDP network. No pass -> weights organised by sound type cannot add much.

## 2026-10-30 — RESULT experiment 1: no pass (per-type co-activation is worse than whole-clip)

`sound_types.py`, local: frames 45 s, k-means + features 15 s, readers ~5 min.
`results/sound_types.json`, log `results/logs/sound_types.log`.

- C0 check: identical to lab_02 step0 (max |diff| 0). lag0 reproduces step0 exactly.
- Occupancy of the 8 types (train clips): 0.10-0.14 each. Silence (no input spike in 50 ms) 0.000:
  at 20 Hz x 80 inputs some input almost always fires, so quiet frames fall into the 8 types.

| set | dims | lda | mlp (3 seeds) |
|---|---|---|---|
| lag0 = IA + C0 | 80 + 3040 | 0.2137 ± 0.0043 | 0.2296 ± 0.0045 |
| types = IA + T + occ | 80 + 24320 + 8 | 0.2256 ± 0.0039 | 0.2576 ± 0.0095 |
| random = IA + T_random + occ | 80 + 24320 + 8 | 0.2362 ± 0.0044 | 0.2860 ± 0.0015 |

types vs lag0 -0.028 (worse), vs random +0.028 -> no pass (rule: both >= 0.01).

Reading:
- Splitting the clip into 8 groups costs a lot by itself (random: 0.230 -> 0.286): each table
  averages ~1/8 of the frames (noisier) and the fingerprint is 8x larger for 4800 train clips.
- Grouping by sound type gets back about half of that cost (types beats random by 0.028), so the
  sound types are real structure, but per-type co-activation does not beat the plain whole-clip
  average with these readers.
- Not a clean "no" for specialisation: the split cost (noise, size) is mixed with the content.
  Not tested (would be new runs, user's call): fewer types (K = 2-4), types + C0 together.

## 2026-10-30 — Experiment 2: what do the converged weights record? (`content_vs_speaker.py`)

User's go: "run step 1 first, then step 2". B_hz20_in20 exactly as the screen (in_gain / exc_scale
of lab_02 eval_B_hz20_in20.json, converge + snapmean). Fingerprint = snapmean synapse weights w, no
reader: mean Euclidean distance per pair level, / different-speaker distance (also centred cosine).
Levels: noise = same clip, other noise seed; sess = same session, other clip; spk = same speaker,
OTHER session (= the evaluation's genuine pair); diff = different speakers.

Step 1 — 1600 clean screen test clips (200 speakers x 4 sessions x 2) + 800 noise reruns, 102 s.
`results/content_vs_speaker_step1.json`.

| features | noise | sess | spk | diff |
|---|---|---|---|---|
| STDP weights | 0.082 | 0.518 | 0.851 | 1.000 |
| input rates (no STDP) | – | 0.486 | 0.845 | 1.000 |
| input C0 (10 ms co-activation) | – | 0.841 | 0.928 | 1.000 |

(init_test reproduced: noise 0.079, sess 0.511 there.)
- The biggest step is changing the SESSION (0.52 -> 0.85), not the content within a session.
  The speaker margin across sessions is thin: same speaker other session = 85% of a stranger.
- The weights have the same structure as the plain input rates (0.52/0.85 vs 0.49/0.85).

Step 2 — local vox1, 100 screen test speakers x 2 sessions with >= 8 utterances; per session two
disjoint halves A/B of k utterances (each <= 8 s), joined into ONE input and trained as usual;
+ second noise seed for A. 1800 runs, 581 s. `results/content_vs_speaker_step2.json`.

| k (clips joined) | noise | sess | spk | diff | margin diff - spk |
|---|---|---|---|---|---|
| 1 | 0.085 | 0.539 | 0.825 | 1.000 | 0.175 |
| 2 | 0.065 | 0.396 | 0.786 | 1.000 | 0.214 |
| 4 | 0.049 | 0.296 | 0.768 | 1.000 | 0.232 |

- More speech averages the content out: same-session distance 0.54 -> 0.30 with 4x speech.
- The cross-session distance barely moves (0.83 -> 0.77): the session effect stays.
  The speaker margin grows only modestly (0.175 -> 0.232).
- Conclusion: content is a real but secondary part; the dominant non-speaker factor in the weights is
  the recording session (channel / room / mic), and STDP passes it through from the input rates.
  More speech per fingerprint does not fix it. Diagnostic only (k > 1 = more audio than baselines).

## 2026-10-30 — Experiment 3: per-clip band-mean normalisation (CMN) of the input — NEGATIVE

User's go: "run the distance test". `cmn_distance.py`: coch20_dbn subtracts each band's mean over the
clip, then the usual global mean + ZCA; ZCA + gains re-calibrated on the same 64 training clips,
in_gain -> input 20.11 Hz (3.134), exc_scale 2.723 -> hidden 19.97 Hz. Same 1600 clean test clips +
800 noise reruns, same levels as experiment 2 step 1. 332 s. `results/cmn_distance.json`.

| features | noise | sess | spk | diff | margin diff - spk |
|---|---|---|---|---|---|
| weights, no CMN (exp 2) | 0.082 | 0.518 | 0.851 | 1.000 | 0.149 |
| weights, CMN | 0.210 | 0.772 | 0.907 | 1.000 | 0.093 |
| input rates, no CMN | – | 0.486 | 0.845 | 1.000 | 0.155 |
| input rates, CMN | – | 0.677 | 0.874 | 1.000 | 0.126 |

- CMN makes every level relatively closer to "different speakers": the speaker margin shrinks
  (0.149 -> 0.093) and the noise floor grows relative to the spread (0.08 -> 0.21).
- Reading: the per-band clip mean (spectral envelope) carried session AND speaker, and more speaker
  than session in what the weights can separate. Removing it leaves the time dynamics, which the
  converged weights record mostly as content + noise. CMN is not the lever for the STDP fingerprint.

## 2026-10-30 — Experiment 4: fully connected input->hidden with strong lateral inhibition (soft WTA)

User's go: "drop the tonotopic window ... fully connected architecture, strong lateral inhibition, keep
firing rate healthy, specialized neurons ... do best as you can". Aim (agreed): make STDP record more
than average level per band; yardstick = weights beat the input rates on the screen by >= 0.01 mlp.

Code: `snnfp/fullwta.py` (geometry on the unchanged kernel: every input -> every hidden, topo 1;
fixed all-to-all inhibition `inh`, no inhibitory STDP; optional FIXED synapse per pair next to the
plastic one, share `alpha` of the excitatory budget, set to a shared start). Kernel change in
`snnfp/network.py`: `v += (w + wf) (1 - tr)` with wf = 0 unless set (tonotopic network checked
bit-identical, max |diff| 0.0). `wta_probe.py` (design metrics), `wta_seed_noise.py` (same clip, other
input + network seed), `wta_screen.py` (6000-clip screen, same readers; set readout: each clip's
neurons matched one-to-one to the shared start, Hungarian on cosine).

Design findings (probe, 48 test clips):
- inh 0 control: all 40 neurons learn the same weights (cos 0.999) -> confirms "every neuron learns
  the clip average". inh up to 2 with the default fast threshold (tau 100 ms): rates spread, neurons
  barely differ (cos 0.91-0.96), inh 2 silences half. Slow threshold (tau 2 s, jump 0.05) + 5 Hz:
  cos 0.77-0.80 (input sound-type centroids: 0.63 for 40 types), alignment across clips ~0.
- Seed noise (same clip, different input spikes): tonotopic 0.085 of diff-speaker distance; WTA 40 @
  5 Hz 0.61 (membrane noise off: 0.60; lr x0.25: 0.56) -> WTA splits are unstable AND each specialist
  learns from few spikes. Fixed routing (alpha 0.75, start = STDP over 200 train clips) 0.48;
  16 neurons @ 20 Hz 0.26; + lr x0.25, 16 passes (snap from 8) 0.19; 8 neurons 0.13.
  Same-speaker distance on the probe pairs: tonotopic 0.739, best WTA 0.747 (8) / 0.765 (16).

Screen (6000 clips; mlp 3 seeds; input reproduces 0.2364 / lda 0.2952 every run):

| run | H | inh | Hz | other | weights mlp | full mlp | full lda | sess / spk distance |
|---|---|---|---|---|---|---|---|---|
| B_hz20_in20 (lab_02) | 40 tono | learned | 20 | - | 0.2343 | 0.2342 | 0.306 | 0.518 / 0.851 |
| w1 | 40 | 1 | 5 | tau_vth 2 s, pre50 start | 0.2470 | 0.2437 | 0.279 | 0.849 / 0.945 |
| w3 | 40 | 1 | 10 | pre200 | 0.2489 | 0.2474 | 0.293 | 0.785 / 0.925 |
| w2 | 16 | 1 | 10 | pre200 | 0.2451 | 0.2447 | 0.301 | 0.754 / 0.914 |
| w4 | 16 | 1 | 20 | pre200, alpha 0.75, lr x0.25, 16 passes | **0.2303** | 0.2324 | 0.297 | 0.552 / 0.857 |

- w4: health 20.3 Hz, all neurons 17.5-22.3 Hz, none silent. Weights beat input by +0.006 and the
  tonotopic weights by 0.004 (sd 0.0014) - best weights so far, below the 0.01 yardstick.
- Unmatched weights are worse except with fixed routing (w4 raw 0.2329): the fixed part keeps roles.

Neighbours of w4 (all: tau_vth 2 s, jump 0.05, pre200 fixed routing alpha 0.75, lr x0.25, 16 passes,
snap from 8, 20 Hz; every run healthy: 0-0.1% silent, neurons ~14-25 Hz):

| run | H | inh | weights mlp | gap vs input | full mlp | full lda | sess / spk distance |
|---|---|---|---|---|---|---|---|
| w5 | 8 | 1 | 0.2366 | -0.0002 | 0.2360 | 0.311 | 0.520 / 0.849 |
| w4 | 16 | 1 | 0.2303 | +0.0061 | 0.2324 | 0.297 | 0.552 / 0.857 |
| w6 | 24 | 1 | **0.2290** | **+0.0074** | 0.2307 | 0.295 | 0.573 / 0.861 |
| w8 | 40 | 1 | 0.2327 | +0.0037 | 0.2350 | 0.301 | 0.585 / 0.865 |
| w7 | 16 | 2 | 0.2347 | +0.0017 | 0.2357 | 0.307 | 0.583 / 0.864 |

Result experiment 4: best = w6 (24 neurons, inh 1): weights 0.2290 vs input 0.2364 (+0.0074, mlp seed
sd 0.0017) and vs tonotopic weights 0.2343 (-0.005). Below the agreed yardstick (+0.01): no pass, but the
first architecture whose weights clearly beat the input rates. Peak at ~24 neurons: fewer -> plain
averaging (w5 = tonotopic behaviour), more -> each specialist learns from too few spikes (noise).
Needed together: fixed routing (stops role swapping), lower learning rate + more passes (averages
over more spikes), 20 Hz. Distance margin unchanged (~0.14): the gain is in what the reader can use,
not in a bigger raw speaker separation.

## 2026-10-30 — Check: does w6's shared start forget? (`start_forgetting.py`) — yes, but it barely matters

User's question: the fixed part is "learned once by STDP over 200 training clips" - does it remember
the first clip? Same build as wta_screen.py pre200 (w6 config). Similarity = mean cosine between
neuron k and its Hungarian match (unmatched in brackets). `results/start_forgetting.json`.

| A (w6 start) vs | cosine |
|---|---|
| same order, other seed (noise level) | 0.992 (0.988) |
| last 10 clips only | **0.993** (0.986) |
| first 10 clips only | 0.983 (0.980) |
| same 200, shuffled | 0.978 (0.975) |
| same 200, reversed | 0.958 (0.954) |
| 200 other clips | 0.957 (0.953) |
| two random starts (chance) | 0.799 (0.746) |

- It forgets: the 200-clip start is as close to "the last 10 clips alone" as to itself with another
  seed; the first 190 clips leave no trace beyond that. Reversing the order moves it most.
- It barely matters: any 10 clips give almost the same start (first10 vs last10 0.981, far above
  chance 0.80), so the start is a generic set of sound prototypes, not a memory of specific speakers.
  Neuron roles also stay put across orders (unmatched ~ matched).
- So the w6 start should be described as "STDP over the last ~10 of 200 training clips", not a
  summary of 200. A start that truly averages many speakers was not tested.

## 2026-10-30 — RESULT: w6 with a DATA-FREE fixed part — random fixed routing passes (best screen so far)

User: "do some kind of variants with w6 but dont train the fixed part on multiple some clip cause,
whats the points???". Same as w6 (24 hidden, inh 1, 20 Hz, tau_vth 2 s, jump 0.05, lr x0.25, 16 passes
snap from 8, alpha 0.75) except the fixed part (= also the plastic start); no clip is used to build it.
`wta_screen.py` inits: rand (alpha 0 = no fixed part), randfix (uniform(0,1), seed 0), sparse (8 random
inputs at 1, rest 0.05, seed 0), bump (Gaussian band preference, 2 bands wide, + 0.05). All healthy
(none silent, neurons ~12-30 Hz). Input reproduces 0.2364 / 0.2952 in every run.

| run | fixed part | weights mlp | weights lda | full mlp | full lda | gain vs input (mlp) | sess / spk |
|---|---|---|---|---|---|---|---|
| B_hz20_in20 (lab_01/02) | - (tonotopic) | 0.2343 | 0.332 | 0.2342 | 0.306 | +0.002 | 0.518 / 0.851 |
| v_nofix | none | 0.2489 | 0.337 | 0.2461 | 0.301 | -0.013 | - |
| w6 | STDP start (last ~10 of 200 clips) | 0.2290 | 0.319 | 0.2307 | 0.295 | +0.007 | 0.573 / 0.861 |
| v_bump | band preference | 0.2262 | 0.317 | 0.2261 | 0.289 | +0.010 | 0.625 / 0.878 |
| v_randfix | random uniform | 0.2145 | 0.279 | 0.2113 | 0.259 | +0.022 | 0.608 / 0.869 |
| **v_sparse** | **8 random inputs per neuron** | **0.2071** | **0.263** | **0.2068** | **0.247** | **+0.029** | 0.640 / 0.877 |

- The fixed part is essential (none: 0.249) and must NOT be learned: the more distinct the neurons'
  fixed "personalities", the better (learned starts are all alike, cos > 0.95; bump neighbours overlap;
  random / sparse random are distinct). randfix: matched = unmatched weights (0.2145): roles never swap.
- v_sparse passes the yardstick 3x (+0.029) and beats the lab_01 network by 0.027 mlp / 0.069 lda
  (weights) on the screen. Raw distance margin is not larger (spk 0.877): the gain is structure the
  readers can use, not a bigger raw separation.
- Not yet: full scale (lab_01 0.163), sparse k / alpha / H / inh around v_sparse, other random seeds
  for the fixed part.

## 2026-10-30 — Seed check: v_sparse is not a lucky draw (passes)

User: "check first". v_sparse with the 8 strong inputs per neuron drawn from seeds 1 and 2 (else
identical). `results/wta_screen_v_sparse_s{1,2}.json`.

| fixed-part seed | weights mlp | weights lda | full mlp | full lda | gain vs input |
|---|---|---|---|---|---|
| 0 (v_sparse) | 0.2071 | 0.263 | 0.2068 | 0.247 | +0.029 |
| 1 | 0.2085 | 0.263 | 0.2075 | 0.245 | +0.028 |
| 2 | 0.2074 | 0.265 | 0.2067 | 0.249 | +0.029 |

Spread across draws 0.0014 (about the mlp seed sd): the design, not the draw. Winner moved to a new
lab for full scale: `fingerprint_lab/lab_03/` (user's call, 2026-10-30), version `F_sparse24`.

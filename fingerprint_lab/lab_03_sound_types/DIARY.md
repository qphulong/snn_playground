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

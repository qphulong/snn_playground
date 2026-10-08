# SNN fingerprints for full scale — the two picked versions

This directory screens versions of the tonotopic STDP network and ships the two best ones,
one per input encoding, ready to extract fingerprints over full VoxCeleb2 (train, with
augmentation) and full VoxCeleb1 (eval). How they were chosen: `DIARY.md`.

## The two versions

| | **A_final** — old tonotopic (gammatone) | **B_final** — cochleagram_zca20 |
|---|---|---|
| input | 64 gammatone channels x (sustained, onset) = 128 neurons | 20 pooled bands x (sust ON/OFF, onset ON/OFF) = 80 neurons |
| hidden | 128 | 40 |
| learning | 2 passes over the clip, state kept between them; weights = mean over the 2nd pass | 8 passes, state reset each pass, weights kept; weights = mean from pass 4 on |
| weight image | (2, 11, 128) | (4, 11, 40) |
| local screen, attention reader EER | 0.234 | **0.221** |
| local screen, MLP reader EER | **0.259** | 0.262 |
| weights alone carry identity? | **yes** — weights 0.267 vs rates 0.307 | no — the input spikes alone (0.240) beat the network |
| noisy query EER (lda) | **0.371** | 0.392 |

In plain words: B is a little better if the backend reads the spike frames with attention;
A is the one whose learned weights actually carry speaker identity, and it holds up better
on corrupted audio. Both are kept because they answer different questions.

A_final = A_nexc_snap: the fingerprint-sweep champion with a lower resting threshold, a larger
excitatory weight budget, and the weights averaged over the final pass instead of read at the
last instant. B_final = B_r5_h40: the zca20 `r5` network with 2 hidden cells per band instead of 4.

## Run at full scale on Kaggle

1. `python build_kaggle_notebook.py` (already done; re-run after editing any `snnfp/*.py`).
2. Upload `fullscale_kaggle.ipynb`. Accelerator: None (CPU). Internet: On. Attach the vox2
   shards (train) or `vox1-voices` (eval).
3. Edit only the CONFIG cell:
   - `VERSION = "A_final"` or `"B_final"`
   - train: `CORPUS = "vox2"`, `AUG_COPIES = 1`; eval: `CORPUS = "vox1"`, `AUG_COPIES = 0`
   - `CAL_ROOT` — keep the same vox2 shard for every session of both corpora.
   - `PART = "i/n"` — run n copies of the notebook in parallel, copy i takes shards i, i+n, ...
4. Output: one `fp_<VERSION>__<CORPUS>__<shard>.npz` per shard + `calibration_<VERSION>.json`.
   A killed session resumes: shards already written are skipped (attach the earlier output).

**Cost estimate** (local measurement 1.0 s per fingerprint per CPU incl. decode, augmentation
and features; vox2 clips are longer → ~1.5 s): one vox2 shard (~4.7k utterances, clean + 1
augmented copy) ≈ 1 h on 4 CPUs, all 31 shards ≈ 30 h per version → use `PART = "1/4"` ...
`"4/4"` (~8 h each). VoxCeleb1 dev (~21.8k utterances, clean) ≈ 1.5 h in one session.
These are estimates; the summary cell prints the real s/fp.

Locally the same script runs as
`python fullscale.py --version A_final --corpus vox1 --roots "../../datasets/vox1/dev_*" --cal-root <a train shard> --out <dir> [--aug-copies 1] [--part 1/2]`.

## Output format (for the attention backend)

Per npz, N rows (one per fingerprint):

| key | shape | meaning |
|---|---|---|
| `weights` | (N, n_types, 11, H) f16 | weight image: for each hidden cell, its input weights by input type and relative band offset -5..+5; unconnected / silent cells are 0 |
| `in_frames` | (N, n_in, F) u8 | input-layer spike counts per 50 ms frame, zero-padded |
| `hid_frames` | (N, H, F) u8 | hidden-layer spike counts per 50 ms frame (final pass), zero-padded |
| `n_frames` | (N,) | valid frames per row — use it as the attention mask |
| `in_counts`, `hid_counts` | (N, n_in), (N, H) u16 | whole-clip spike counts |
| `T_ms` | (N,) | clip length used (<= 8000 ms) |
| `person_ids`, `session_ids`, `labels` | (N,) | label ends with `#aug1` for augmented copies |
| `aug_kind` | (N,) | `""` clean, or noise / babble / reverb / reverb+noise |
| `in_idx`, `meta_json` | | weight-image index map; version, constants, timing |

Suggested backend input: `log1p(concat(in_frames, hid_frames))` as a (C, F) sequence with
the `n_frames` mask → frame encoder → attentive statistics pooling, optionally concatenated
with an embedding of the flattened weight image. `evaluate.py: attn_eer` is a small working
version of exactly this (Conv1d x2 + attentive stats pooling + weight MLP, AAM-softmax).
Augmented rows belong to the same speaker/session as their clean row; keep them in training
only, and never let an augmented copy and its clean source fall on opposite sides of a split.

## Augmentation

`snnfp/audio.py`, applied to the waveform before the encoder, one corruption per copy, seeded
by the label (reproducible): white/pink noise 0-15 dB SNR, babble from 3-5 random clips of the
same shard (other speakers, except by rare chance) 13-20 dB, synthetic room reverb RT60 0.2-0.8 s, or reverb + noise. MUSAN / real
RIR file lists can be passed to `Augmenter(noise_files=..., rir_files=...)`.

## Caveats

- The screen is small (600 training speakers, VoxCeleb1 clips). Earlier work found the weight
  effect grows at full scale; the ranking between close versions may shift there.
- B's network adds nothing beyond its own input spikes at this scale; A's does.
- Calibration (zca20 statistics, B's hidden drive) comes from `CAL_ROOT`; keep it fixed across
  all sessions so every shard uses the same constants.

## Files

| | |
|---|---|
| `snnfp/` | network (numba, verified equal to Brian2), encoders, augmentation, extractor, versions |
| `fullscale.py`, `build_kaggle_notebook.py`, `fullscale_kaggle.ipynb` | full-scale extraction |
| `screen.py`, `evaluate.py`, `eval_loop.sh` | local screen: run versions, score them |
| `validate_brian2.py` | numba vs Brian2 check |
| `DIARY.md`, `results/` | decisions and numbers |
| `legacy/` | the directory's previous contents |

# lab_01 — tonotopic STDP fingerprints + attention ANN backend

Started 2026-10-23 as a copy of `training/tonotopic_plasticity_bound_fingerprint_analysis/`
(code at commit 3b00b6b; that directory is kept unchanged as the archive). A new lab is opened
only when the user decides to (usually after a breakthrough).

**State at the start of this lab.** Best vox1 EER 0.174 (B_final, k = 8 clips/session, attention
reader). Three readers (attention, regularised attention, GNN) stop at the same EER and 4x more
training speakers improve the best EER by only 0.014, so the fingerprint itself is the limit:
the next gains have to come from the STDP network. Full story: `DIARY.md`.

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

Done on 2026-10-10 (k = 8 utterances per session, 38 sessions over 8 accounts). The exact procedure,
which version of which notebook holds which shard, cost, and the pitfalls: `FULLSCALE_PROTOCOL.md`.
Tools: `build_kaggle_notebook.py` (one notebook per session), `launch.py` (scheduled pushes),
`push.py` (push + `kernels/PUSH_LOG.md`), `verify_outputs.py` (check downloaded outputs).
`fullscale_kaggle.ipynb` (the earlier single notebook with `PART`) is obsolete.

Locally the same extraction runs as
`python fullscale.py --version A_final --corpus vox1 --roots "../../datasets/vox1/dev_*" --cal-root <a train shard> --out <dir> --per-session 8 [--aug-copies 1]`.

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

## Kaggle protocol

**Accounts.** 8 accounts: qphulong (owns every dataset), phlongquan, phulongquan02,
quanphulong03, selenajexin, jexinselena, jselena, longquanph. One token file per account in
`~/.kaggle/accounts/<user>.token`; pick the account per command with
`KAGGLE_API_TOKEN=~/.kaggle/accounts/<user>.token ../../venv/bin/kaggle ...`
(`KAGGLE_CONFIG_DIR` does NOT change which token is read). Check which account a token is with
`kaggle config view`. Never print or commit token values.

**Fingerprint extraction (CPU).** One session = one shard; each account pushes new versions of
its own `prepare-fingerprint-triplet-stdp` notebook (jselena / longquanph: `...-tripletstdp`).
Shard split: qphulong vox2 01-05 | phlongquan 06-10 | phulongquan02 11-15 | quanphulong03 16-20 |
selenajexin 21-25 | jexinselena 26-30 | jselena vox2 31 + vox1 dev_01-04 | longquanph vox1 dev_05-07.
Datasets: `qphulong/vox2-voices-200person-shard01..31`, `qphulong/vox1-voices`. Build with
`build_kaggle_notebook.py`, push on a schedule with `launch.py`, fetch with `fetch_outputs.py`,
check with `verify_outputs.py`. Full procedure, cost and pitfalls: `FULLSCALE_PROTOCOL.md`.

**ANN backend (GPU).** Notebook `qphulong/ann-backend-triplet-fingerprints` (T4), built by
`build_ann_notebook.py` (`--runs` puts several runs in one session), data
`qphulong/vox1and2-fingerprints-tripletstdp`. At most **2 GPU sessions at once** per account.
Runs are deterministic (a rerun reproduces the same EER at every epoch).

**Rules.** Every push goes through `push.py`, which appends to `kernels/PUSH_LOG.md`
(the API cannot set a version message). Nothing is pushed or launched without the user's
explicit go.

**API gotchas.** `kaggle kernels status` / `output` only see the newest version. Older
versions' outputs: `ApiListKernelSessionOutputRequest` with `version_label="v<N>"` (a bare
`"<N>"` gives 404) — `fetch_outputs.py` does this. A running session cannot be cancelled
through the API; stop it on the website.

## Files

| | |
|---|---|
| `snnfp/` | network (numba, verified equal to Brian2), encoders, augmentation, extractor, versions |
| `fullscale.py`, `build_kaggle_notebook.py`, `launch.py`, `push.py`, `verify_outputs.py` | full-scale extraction (`FULLSCALE_PROTOCOL.md`) |
| `screen.py`, `evaluate.py`, `eval_loop.sh` | local screen: run versions, score them |
| `ann_backend.py`, `build_ann_notebook.py` | attention / GNN backend on the full-scale fingerprints (Kaggle GPU) |
| `validate_brian2.py` | numba vs Brian2 check |
| `DIARY.md`, `results/` | decisions and numbers |
| `cache/`, `runs/`, `outputs/` | big local data, not copied from the archive and not in git (rebuilt on first use) |

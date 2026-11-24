# lab_09 plan: F_sparse24x3, 2 passes, every 30 s window (2026-11-23)

Every Kaggle push, launch, download and upload needs the user's go.

## What changes vs lab_08 (best system, vox1 EER 0.0698 / mean ep 10-39 0.0710 / final 0.0703; shuffled 0.1519)

| | lab_08 | lab_09 |
|---|---|---|
| network | F_sparse24x3, 16 passes, snapmean passes 9-16 | F_sparse24x3 (`P2_s0/1/2`), 2 passes, snapmean pass 2 |
| VoxCeleb2 (train) windows per session | <= 2 | **all** (non-overlapping 30 s windows; `--per-session 0`) |
| augmented copies per VoxCeleb2 window | 1 | 1 or 2 (step 2 decides) |
| VoxCeleb1 (eval) | <= 2 per session, clean, 33,055 | **same** 33,055 (comparable) |
| augmentation kinds | noise 0-15 dB / babble 3-5 speakers 13-20 dB / synthetic reverb RT60 0.2-0.8 s / reverb+noise | same |
| backend | v86 settings, all rows every epoch | same settings + per-session resampling (below) |

## Data (VoxCeleb1 counted from the local files; VoxCeleb2 estimated from lab_08's totals + 1,751,218 pieces)

| | lab_08 | lab_09 |
|---|---|---|
| VoxCeleb2 clean windows | 220,672 | about 357,000 (bounds 292k-443k; exact count from the Kaggle smoke / wave) |
| VoxCeleb2 rows, 1 / 2 copies | 441,344 | about 715,000 / 1.07 M |
| audio to process | 1x | about 1.72x |

## Imbalance: per-session resampling in the backend

Sessions are uneven (VoxCeleb1: median 6 pieces = 1 window, 10% >= 26 pieces, largest 388 = 65 windows). All windows
every epoch would let long sessions dominate their speaker (2026-10-16: all clips 0.190 vs <= 8 per session 0.182).
Fix: each epoch the backend draws <= 2 windows per session at random, fresh every epoch, each with its clean row and one
augmented copy (one at random if 2). Each epoch then has lab_08's balance and size (40 epochs comparable); over 40 epochs
a long session shows all its windows. Speaker-level imbalance (sessions per speaker) stays as in lab_08 on purpose.

## Arms from one extraction wave (nested picks)

- **A = 2 passes at full scale:** only the windows lab_08 used (the first 2 of the per-session crc32 permutation, which the
  backend can recompute from the labels) and copy #1. Same data as lab_08, 2 passes instead of 16.
- **B = all data:** every window with the per-session resampling.

## Rules (proposed; the user confirms before the backend runs)

- A: within 0.003 of lab_08 (0.0698 best) -> 2 passes hold at full scale.
- B: 3 backend seeds; win = B's 3 best EERs all below A's 3 (no overlap), as lab_08 option B. Then shuffled-weights
  control and leak check on B.

## Steps

| step | what | where | who |
|---|---|---|---|
| 1 (done) | folder, P2 versions, local smoke + timing (2.3x faster end to end, not 8x; DIARY) | local | |
| 2 (done: v106, no copies 0.0725 vs 0.0696 -> 2 copies) | backend `--no-aug` on lab_08's fingerprints (decides 1 or 2 copies) | Kaggle T4, about 1.5 h | **user's go** |
| 3 (done) | backend: `--per-session-epoch` + `--k-subset` (`ann_backend.py`), `test_backend_sampling.py` ALL OK | local | |
| 4 (done: healthy; Kaggle 2 passes only 8% faster -> 2.4x lab_08) | Kaggle smoke: vox2 s31 with `--per-session 0`, P2 x3: Kaggle time per window + the shard's window count | Kaggle CPU | **user's go** |
| 5 (wave 1 schedule + dry run done) | two waves (user): wave 1 = part 1 of every vox2 shard + vox1 whole (38), download + dataset update; wave 2 = the other parts (34, re-split from wave 1's census); `make_schedule.py` | Kaggle CPU | **user's go** |
| 6 | download, verify, dataset upload | | **user's go** |
| 7 | backends A and B (3 seeds), then shuffled control + leak check | Kaggle T4 | **user's go** |

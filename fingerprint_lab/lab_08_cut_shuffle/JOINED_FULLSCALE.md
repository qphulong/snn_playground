# F_sparse24x3 on 15 s windows at full scale: plan (2026-11-13)

User (2026-11-13): "ok 3 pieces, 3 windows, keep the trio, write the plan". Every push, launch, download and upload
needs the user's go. Protocol as lab_04 `FULLSCALE_PROTOCOL.md` / `F3_FULLSCALE.md`; only the clip changes.

## Why

Screen (lab_06, `DIARY.md` 2026-11-13): the same trio on longer stretches of a session's audio.

| clip | trio MLP | trio LDA | weights vs input (singles, MLP) |
|---|---|---|---|
| 5 s (1 piece) | 0.1988 | 0.2429 | +0.028-0.029 |
| about 10 s (2 consecutive pieces) | 0.1640 | 0.1806 | +0.034-0.040 |
| about 15 s (3 consecutive pieces) | 0.1481 | 0.1529 | +0.049-0.054 |

The STDP gain over the input grows with length, so a longer clip should help the weights more than the rates.

## The data (checked 2026-11-13)

The local and Kaggle VoxCeleb1/2 audio are ~5 s **pieces**, cut in order from each session's concatenated
utterances (`util_scripts/clean_vox1.py`, `clean_vox2.py`; a trailing piece < 2.5 s dropped), numbered 00001, 00002,
... So consecutive pieces = continuous audio. Lab 4 used k 8 random pieces per session = 5 s clips (the 8 s cap of
`FULLSCALE_PROTOCOL.md` never binds). VoxCeleb1 local: 22,496 sessions, 253,410 pieces, median 6 per session.

## What changes (only this)

| | lab 4 (v78 / v79) | this plan |
|---|---|---|
| one fingerprint = | 1 piece, about 5 s | **window of 3 consecutive pieces, about 15 s** |
| per session | up to 8 random pieces | **up to 3 windows** |
| windows | | pieces 1-3, 4-6, 7-9, ... (non-overlapping, in file order); the last one may hold 1-2 pieces |
| pick | first k of a permutation seeded by crc32(person/session) | the same rule over the session's windows (nested, machine-independent) |

Kept: F_sparse24x3 (routing seeds 0, 1, 2, all three networks together on the same currents), 80 zca20 inputs, zca
calibration, 16 passes, snapmean from pass 8, 20 Hz, all of VoxCeleb2 (31 shards, train) and VoxCeleb1 (7 shards,
eval), 1 augmented copy per clip on VoxCeleb2 (the whole window is corrupted), backend settings of v78 / v79.

Counted on VoxCeleb1 (VoxCeleb2 is not local; the Kaggle smoke checks it):

| | lab 4 | this plan |
|---|---|---|
| fingerprints | 116,855 | 47,549 (0.41x) |
| pieces processed (= compute) | 116,855 | 125,546 (1.07x) |
| windows with all 3 pieces | | 77% (the rest are 5 or 10 s; every session keeps at least one fingerprint) |

## Calibration (my call, stated for the user)

The screen calibrated each network's exc_scale on the joined clips: J15 23.24-23.56 vs 5 s 22.28-22.60 (about 4%
higher; hidden rate 19.9-20.2 Hz either way). So the three exc_scale values are calibrated **once on 15 s windows**
in the Kaggle smoke and then shipped to every session (the lab_03 fix), not the lab 4 constants. zca calibration
is unchanged (as on the screen).

## Rules (fixed before running)

Longer test clips make verification easier for any system, so the real EER alone is not comparable with lab 4.
To count as better than lab 4 (F_sparse24x3 on 5 s: best 0.0971, mean ep 10-39 0.0995, final 0.0977, shuffled best
0.1909, gap 0.094):

- **gap shuffled - real > 0.094** (the weights carry more than on 5 s clips; the shuffled run keeps the rates);
- real best EER < 0.0971 (and mean / final below lab 4's);
- leak check clean.

## Steps

| # | Step | Where | Cost |
|---|---|---|---|
| 1 (done) | Code: windows in `fullscale.enumerate_shard` (option, default = lab 4), the loader joins a window's pieces, labels name the window, `verify_outputs.py` checks <= 3 per session and the window rule; local smoke on vox1 dev_07: extraction, verify (picks equal a local enumeration), backend join + shuffled | Local | about 1-2 h |
| 2 (done) | Commit (else labels read `+dirty`) | Local | user's OK |
| 3 (done) | Kaggle smoke, vox2 s31, 200 windows, 3 networks together; gives the 3 exc_scale values (`fix_exc.py`) and the time per window | qphulong CPU | about 20-30 min |
| 4 (done) | One extraction wave: 38 sessions on 8 accounts | Kaggle CPU | largest shard about 7.8 h (lab 4 7.3 h x 1.07), about 220 session-hours; split only if the smoke says > 9 h |
| 5 (done) | Download, verify | Local | about 9 GB (0.41 x 21.7 GB) |
| 6 (done) | Upload as a new dataset (user) | User | |
| 7 (done) | Backend smoke: RAM, ms/step | T4 | about 30 min; RAM expected about 8 GB (lab 4 18 GB x 0.41), in RAM, no memmap |
| 8 (done) | Backend real and `--shuffle-weights`, 40 epochs, settings as v78 / v79 | T4 | a few hours each |
| 9 (done) | `leak_check.py` | Local | small download |

## Risks to watch

- **VoxCeleb2 piece counts** may differ from VoxCeleb1, which changes time and fingerprint count: the smoke and each
  session's own estimate show it before the wave.
- **Fewer training rows** (up to 3 per session instead of 8) for the backend: works against us; if it still wins,
  the result is stronger.
- **Mixed lengths:** 23% of windows are short (5 or 10 s). Same on the screen (J15: 78% full).
- **15 s clips in a session** on Kaggle: 3x the audio per fingerprint, same total; check chunk timing
  (`*.parts/`, no chunk after 11.3 h) still works.
- Not a fair EER comparison with ECAPA or lab 4 on 5 s test clips: report the gap, and if needed later the
  full-scale controls (weights only, no-STDP co-activation, backend seeds) on the same windows.

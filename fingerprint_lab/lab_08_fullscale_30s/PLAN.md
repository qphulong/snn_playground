# F_sparse24x3 on 30 s windows at full scale: launch plan (2026-11-20)

User (2026-11-20): "ok agree with the name, commit lab 7 and prepare lab 8, plan the launch and wait for my go".
Every push, launch, download and upload needs the user's go. Protocol = lab_06 `JOINED_FULLSCALE.md` (15 s windows,
EER 0.0721); **only the window changes: 3 pieces -> 6 pieces.**

## Why

Screen (lab_07 `DIARY.md`, 2026-11-19), the same trio on longer stretches of a session's audio:

| clip | trio MLP | trio LDA |
|---|---|---|
| 15 s (J15, 3 pieces) | 0.1481 | 0.1529 |
| 30 s (L30, up to 6 pieces) | 0.1385 ± 0.0033 | 0.1367 |

Lab 6's full scale on 15 s windows: best 0.0721, mean ep 10-39 0.0733, final 0.0723, rank-1 0.806; shuffled 0.1608,
gap 0.0887; leak check clean.

## What changes (only this)

| | lab 6 (v86 / v87) | this plan |
|---|---|---|
| one fingerprint = | window of 3 consecutive pieces, up to 15 s | **window of 6 consecutive pieces, up to 30 s** |
| per session | up to 3 windows | **up to 2 windows** (see "choice of k") |
| windows / pick rule | non-overlapping in file order, first k of a crc32(person/session) permutation | same |

Kept: F_sparse24x3 (routing seeds 0, 1, 2, all three networks together on the same currents), 80 zca20 inputs, zca
calibration, 16 passes, snapmean from pass 8, 20 Hz, 8 s cap per piece, all of VoxCeleb2 (31 shards, train) and
VoxCeleb1 (7 shards, eval), 1 augmented copy per window on VoxCeleb2, backend settings of v86 / v87, same 8 accounts
and the same account/shard map. Code = lab_06's full-scale scripts copied unchanged (`--window 6` already supported).

## The data (counted 2026-11-20 on local VoxCeleb1, all 7 shards)

| | fingerprints | pieces (= compute) | mean pieces / fp | windows with all 6 pieces |
|---|---|---|---|---|
| lab 6: w3, k3 | 47,549 | 121,616 | 2.56 (about 12.8 s) | 72% (of 3) |
| w6, k1 | 22,496 | 86,355 | 3.84 | 37% |
| **w6, k2 (plan)** | **33,055 (0.70x)** | **139,436 (1.15x)** | **4.22 (about 21 s)** | **48%** |
| w6, k3 | 39,123 | 171,918 (1.41x) | 4.39 | 53% |

**Honest length:** VoxCeleb1 sessions are short (median 6 pieces), so the "30 s" windows hold **about 21 s on
average** and only half are full; lab 6's "15 s" held about 12.8 s. So this is about 1.65x the audio per fingerprint,
not 2x. The paper must report mean lengths, not the nominal 30 / 15 s. (Screen cache_j6x8000: mean 22.2 s, 55% full:
close.)

**Choice of k (my call, the user can change it):** k = 2. Compute 1.15x lab 6 (largest vox2 session about 8.2 h x 1.15
= about 9.4 h, inside the 11.3 h stop). k = 3 adds only 6,000 eval rows and about 1.4x compute (about 11.6 h: over the
stop, needs shard splits = about 70 sessions). k = 1 is cheaper but leaves 33% fewer training rows.

## Local smoke (done 2026-11-20)

vox1 dev_07, 40 windows, w6 k2, the three networks together, lab 6's 15 s exc_scale: 72 s on 4 workers, 0 failed;
`verify_outputs.py` ALL OK (picks identical to a local enumeration, longest 30.02 s, mean 19.2 s); hidden
20.8-21.5 Hz with the 15 s exc_scale, so exc_scale is recalibrated on 30 s windows in the Kaggle smoke (as lab 6 did
for 15 s).

## Rules (proposed; the user fixes them before step 3)

Longer test clips make verification easier for any system, so the comparison is against lab 6 (15 s):

- real best EER < 0.0721, and mean ep 10-39 < 0.0733, final < 0.0723;
- gap shuffled - real (best) > 0.0887 (lab 6's), so the weights still carry more than the rates on longer clips;
- leak check clean.

Open for the user: is the gap rule kept (lab 6 missed its own and it was accepted), and does a win need a margin (one
backend seed per run; see option B).

## Steps

| # | Step | Where | Cost | Go? |
|---|---|---|---|---|
| 1 (done) | Folder, lab 6 scripts copied, window counts, local smoke, draft schedule (`kernels/schedule_W6_draft.json`, 38 rows, k 2, placeholder times; dry run builds all 38) | Local | | |
| 2 (done) | Commit (else the notebook labels read `+dirty`) | Local | | |
| 3 (done) | **Kaggle smoke**: qphulong `snnfp-vox2-s31-k2w6-smoke` (built, not pushed), vox2 s31, 200 windows + aug, 3 networks together, exc_scale null -> calibrated on 30 s windows of shard01. Gives the 3 exc_scale values (`fix_exc.py --to exc_w6`), the time per window and the vox2 window lengths | qphulong CPU | about 30-40 min | **user** |
| 4 (done) | Extraction wave: 38 sessions on 8 accounts (`launch.py --schedule kernels/schedule_W6.json --per-session 2 --window 6 --together --versions F_sparse24 F_sparse24_s1 F_sparse24_s2 --calibration calibration/exc_w6/*.json`), `--dry-run` first | Kaggle CPU | largest shard about 9.4 h, about 250 session-hours; split shards only if the smoke says > 10 h | **user** |
| 5 (done) | Download (`fetch_outputs.py --set W6`, session map added after the launch), `verify_outputs.py` | Local | about 6 GB (0.70x lab 6's 8.3 GB) | **user** |
| 6 | Upload as a new version of the fingerprint dataset (user) | User | | user |
| 7 | Backend smoke, real + shuffled `--smoke` in one T4 session (RAM expected about 7 GB, lab 6 9.0) | T4 | about 30 min | **user** |
| 8 | Backend real and `--shuffle-weights`, 40 epochs, settings = v86 / v87 | T4 | about 1-1.5 h each | **user** |
| 9 | `leak_check.py --join` | Local | small download | **user** |

## Option B (user's call): backend seeds

The 30 s vs 15 s difference may be small (screen trio: -0.0096 MLP, -0.016 LDA). With one backend seed per run a real
gain can look like a tie, or the reverse. Two more backend seeds for v86 (15 s, data already uploaded) and for the 30 s
real run = 4 more T4 runs of about 80 min each, run in parallel with step 8. This would also close the
"one seed per full-scale run" limitation of the 2026-11-19 report.

## Risks to watch

- **VoxCeleb2 sessions may be longer or shorter** than VoxCeleb1: changes time and length; the smoke and each
  session's own estimate show it before the wave.
- **Fewer rows** (0.70x) for the backend: works against us; a win would be stronger.
- **Mixed lengths:** 52% of windows are short (1-5 pieces), more than lab 6's 28%.
- **30 s audio per fingerprint in a session:** chunk timing (no chunk after 11.3 h) with 2000-row chunks is about
  2000 x 4.2 pieces x 0.43 s / 4 workers = about 15 min per chunk: fine.
- Kaggle mount errors on `vox1-voices` (lab 4 / 6): relaunch that session.

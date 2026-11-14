# lab_06 diary

## 2026-11-12 — lab opened, night 1 prepared (waiting for the user's go)

User: "ok open lab 6 and prepare, wait for my go", after lab_05 closed not positive. Copied lab_05 code @ 138c09f.
Ideas after the user's feedback on the proposal list:
- frame-level weight sequence: dropped (user: a reviewer would say STDP reacts to small fluctuations, not learning);
- plastic hidden-to-hidden synapses: approved;
- fixed-total normalisation: user "i thought we did use normalization all along"; checked: yes, the column cap already
  binds (column sums 5.905-5.907 vs cap 5.907 on a clip), so a fixed total changes almost nothing -> dropped;
- learned routing from a corpus: dropped ("a little sus");
- full-scale controls (weights only, no-STDP co-activation, backend seeds): at the end, when the EER is acceptable;
- user's ideas: clip length x passes x clips per session; fixed routes learned from ONE person.
- User: run everything on the 24x3 network (F_sparse24, routing seeds 0/1/2 joined), not H 120 (too expensive).

Facts found while preparing:
- The screen clips are about 5 s (cache median 4,992 ms), not 8 s: the local VoxCeleb1 audio is itself cut at about
  5 s (ffprobe: median 4.99 s, max 5.06 s). `MAX_MS = 8000` in screen.py has no effect. Full scale uses up to 8 s.
  So the screen can only test shorter clips. Re-encoding the audio at 5 s reproduces cache/zca20 exactly.
- The encoder normalises each clip by its own level, so a short clip must be re-encoded (`build_cache_len.py`).

Code (defaults unchanged): network.py `norm_fixed`, snapmean of hidden->hidden weights; fullwta.py lets parameters
switch on hidden->hidden STDP; wta_screen.py `cache=`, `ms=`, `init=routes<TAG>`, lateral readout; join_heads.py
`run@lat` / `run@both`; new make_routes.py, build_cache_len.py, run_night1.sh, NIGHT1_PLAN.md.

Checks:
- **b0 reproduces lab_05 exactly** with the changed code (every reader number, exc_scale 22.597, health identical;
  550 s). runs/wta_b0.npz is the night's b0.
- One-clip check: lateral STDP x0.25 spreads the inhibition 0.83-1.18 (mean 1.00), rate unchanged; norm_fixed
  leaves the column sums at the cap.
- Routes from one person (`make_routes.py`, log `results/logs/make_routes.log`), held-out speakers = 451 eligible
  VoxCeleb1 dev speakers outside the split, 20 clips each (about 100 s), 16 passes, top 8 per neuron:
  pure learning COLLAPSES (neuron cosine 0.985-0.990, strong-set overlap 0.44-0.56 vs random 0.10, 27-37 of 80
  inputs used); stronger inhibition while learning (2/4/8) does not help (cosine 0.99). Refined (the person reshapes
  a random routing: F_sparse24 learning, top 8 of the plastic part): cosine 0.905-0.925, overlap 0.25-0.41, 45-51
  inputs used, 3.5-4.1 of 8 routes kept from the seed. Saved: uA1-3 (pure, people 0-2), rA1-3 (refined, people 0-2,
  seeds 0/1/2), rB1-3 (refined, people 3-5, seeds 0/1/2).

Plan: `NIGHT1_PLAN.md` (routes from one person: 2 refined trios + 1 pure trio; lateral STDP x0.25 and x1; clip length
1.5/2.5/3.5 s at 16 passes and 1.5/2.5 s at 32 passes). 31 runs, about 7.5 h. Pass rules fixed in the plan.

## 2026-11-12 — night 1 launched (user: "commit lab 6, then go")

Committed cf20f43. `run_night1.sh` started 22:41 (detached; heartbeat `results/logs/night1_heartbeat.log`), b0 skipped
(done), b1 first. Expected end about 06:00-06:30.

## 2026-11-13 — night 1 results (finished 04:46, all 31 runs + joins exit 0)

Reference reproduced: b1 0.2085 / 0.2633, b2 0.2074 / 0.2648, base join MLP 0.1988 / LDA 0.2429 (= lab_05 exactly).

Test 1, routes from one held-out person — **NO PASS** (rule: both refined trios MLP <= 0.196 or LDA <= 0.2379).

| trio | singles MLP | singles LDA | join MLP | join LDA |
|---|---|---|---|---|
| random (base) | 0.2071-0.2085 | 0.2631-0.2648 | 0.1988 | 0.2429 |
| rA refined (people 0-2) | 0.2089-0.2142 | 0.2652-0.2758 | 0.2021 | 0.2510 |
| rB refined (people 3-5) | 0.2087-0.2126 | 0.2619-0.2700 | 0.2001 | 0.2448 |
| uA pure (collapsed, control) | 0.2120-0.2169 | 0.2808-0.2850 | 0.2053 | 0.2583 |

Refined = random or slightly worse; pure is worse (collapse costs, as expected). Routes from one person do not help.

Test 2, plastic hidden->hidden synapses — **NO PASS** (rule: `_both` MLP <= 0.196 or LDA <= 0.2379).

| STDP on inhibition | `_w` (input->hidden) | `_lat` (hidden->hidden, 1,656) | `_both` |
|---|---|---|---|
| x0.25 | 0.1970 / 0.2438 | 0.3130 / 0.3521 | 0.2100 / 0.2548 |
| x1 | 0.1992 / 0.2465 | 0.3072 / 0.3527 | 0.2108 / 0.2515 |

(MLP / LDA.) Plastic inhibition does not hurt the input weights (`_w` ties base). Hidden->hidden alone holds some
identity (0.31, singles 0.34-0.35) but far less, and adding it to the weights makes the join WORSE (0.210).

Test 3, clip length x passes (measurement):

| length | singles MLP | weights vs input (MLP) | join MLP | join LDA |
|---|---|---|---|---|
| 1.5 s | 0.2833-0.2876 | +0.004-0.008 | 0.2775 | 0.3396 |
| 2.5 s | 0.2472-0.2507 | +0.011-0.014 | 0.2362 | 0.3033 |
| 3.5 s | 0.2248-0.2274 | +0.022-0.025 | 0.2179 | 0.2735 |
| 5 s (base) | 0.2071-0.2085 | +0.028-0.029 | 0.1988 | 0.2429 |
| 1.5 s, 32 passes | 0.2831-0.2887 | +0.003-0.008 | 0.2730 | 0.3408 |
| 2.5 s, 32 passes | 0.2453-0.2508 | +0.011-0.016 | 0.2434 (one net 0.2539) | 0.3052 |

EER still falls from 3.5 to 5 s (MLP -0.019, LDA -0.031 over 1.5 s; LDA about linear in length), and the STDP gain over
the input grows with length (1.5 s: below the +0.01 yardstick). Doubling the passes changes nothing (within noise).
=> length is a lever, passes are not. Past 5 s needs longer audio (joined utterances of one session, or full scale 8 s).

## 2026-11-13 — night 2 prepared (waiting for the user's go)

User: "commit result into diary, then prepare the joined-utterance screen". New `build_cache_join.py`: a clip = its
utterance + the next utterances of the same session, back to back (no repetition; the split's other picked utterance
goes last). Checks: 1 whole piece reproduces cache/zca20 exactly (10/10 clips); 3 pieces give 12.8-15.0 s. Clips with
all pieces: 2 pieces train 0.83 / test 1.00, 3 pieces train 0.72 / test 0.87. Same-session pairs are never scored, so
shared audio inside a session cannot leak. Plan `NIGHT2_PLAN.md`: J10 (2 utterances), J15 (3), J5v (2 x 2.5 s, variety
control), 9 runs, about 5 h; rule: J10 trio MLP <= 0.190 or LDA <= 0.2329 confirms the length lever.

## 2026-11-13 — joined-utterance screen results (user: "we dont do the night thing anymore", run by day)

Ran 09:19-13:04, all caches, 9 runs and 3 joins exit 0. Caches: j2x8000 median 9.98 s (mean 9.27, 0.896 with both
pieces), j3x8000 median 14.98 s (mean 13.09, 0.779 with all three), j2x2500 median 5.00 s (mean 4.74).

| clips | singles MLP | singles LDA | weights vs input (MLP) | trio MLP | trio LDA |
|---|---|---|---|---|---|
| 5 s, 1 utterance (base) | 0.2071-0.2085 | 0.2631-0.2648 | +0.028-0.029 | 0.1988 | 0.2429 |
| 5 s, 2 x 2.5 s (J5v) | 0.1929-0.1992 | 0.2400-0.2583 | +0.024-0.030 | 0.1912 | 0.2340 |
| about 10 s, 2 utterances (J10) | 0.1651-0.1720 | 0.1933-0.1988 | +0.034-0.040 | **0.1640** | **0.1806** |
| about 15 s, 3 utterances (J15) | 0.1519-0.1560 | 0.1658-0.1762 | +0.049-0.054 | **0.1481** | **0.1529** |

- **Length lever CONFIRMED** (rule: J10 trio MLP <= 0.190 or LDA <= 0.2329): J10 0.1640 / 0.1806, J15 0.1481 / 0.1529.
  Still improving at 15 s, more slowly (MLP -0.035 from 5 to 10 s, -0.016 from 10 to 15 s); LDA gains more than MLP
  and nearly catches it at 15 s.
- **Variety control**: J5v trio is 0.008 (MLP) / 0.009 (LDA) better than the reference at the same length -> beyond the
  0.004 band, so part of the gain is varied content. At 10 s it is about a quarter of the gain (J5v -> J10 still
  -0.027 MLP / -0.053 LDA from length alone).
- The STDP gain over the input keeps growing with length (+0.029 at 5 s -> +0.05 at 15 s): longer clips help the
  plastic weights more than the input rates.
- Joining three networks adds less as clips grow (best single vs trio: 5 s 0.207 -> 0.199; 15 s 0.152 -> 0.148).
- Caveat: screen only. Full scale uses 1 utterance per session up to 8 s; joining utterances there needs a new
  extraction. J5v MLP seeds spread (0.185-0.1985).

Correction (2026-11-13, user): the local and Kaggle VoxCeleb audio are NOT utterances but ~5 s pieces cut in order
from each session's concatenated utterances (`util_scripts/clean_vox1.py` / `clean_vox2.py`, trailing piece < 2.5 s
dropped). So "joined utterances" above = consecutive pieces = one continuous 10 / 15 s stretch of the session, and
J5v = the first 2.5 s of two consecutive pieces (two stretches 5 s apart), not two different utterances: its 0.008
gain is "spread-out audio", a weaker reading of "variety". Full scale also uses these 5 s pieces (k 8 random pieces
per session), so the screen's 5 s matches the full scale's clip length.

## 2026-11-13 — full-scale plan on 15 s windows (user: "ok 3 pieces, 3 windows, keep the trio, write the plan")

`JOINED_FULLSCALE.md`: F_sparse24x3, one fingerprint = 3 consecutive pieces (about 15 s), up to 3 non-overlapping
windows per session, same pick rule; VoxCeleb1 count: 0.41x the fingerprints of lab 4, 1.07x the compute. exc_scale
recalibrated once on 15 s windows in the Kaggle smoke (screen: about 4% higher than on 5 s). Rule: gap > 0.094,
real best < 0.0971, leak check clean. Nothing coded or pushed yet.

## 2026-11-13 — 15 s windows: code and local smoke (user: "go step 1 and 2, wait permission for step 3")

Code (`--window 0` default = lab 4): `fullscale.py --window W` (enumerate_shard groups a session's pieces into
non-overlapping windows of W consecutive pieces, same seeded pick over windows, label `person/session/w<first>-<last>`,
`load_entry` joins the pieces; a shipped calibration with exc_scale null is calibrated on windows), `verify_outputs.py`
(T_ms up to W x max_ms, window labels, local picks with the window), `build_kaggle_notebook.py` / `launch.py`
(`--window`, CHUNK 2000 / W, estimate scaled by pieces per row, slug suffix `w3`, label `w=3`).

Local checks (scratchpad; vox1 dev_06 stands in for the training shard):
- window 0 = lab 4: enumerate_shard identical to the committed code on dev_07 (k 1: 934 rows, k 8: 4,879 rows).
- windows on dev_07 (k 3, W 3): 1,984 rows, <= 3 per session, all consecutive and aligned to pieces 1, 4, 7, ...;
  2.55 pieces per window (all of vox1: 2.64).
- extraction, 3 networks together, 40 windows + 1 aug copy: verify ALL OK, picks identical to a local enumeration,
  0% silent, hidden 21.1-21.4 Hz, longest 15.04 s, every kind of augmentation on the joined window.
- cost: per audio second the same as single pieces (profile on 90 s of audio: 127 vs 132 ms; chunk of 300 windows:
  0.24 s per audio second = pieces' 0.244). The 0.314 of the 40-row smoke was idle workers at the end of tiny chunks.
  So the compute stays about 1.07x lab 4; the Kaggle smoke checks it on vox2.
- backend (`--join`, real and `--shuffle-weights`, 2 epochs CPU) on 300 train / 150 eval windows: loads, rows
  match across the 3 networks, both run (numbers meaningless on 5 speakers).
- Kaggle smoke notebook built into the scratchpad only (vox2 s31, limit 200, null exc jsons -> shard01 attached for
  the windowed exc calibration): window options present, estimate cell compiles. Not pushed.

## 2026-11-13 — Kaggle smoke on 15 s windows passed; step 4 prepared (user: "go step 3", then "yes download, then prepare step 4")

qphulong `snnfp-vox2-s31-k3w3-smoke` v1 (code@754dd5b; vox2 s31, 200 windows x 2, 3 networks together, exc_scale
calibrated on windows from shard01): COMPLETE in 15 min, 400/400. Downloaded to `outputs_smoke_w3/` (gitignored):
verify ALL OK, hidden 19.7-19.9 Hz, silent <= 0.02%, longest 15.36 s, shipped fullscale.py = committed.
- Time: 408 s per 400 fingerprints at 2.40 pieces per window = 0.43 s per piece (lab 4 smoke: 182 s per 400 single
  pieces = 0.46) -> per audio second the same as lab 4; the wave costs about the pieces ratio (VoxCeleb1: 1.07x).
- exc_scale on windows: seed 0 23.2378 (lab 4 21.6696), seed 1 22.9153 (21.3689), seed 2 22.9153 (21.6696); about 6-7%
  higher, as on the screen. Written by `fix_exc.py --to exc_w3` into `calibration/exc_w3/` (lab 4's `exc_fixed/` kept).
- Step 4 prepared, not pushed: `kernels/schedule_W3_draft.json` = lab 4's F3 rows (same 8 accounts / 38 shards),
  per_session 3; launch dry run OK; notebooks ship the exc_w3 jsons, CAL_ROOT shipped (shard01 not attached),
  k=3 w=3, aug 1 on vox2 / 0 on vox1, label code@754dd5b (clean). The times in the draft are placeholders.

## 2026-11-14 — 15 s window wave: all 38 COMPLETE, downloaded, verify ALL OK (user: "commit and go", "download them all")

Launch 2026-11-13 15:33-16:10 (`kernels/launch_W3.log`, code@754dd5b, exc_w3 shipped), 38 pushes, no halts, no reruns.
Sessions: vox1 0.6-2.9 h (dev_07 is small: 1,984 windows), vox2 2.9 to about 8.2 h (shard16 slowest, done about 23:44),
all inside the 11.3 h stop, every one `unfinished: []`, 0 failed fingerprints. Download (`fetch_outputs.py --set W3`,
`outputs_w3/`, gitignored): 38 folders, 114 npz, 8.3 GB. `verify_outputs.py` (`results/logs/verify_W3.log`): **ALL OK**,
114/114 files without problems, calibration identical in all 38 folders for all 3 seeds, picks identical to a local
enumeration on vox1 dev_06 (7,732) and dev_07 (1,984).

| | rows | clean | sessions | speakers | mean clip | hidden |
|---|---|---|---|---|---|---|
| vox2 (train) | 635,050 | 317,525 | 150,480 | 6,112 | 12.74 s | 20.25-20.89 Hz |
| vox1 (eval) | 47,549 | 47,549 | 22,496 | 1,251 | 12.59 s | 20.36-20.81 Hz |

vox1 rows = exactly the plan's count (47,549); 0.0% silent everywhere.

## 2026-11-14 — dataset uploaded (user); backend smoke prepared

The user uploaded the 114 window npz (flattened by hard links into `outputs_w3_flat/`) as a NEW VERSION of
`qphulong/vox1and2-fingerprints-tripletstdp` (02:29 UTC). Checked: status ready, 114 files, names and byte sizes equal
to the local files, 8.85 GB. The latest version holds only the window files; lab 4 / lab 5 files live in its older
versions (pin a version to rerun them).

Backend smoke built, not pushed: `kernels/qphulong__ann-backend-triplet-fingerprints`, two runs in one T4 session,
`--version F_sparse24 --join F_sparse24_s1,F_sparse24_s2 --smoke` and the same with `--shuffle-weights` (lab 4 v77
was real only), no memmap; label code@ee59def.
Local copies deleted after the upload was checked (user: "clean the local dataset first"): `outputs_w3/` (38 folders,
8.3 GB) and `outputs_w3_flat/` (hard links). Kept `outputs_smoke_w3/` (5 MB, the smoke output that fixed exc_w3). The
leak check (step 9) will need the 21 vox1 files again (about 0.6 GB) from the dataset.

## 2026-11-14 — backend smoke on 15 s windows passed (user: "commit and push the smoke")

qphulong `ann-backend-triplet-fingerprints` v85 (code@4b5689a, real + shuffled `--smoke` in one T4 session): COMPLETE in
4 min. 38 files per network found, all vox1 rows match across the 3 networks; loaded in 20 s; train 635,050 rows
(smoke: 40,000), eval 47,549 rows / 1,251 speakers / 22,496 sessions; W (4, 20, 72). **Peak RAM 9.0 GB** (lab 4: 20.6),
no memmap. **37 ms/step, about 1.5 min per full-data epoch** (2,480 steps; lab 4 had about 2.5x the rows) -> 40 epochs
about 1-1.5 h per run with eval. Smoke EERs (2 epochs on 40k rows, not a result): real 0.1806, shuffled 0.2179.

## 2026-11-14 — full backend on 15 s windows: real 0.0721, shuffled 0.1608, gap 0.0887 (user: "push 2 full be runs")

qphulong `ann-backend-triplet-fingerprints` v86 (real) / v87 (`--shuffle-weights`), code@5b291b8, settings = v78 / v79,
40 epochs each, both COMPLETE in 79 min, peak RAM 9.6 / 9.7 GB.

| run | best (epoch) | mean ep10-39 | final | rank-1 best |
|---|---|---|---|---|
| **v86 real, 15 s windows** | **0.0721** (22) | **0.0733** | **0.0723** | 0.806 |
| v87 shuffled, 15 s windows | 0.1608 (5) | 0.1719 | 0.1783 | 0.427 |
| lab 4 v78 real, 5 s pieces | 0.0971 (32) | 0.0995 | 0.0977 | 0.671 |
| lab 4 v79 shuffled, 5 s pieces | 0.1909 (5) | (collapsed) | (collapsed) | 0.334 |

Rule (JOINED_FULLSCALE.md, fixed before running):
- real best < 0.0971 (and mean / final below lab 4's): **YES** (0.0721 / 0.0733 / 0.0723; -0.025 on best).
- gap shuffled - real (best) > 0.094: **NO**, 0.0887 (lab 4 0.0938; -0.005).
- leak check: not run yet.
=> By the fixed rule NOT a pass: the 15 s windows lower the EER a lot, but the rates-only control improved almost as much
(0.1909 -> 0.1608, -0.030) as the real run (-0.025), so the weights' extra share did not grow in EER points. Relative to
the control it did (real / shuffled 0.51 -> 0.45). The screen's growing "weights vs input" gain did not carry over to
the backend gap. One backend seed per arm; seed noise at full scale is not measured (a 0.005 shortfall may be inside it).
Also: test clips are longer, so 0.0721 is not comparable with 5 s results (ECAPA etc.).
User decision (2026-11-14): accept the 15 s windows as an EER improvement and let the 0.0887 gap slide; lab 4 will not
be reported to reviewers. Plan: keep pushing the EER down, report the best system, and report ablations (on the
same setup) for the paper. The lab 4 test-audio-matched comparison (averaging 3 x 5 s embeddings) is dropped.

## 2026-11-14 — leak check on 15 s windows: CLEAN (user: "commit, then run the leak check")

Data in `leak_data/` (gitignored): the 21 vox1 npz from the dataset (sizes = the uploaded files, 597 MB) and the v86 /
v87 best checkpoints (v86's shipped ann_backend.py = local). `leak_check.py --join` (CPU, 9.5 min) ->
`results/leak_check_w3.json`, log `results/logs/leak_check_w3.log`. 47,549 rows, 1,251 speakers, chance 0.163.
- A. shard decoding on held-out speakers: input rates 0.162, hidden rates 0.169, weights 0.164, input+hidden 0.161,
  embeddings 0.164 (real and shuffled) -> all at chance: no session signature.
- B. re-scoring reproduces Kaggle (real 0.0721, shuffled 0.1610 vs 0.1608). Real: all 0.0721, same-shard impostors
  0.0731, cross-shard 0.0719; shuffled 0.1610 / 0.1632 / 0.1606 -> cross-shard pairs are not easier: no leak.
Per shard (real) 0.066-0.082. So the 15 s window system's 0.0721 stands as clean.
Local `leak_data/` (21 vox1 npz + v86/v87 checkpoints, 0.6 GB) deleted after the check (user).

## 2026-11-14 — lab CLOSED, positive (user: "close it, delete the caches and commit")

Result: a new best system, F_sparse24x3 on 15 s windows (3 consecutive ~5 s pieces, <= 3 per session).

| full scale (vox1 dev, 1,251 speakers) | best | mean ep10-39 | final | rank-1 |
|---|---|---|---|---|
| **15 s windows, real (v86)** | **0.0721** | **0.0733** | **0.0723** | **0.806** |
| 15 s windows, shuffled weights (v87) | 0.1608 | 0.1719 | 0.1783 | 0.427 |
| lab 4, 5 s pieces, real (v78) | 0.0971 | 0.0995 | 0.0977 | 0.671 |

- The pre-set rule passed on real EER and the leak check (clean), and MISSED on the gap: 0.0887 vs 0.094. The user
  accepted the improvement and let the gap slide; the paper reports the best system plus its own ablations.
- Screen: routes learned from one person NO PASS; plastic hidden->hidden synapses NO PASS; clip length is the lever
  (trio 1.5 s 0.2775 -> 5 s 0.1988 -> 10 s 0.1640 -> 15 s 0.1481; more passes add nothing; STDP gain over the input
  grows with length).
- Lessons: STDP needs time (more NEW audio helps, replaying does not); with longer audio the rates-only control
  improves almost as much as the real run, so the weights' share stays about steady.
- Open (for later, user decides): ablations of the best system (weights only, rates only, no-STDP co-activation,
  backend seeds); windows longer than 15 s (the screen curve had not flattened); test-clip length is part of the gain
  and is not separated.

Cleanup: screen caches deleted (cache_1500 / 2500 / 3500, cache_j2x2500 / j2x8000 / j3x8000, cache_ref; about 16 GB).
Rebuild with `build_cache_len.py` / `build_cache_join.py` / `make_routes.py`. Kept: `runs/` (screen npz, 1.2 GB),
`outputs_smoke_w3/` (5 MB), the `cache` link to lab_01.

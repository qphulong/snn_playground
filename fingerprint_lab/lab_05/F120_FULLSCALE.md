# F_sparse120 at full scale: plan (2026-11-08)

User's order (2026-11-08): 1. commit; 2. local code and smoke test; 3. Kaggle smoke push, and use its log to
estimate the time and decide whether to split (user prefers all 38 shards in one go, unsplit); 4. backend memory:
option A (memmap). Nothing pushed yet.

User (2026-11-08): "i think we should go full scale on the first seed of 1 120 network". Every push, launch and
download needs the user's go. Protocol as lab_04 `FULLSCALE_PROTOCOL.md` / `F3_FULLSCALE.md`.

## What it is

One network: F_sparse24 with H 120, inhibition 0.1933 (total about 23), routing seed 0 (= screen run `sp120`).
Everything else unchanged: 80 zca20 inputs, 75% fixed sparse routing (k 8, weak 0.05), triplet STDP lr 0.25,
tau_vth 2 s, vth_jump 0.05, 16 passes, snapmean from pass 8, hidden 20 Hz. Fingerprint 120 x 80 = 9,600 numbers.
New variant `F_sparse120` in `snnfp/variants.py` (one line, H and inh changed). Same clips (k 8, 1 aug copy) as lab 4.

Screen: mlp 0.1959 (this seed), 0.1966 mean of 3 routings, lda 0.2371; F_sparse24x3 screen 0.1988 / 0.2429.

## To count as better than F_sparse24x3 (fixed before running)

- Real beats 0.0971 best (and mean / final of v78).
- Gap shuffled - real at least 0.094 (v78/v79).
- Leak check clean.

## Cost (from screen timing: sp120 2307 s vs F_sparse24 381 s for the network = 6.1x)

lab 4: encoding 65%, one H 24 network 35% of a fingerprint. H 120: 0.65 + 0.35 x 6.1 = about 2.8x F_sparse24,
about 1.6x the F_sparse24x3 wave (7.3 h largest shard, 204 session-hours).
- **Largest shard about 12 h by this estimate: over the 11.3 h stop.** Decided by the Kaggle smoke timing (step 2). Only if needed: split every shard estimated over 9 h into two
  sessions (first half / second half of its sessions, same pick rule), so about 60-70 sessions of at most about
  7 h, about 330 session-hours on 8 accounts. Needs a small `--part 1/2` option in `fullscale.py`.
- Output about 36 GB (5/3 x the 21.7 GB of F3). Local disk free 781 GB.

## Main risk: backend RAM

F3 (72 x 80) used 18.0 GB train + 1.3 GB eval, peak 20.6 GB. 120 x 80 is 5/3 of that: about 30 GB train,
= the whole T4 session RAM. Will not fit as is. Options:
- **A (user chose A, 2026-11-08):** backend reads the training weights from a memory-mapped file on disk, no workers (the old
  leak came from memmap + persistent workers). Keeps the data and protocol identical; maybe slower per step.
- B: fewer training clips per session (k 5 instead of 8): fits, but changes the comparison with lab 4.

## Steps

| # | Step | Where | Cost |
|---|---|---|---|
| 0 | Commit lab 5 code (else labels read `+dirty`) | Local | user's OK |
| 1 | Add `F_sparse120`, `--part`, backend memmap; local smoke (extraction, verify, backend real + shuffled) | Local | about 1 h |
| 2 | Kaggle extraction smoke vox2 s31, 200 utterances; ship its exc_scale (fix_exc.py) | qphulong CPU | about 20 min |
| 3 | Smoke done (279 s / 400 fp, x1.53 of F3). User: split every shard in two -> two waves of 38 halves (`schedule_F120_w1/w2`) | Kaggle CPU | about 6 h per wave |
| 4 | Download, verify | Local | about 36 GB |
| 5 | Upload as one dataset (user) | User | |
| 6 | Backend smoke: RAM, ms/step | T4 | about 30 min |
| 7 | Backend real and `--shuffle-weights`, 40 epochs, as v78 / v79 | T4 | about 3-5 h each |
| 8 | `leak_check.py` | Local | small download |

## Result (2026-11-11): tie, not a win; lab closed 2026-11-12

v83 real 0.0965 (ep 20) / mean ep10-22 0.0985 / final 0.0965; v84 shuffled best 0.1932; gap 0.097. Beats the
rule on paper by 0.0006 only, runs cut at 23/24 of 40 epochs by `--stop-at` (about 29 min per epoch from memmap
disk reads), leak check not run. Read as a tie with F_sparse24x3. See `DIARY.md`.

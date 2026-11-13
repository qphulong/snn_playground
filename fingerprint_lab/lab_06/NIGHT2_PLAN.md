# lab_06 night 2 — longer clips by joining utterances (waiting for the user's go)

User, 2026-11-13: "commit result into diary, then prepare the joined-utterance screen".

Why: night 1 showed clip length is the one lever left. Trio MLP 1.5 s 0.2775, 2.5 s 0.2362, 3.5 s 0.2179, 5 s 0.1988,
still falling at 5 s; the STDP gain over the input grows with length; more passes over the same clip add nothing.
The local VoxCeleb1 audio is cut at about 5 s, so a longer screen clip must join several utterances.

All networks F_sparse24 as night 1 (24 hidden, inh 1.0, 20 Hz, fixed part 75%, STDP x0.25, slow threshold, 16 passes,
snapmean from pass 8), routing seeds 0/1/2 joined. Reference b0+b1+b2: **MLP 0.1988, LDA 0.2429**.

## How a joined clip is made (`build_cache_join.py N_UTT PER_MS`)

- The clip's own utterance first, then the next utterances of the SAME session (sorted file order, wrapping round),
  each cut to PER_MS, up to N_UTT pieces, back to back. The split's other picked utterance in that session (test
  sessions have two) goes last, used only when nothing else is left.
- Too few utterances in the session -> a shorter clip, no repetition (night 1: replaying adds nothing).
- Same zca calibration, the encoder normalises the whole joined clip by its level; augmented test copies corrupt the
  joined clip (same seeds). Network calibration (20 Hz) is done on the joined calibration clips.
- Leak: same-session pairs are never scored (`evaluate.pair_scores`), so audio shared by two clips of one session
  cannot reach the EER. Different sessions never share audio.
- Check (done): 1 piece, whole utterance reproduces cache/zca20 exactly (10 of 10 clips); 3 pieces give 12.8-15.0 s.

| trio | clip | pieces | clips with all pieces (train / test) | runs |
|---|---|---|---|---|
| J10 | about 10 s | 2 whole utterances | 0.83 / 1.00 | 3 |
| J15 | about 15 s | 3 whole utterances | 0.72 / 0.87 | 3 |
| J5v | 5 s | 2 x 2.5 s (control) | 0.83 / 1.00 | 3 |

J5v has the reference's length but two utterances: it separates "more audio" from "more varied audio". If J5v beats the
reference, part of any J10/J15 gain is variety, not length.

## Rules (fixed before running)

- **Length lever confirmed** if the J10 trio reaches MLP <= 0.190 or LDA <= 0.2329 (about 2x noise / 0.01 below the
  reference). J15 then says whether it keeps going or flattens.
- J5v: within 0.004 (MLP) of the reference = variety alone adds nothing; clearly better = report the gain as variety.
- Not a full-scale result. At full scale clips are already up to 8 s (1 utterance per session); joining utterances
  there needs a new extraction, to be planned only if the screen confirms the lever.

## Cost

9 runs (night 1: about 2 min + 2.5 min per second of clip -> about 27 min at 10 s, 40 min at 15 s, 14 min at 5 s)
+ 3 caches (about 10-20 min each, 4.4 / 6.6 / 2.2 GB on disk, gitignored) + 3 joins: **about 5 h**.
Order: J10, J15, J5v. Script `run_night2.sh` (heartbeat `results/logs/night2_heartbeat.log`, restartable).

# lab_06 — different methods on the F_sparse24 trio

Opened 2026-11-12 by the user, after lab_05 closed with a result that was not positive (F_sparse120 at full scale
0.0965 = a tie with lab_04 F_sparse24x3 0.0971). Lab 5 showed that more of the same (bigger, joined, slower
learning) stops at about the same level, so lab 6 tries different methods. User: work on the 24x3 network (120 is
unnecessarily expensive).

## Contents

- Code = lab_05 @ 138c09f (screen tools, full-scale tools, `snnfp/`, `calibration/`, `ARCHITECTURE.html`,
  `FULLSCALE_PROTOCOL.md`). `kernels/`, `results/logs`, the lab_05 run scripts and plan files were not copied.
- `results/baseline_lab05/`: b0/b1/b2 and sp120 screen jsons, `join_base.json` (0.1988 / 0.2429).
- `results/split.json` (the screen split), `cache` -> `../lab_01/cache` (clips about 5 s), empty `runs/`.

## lab_06 code changes

- `snnfp/network.py`: `norm_fixed` (scale every column to the cap, also up; default 0 = unchanged) and the snapmean
  of the hidden->hidden weights (`w_inh_mean`). Defaults reproduce lab_05.
- `snnfp/fullwta.py`: parameters may switch on hidden->hidden STDP.
- `wta_screen.py`: `cache=` (other feature cache), `ms=` (cut clips), `init=routes<TAG>` (routes from a file),
  lateral readout (feature sets `lateral`, `weights_lateral`; `Winh` in the npz).
- `join_heads.py`: `run@lat`, `run@both`.
- New: `make_routes.py` (routes learned from one held-out speaker), `build_cache_len.py` (cache at another clip length).
- New (night 2): `build_cache_join.py` (longer clips by joining utterances of one session).

## Status

**CLOSED 2026-11-14, positive.** New best system: F_sparse24x3 on 15 s windows, full-scale vox1 EER 0.0721 (best) / 0.0733 (mean) / 0.0723 (final), shuffled-weights ablation 0.1608 (gap 0.0887, rule 0.094 missed, accepted by the user), leak check clean. Screen caches deleted. See `DIARY.md`, `JOINED_FULLSCALE.md`.


Night 1 done 2026-11-13 (`NIGHT1_PLAN.md`, results in `DIARY.md`): routes from one person NO PASS, plastic hidden->hidden NO PASS, clip length is a lever. Night 2 prepared, waiting for the user's go: `NIGHT2_PLAN.md`, `run_night2.sh` (joined utterances, 10 / 15 s + 5 s variety control).
Joined-utterance screen done 2026-11-13: length lever confirmed (15 s trio 0.1481 / 0.1529 vs 5 s 0.1988 / 0.2429). Full-scale plan on 15 s windows: `JOINED_FULLSCALE.md` (waiting for the user's go).

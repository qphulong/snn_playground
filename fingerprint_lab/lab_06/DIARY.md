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

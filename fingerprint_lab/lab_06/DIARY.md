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

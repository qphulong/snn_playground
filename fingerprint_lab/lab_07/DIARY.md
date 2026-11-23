# lab_07 diary

## 2026-11-14 — lab opened; experiment 1 planned: the no-learning co-activation control (C0) on 15 s clips

User: "ok open lab 7 and run option 1". Code = lab_06 @ a4b3417 (README). Starting point = lab 6's best system,
F_sparse24x3 on 15 s windows: full-scale vox1 EER 0.0721, shuffled weights 0.1608.

**Why this first.** Labs 2-3 found that the converged STDP weights behave like a fixed statistic of the clip's input,
and on the 5 s screen a plain statistic of the input spikes — rates + zero-lag co-activation C0 (lab_02 step0) —
was close: lda C0 0.2137 beat every STDP network (trio 0.2429), mlp the trio won (0.1988 vs 0.2296). A reviewer will
ask whether STDP adds anything beyond C0. Never checked on 15 s clips or at full scale. This screen (local, no
Kaggle) decides whether the full-scale control is needed before more EER work.

**Setup** (`c0_control.py`):
- C0 = per clip, input spikes in 10 ms bins, each input neuron standardised over the clip, C0[i, j] = mean over bins
  of z_i z_j. Same input spikes the screen networks saw (B_hz20_in20 input layer, screen in_gain, same noise seed).
- Pair sets: `near` = pairs <= 5 bands apart (step0's 3,040, for reproduction); `all` = every pair once (3,160),
  the fair control for the fully connected network. Both with the 80 input rates.
- Trio = the stored lab_06 screen runs (J15_s0/1/2 on 15 s, b0/b1/b2 on 5 s), weights only, 5,760 numbers,
  exactly as `join_heads.py`.
- Readers: the screen's lda (PCA 200 dims per block for C0 and the trio, 100 for the rates) and mlp (3 seeds).
- 15 s clips: `build_cache_join.py 3 8000` rebuilds lab 6's deleted cache (3 consecutive ~5 s pieces).

**Validity checks** (must hold, else the numbers are not used):
1. Input spike counts equal the stored runs' `in_counts` (same clips, same input).
2. 5 s: `c0near_step0` reproduces step0 (lda 0.2137); the trio reproduces lab 6 (5 s 0.1988 / 0.2429,
   15 s 0.1481 / 0.1529).

**Reading rule** (fixed before the run; main comparison = trio vs `c0all`, on 15 s clips):
- Trio better by >= 0.01 EER on BOTH readers -> STDP clearly beats the no-learning control at 15 s; the full-scale
  control can wait for the ablation stage.
- Otherwise (C0 within 0.01, or better, on either reader) -> run the full-scale C0 control (option 2) before more
  EER work.
- Secondary: `trio_c0all` beats `c0all` by >= 0.01 on both readers -> the STDP weights hold identity C0 does not.
- The 5 s numbers are reported alongside (does the answer change with length?).

## 2026-11-14 — experiment 1 STOPPED after the 5 s part (user): outside the paper's claim

**User's correction, recorded.** The paper's claim is that STDP encodes audio into a vector that is useful for a
machine-learning task, shown on speaker verification. STDP is unsupervised: its weights are a function of the input
spikes and cannot hold information the input does not. So "does STDP beat a statistic of its own input" is not a
question the paper needs. C0 is just another function of the same input, and the comparison only says which encoding
a given reader finds easier to read, not which one holds more. The reading rule in the entry above was framed wrongly
on that point. The 15 s part was not run (the chained background job had also stopped without output when the
session restarted; its cache was never started) and will not be.

**5 s result** (`results/c0_L5.json`, log `results/logs/c0_L5.log`; features 44 s, readers about 6 min).
Validity checks all pass: input spike counts identical to the stored run b0 (max difference 0); `c0near_step0`
reproduces lab_02 step0 (lda 0.2137); the trio reproduces lab 6 (0.1988 / 0.2429).

| encoding of the clip (5 s screen) | numbers | lda | mlp (3 seeds) |
|---|---|---|---|
| input rates | 80 | 0.2952 | 0.2364 ± 0.0007 |
| rates + C0 near (<= 5 bands; lda PCA 100 = step0) | 3,120 | 0.2137 | (= next row) |
| rates + C0 near (lda PCA 200) | 3,120 | 0.2206 | 0.2296 ± 0.0045 |
| rates + C0 all pairs | 3,240 | 0.2048 | 0.2098 ± 0.0053 |
| C0 all pairs alone | 3,160 | 0.2109 | 0.2150 ± 0.0008 |
| STDP trio weights (b0+b1+b2) | 5,760 | 0.2429 | 0.1988 ± 0.0039 |
| trio + rates + C0 all | 9,000 | 0.2019 | 0.1986 ± 0.0027 |

Reading (readability, not information): the MLP reads the trio a little more easily than the all-pairs table
(-0.011); the linear reader reads the table much more easily (+0.038 for the trio). Joining them is no better than
the better one alone under each reader (mlp 0.1986 vs 0.1988, lda 0.2019 vs 0.2048), so the two encode largely the
same thing, as expected for two functions of the same input. Side note: the all-pairs table is clearly better than
the near-pairs one used as the yardstick in labs 2-5 (mlp 0.2098 vs 0.2296). Not for the paper's main line; may go in a
discussion section if a reviewer asks why STDP.

Open items that do serve the claim (lab 6's list, user decides the order): weights-only on the best system at full
scale, VoxCeleb1-O/E/H trial lists with EER and minDCF, backend seeds.

## 2026-11-16 — experiments B and C planned (user: B "ok"; C = the user's E/I idea, "you are freely to explore")

User on A (gated plasticity): dropped — an activity gate cannot tell speech from noise, music or babble.

**B: fixed random per-neuron differences.** F_sparse24 (routing seeds 0/1/2, everything else unchanged) with each
hidden neuron's membrane time constant tau_h drawn once, log-uniform 20-150 ms (default 50 for all), and as a second
arm also its resting threshold vth_rest uniform 0.6-1.0 (default 0.8). Draw seed = 100 + routing seed (each network its
own draw, fixed for every clip). exc_scale recalibrated to 20 Hz as always.
- `B_ref` = no differences, routing 0: must reproduce b0 exactly (exc_scale 22.597, weights mlp 0.2071 / lda 0.2631).
- `B_tau_s{0,1,2}`, `B_tauvth_s{0,1,2}`, each trio joined (`join_heads.py`).
- Pass (fixed now): a joined trio <= 0.1888 mlp AND <= 0.2329 lda (0.01 better than the base trio 0.1988 / 0.2429).

**C: recurrent E/I population (the user's design).** Input layer unchanged. Hidden = E and I neurons (start 96 / 24,
the usual 80/20; ratio may move if the rates need it). Input reaches only some neurons (start: half the E neurons, the
F_sparse pattern: 8 strong inputs + weak floor). Random recurrent connections between all four pairs of types. Every
synapse = fixed part + plastic part (start: fixed 75% of each budget, as F_sparse24); STDP on the plastic part:
the excitatory triplet rule for E-pre synapses, lab 6's inhibitory rule for I-pre synapses (x0.25, as the excitatory
learning rate). Per post neuron and synapse class, the plastic part has a budget (column cap), as the input synapses.
E neurons calibrated to 20 Hz; I rate tuned in the probe. Fingerprint = snapmean of the plastic parts; scored per
block (input weights W, recurrent R, R onto the no-input E neurons) and joined.
- Code: `snnfp/einet.py` (one kernel for B and C). `test_einet.py`: with B and C off it reproduces F_sparse24 bit
  for bit (3 screen clips: weights, last weights, input / hidden counts and frames identical). Uncalibrated C runs and
  stays finite (all populations about 74 Hz at F_sparse24's drive).
- Step 1, probe (`ei_screen.py ... probe=1`, 48 probe clips + a rerun with another hidden-noise seed): rates per
  population, no runaway or silence; per block: clip-to-clip spread (lab 2's L2 failure had 4.6x less spread than L1)
  and distances noise / session / speaker / stranger. Health gate before the screen: E 20 Hz, silent < 1%, noise
  distance of W not worse than ~2x F_sparse24's.
- Step 2, screen: 3 routing seeds of the probe's best design.
- Size control: sp120 (one F_sparse network, H 120, inh 0.19, no recurrence; lab 5, 5 s screen): mean of 3 routings
  mlp 0.1966 / lda 0.2370. Pass (fixed now): one C network, all plastic weights (`weights_rec`), <= 0.1866 mlp AND
  <= 0.2270 lda, i.e. 0.01 better than the same-size network without recurrence; or a C trio 0.01 better than the
  base trio (0.1888 / 0.2329).

**Clip length: the 5 s screen**, not 15 s: it has the size-matched control (sp120), is about 3x cheaper, and the
15 s cache would need rebuilding. A pass is confirmed on 15 s before any full scale.

## 2026-11-16 night — C step 1, probe (48 probe clips + a rerun with another hidden-noise seed; distances / stranger)

User: machine AFK overnight, "freely explore B and C", everything done or paused by 07:00 (watchdog kills lab 7 jobs
at 06:30). `ei_screen.py` got `lr_rec` (excitatory recurrent STDP amplitude, default = lr); `test_einet.py` still
reproduces F_sparse24 exactly. B_ref calibrated to exc_scale 22.5973 = b0's (runner reproduces).

Design 96 E / 24 I, p_ee 0.1, p_ei 0.2, p_ie 0.4, p_ii 0.4, E budgets = input budget, I budgets 12 (absolute), fixed 75%.
"noise" = same clip, other hidden-noise seed (the input spikes are identical); spread = clip-to-clip sd / mean per synapse.

| probe | E Hz (input / no input) | I Hz | W noise / sess / spk (spread) | R noise / sess / spk (spread) | R onto no-input E: noise / spk |
|---|---|---|---|---|---|
| C_p0 default (half the E get input) | 28.5 / 12.1 | 11.2 | 0.060 / 0.485 / 0.829 (0.41) | 0.559 / 0.955 / 0.987 (0.06) | 0.578 / 0.994 |
| C_p1 lr_rec 0.05 | 28.5 / 12.0 | ~11 | 0.060 / 0.484 / 0.828 | 0.556 / 0.922 / 0.988 (0.06) | 0.572 / 0.989 |
| C_p2 lr_rec 0.05, lr_inh 0.05 | 28.7 / 12.3 | ~11 | 0.059 / 0.483 / 0.827 | 0.492 / 0.894 / 0.965 (0.04) | 0.513 / 0.972 |
| C_p3 all E get input | 20.4 / - | 7.4 | 0.077 / 0.488 / 0.829 (0.42) | 0.569 / 0.942 / 0.996 (0.05) | - |

(F_sparse24 for reference, lab_03: noise 0.085, sess 0.64, spk 0.88 on its W.)
- Healthy: no runaway, no silence, E mean 20 Hz in every design. The input weights W behave like F_sparse24's.
- **The recurrent plastic weights are mostly noise**: a rerun of the SAME clip moves them about half of a stranger's
  distance, and the same speaker in another session is about as far as a stranger (0.97-0.99). They barely change
  from clip to clip (spread 0.04-0.06 vs 0.41 for W) and what changes is mostly hidden-noise timing. Slower
  recurrent learning does not fix it (0.56 -> 0.49). Same failure shape as lab 2's second layer: neurons fed by other
  hidden neurons learn about the same weights for every clip. Raw distance is a crude test; the readers decide.
- Decision (mine, overnight): screen anyway, since the readers can find what distances miss (lab 6's plastic
  inhibition: raw distances weak, reader 0.31). Queue `run_C.sh`: C_s0 (user's design), C_all_s0 (all E get input:
  closest to the size control sp120), then C_s1 / C_s2 and the trio joins if time allows. B runs at the same time.

## 2026-11-17 morning — overnight B and C screens (5 s screen; weights unless stated; lda / mlp 3 seeds)

**What ran.** Both batches ran side by side from 23:23. Between 06:09 and 06:17 every background job stopped (exit
144; the watchdog had not fired yet, so the cause was probably the session restarting). Lost: the C_all_s0 scores
after `weights`, the whole B_tauvth arm, C_s1 / C_s2 and the C joins. The B_tau_s2 network had finished and its
weights were scored, so the B_tau trio join was run again at 06:18 (below). Contention made everything about 3-5x slower
than planned (B about 2 h each, C about 5 h each).

**B, fixed random tau_h per neuron (log-uniform 20-150 ms).** B_ref reproduces b0 exactly (exc_scale 22.5973,
lda 0.2631, mlp 0.2071), so the runner and kernel are the same as lab 6.

| network | base (lab 6, all tau_h 50 ms) lda / mlp | B_tau lda / mlp |
|---|---|---|
| routing 0 | 0.2631 / 0.2071 | 0.2660 / 0.2122 ± 0.0060 |
| routing 1 | 0.2633 / 0.2085 | 0.2631 / 0.2083 ± 0.0010 |
| routing 2 | 0.2648 / 0.2074 | 0.2665 / 0.2087 ± 0.0041 |
| joined trio | 0.2429 / 0.1988 | 0.2492 / 0.1990 ± 0.0002 |

**B_tau: no pass** (the rule was a trio <= 0.1888 mlp and <= 0.2329 lda). The trio ties the base on mlp (0.1990 vs 0.1988)
and is worse on lda (+0.006); per network, the different time constants change nothing or make it slightly worse
(+0.000 to +0.005 mlp). Giving each neuron its own time constant does not make the weights record more of the speaker.
The B_tauvth arm (also random resting thresholds) was not run; with tau_h alone flat, it is low priority. Health: E mean 20.3 Hz, silent 0.03%.

**C, recurrent E/I network (96 E / 24 I, half the E get input; the user's design).** Calibrated, healthy:
E with input 28.3 Hz, E without input 12.0 Hz, I 11.1 Hz, nothing silent.

| C_s0 block | numbers | lda | mlp |
|---|---|---|---|
| input weights W | 9,600 | 0.2827 | 0.2351 ± 0.0029 |
| recurrent plastic R | 2,611 | 0.3994 | 0.3149 ± 0.0046 |
| W + R (`weights_rec`) | 12,211 | 0.2969 | 0.2390 ± 0.0015 |
| full (W + R + rates) | 12,411 | 0.2913 | 0.2375 ± 0.0017 |
| input rates alone (reference) | 80 | 0.2952 | 0.2364 |
| size control sp120 (no recurrence, lab 5) | | 0.2370 | 0.1966 |

C_all_s0 (all 96 E get input, I 7.3 Hz): input weights W lda 0.2798, mlp 0.2386 ± 0.0022 (the rest not scored).

- **C fails clearly**: the pass rule was <= 0.1866 mlp / <= 0.2270 lda; C_s0 is 0.2390 / 0.2969, about 0.04 mlp worse
  than the same-size network without recurrence and no better than the input rates alone. The recurrent block is
  weak alone (0.31 mlp), as the probe's distances said (mostly hidden-noise timing), and adding it makes W slightly worse.
- Even the input weights are much worse than F_sparse's (W 0.235 vs about 0.207 per 24-neuron network). With recurrence,
  the input-fed E neurons get the same drive from other hidden neurons for every clip, so their input synapses record
  less of the clip. All-E-input (C_all_s0) does not fix it (0.2386).
- Not tried for lack of time: C with weaker recurrence (r_ee / r_ei 0.25, or plastic recurrence off), and seeds 1 / 2.
  With W already at the input-rate level, more seeds of this design would not reach the pass line.

## 2026-11-17 — C with fixed recurrent weights (user: "try C with fixed recurrent weights, no plasticity")

Same E/I network as C_s0 (96 E / 24 I, p_ee 0.1, p_ei 0.2, p_ie 0.4, p_ii 0.4, routing seed 0), `plastic_rec=0`: every
recurrent synapse is fixed at its whole budget (fixed + plastic part of C_s0), so the recurrent drive is as strong
as before but never learns. STDP only on the input synapses; the fingerprint = the input weights W (9,600 numbers).
- `C_fix_s0` (half the E get input), then `C_fix_all_s0` (all E get input). E calibrated to 20 Hz as always.
- Pass (same rule as C): W <= 0.1866 mlp AND <= 0.2270 lda (0.01 better than the size control sp120, 0.1966 / 0.2370).
- Also read against C_s0's W (0.2351 / 0.2827): does freezing the recurrence give the input weights their identity back?

**Result** (both healthy, same rates as their plastic versions: C_fix_s0 E 28.5 / 12.1 Hz, I 11.1 Hz; C_fix_all_s0
E 20.2 Hz, I 7.3 Hz; nothing silent; each run about 27-31 min alone on the machine).

| network | input weights W lda / mlp | full (W + rates) lda / mlp |
|---|---|---|
| C_s0, plastic recurrence (overnight) | 0.2827 / 0.2351 ± 0.0029 | 0.2913 / 0.2375 |
| **C_fix_s0**, fixed recurrence | 0.2837 / 0.2327 ± 0.0019 | 0.2771 / 0.2315 ± 0.0030 |
| C_all_s0, plastic, all E get input | 0.2798 / 0.2386 ± 0.0022 | - |
| **C_fix_all_s0**, fixed, all E get input | 0.2840 / 0.2364 ± 0.0011 | 0.2731 / 0.2339 ± 0.0033 |
| input rates alone | 0.2952 / 0.2364 | |
| one F_sparse24 network (b0) | 0.2631 / 0.2071 | |
| size control sp120 | 0.2370 / 0.1966 | |

- **No pass** (rule <= 0.1866 / 0.2270): about 0.035 mlp and 0.047 lda short.
- Freezing the recurrence changes nothing (W 0.2327 vs 0.2351 mlp, 0.2837 vs 0.2827 lda). So the recurrent STDP was
  not what damaged the input weights; the recurrent wiring itself is. With or without plasticity in it, the input
  weights of this E/I network are about as useful as the input rates (0.233-0.236 vs 0.2364) and far from one 24-neuron
  F_sparse network (0.207).
- One difference worth naming (not tested): F_sparse24's competition is all-to-all, instant inhibition between every pair of
  neurons, so each neuron is pushed to learn a different part of the clip; here the competition goes through 24 I
  neurons reached at p 0.4, which is weaker and slower. Neurons that compete less learn more alike weights
  (the probe: W behaves like F_sparse's on distances, but readers find less). A test would be C with the E neurons also
  inhibiting each other all-to-all as in F_sparse, or stronger E->I->E. User's call.

## 2026-11-17 — experiment: reset vs persist between passes (user: "compare between resets and persist, using our champion")

The champion F_sparse24 runs `mode="reset"`: before each of the 16 passes, membranes, thresholds, refractory
traces, STDP traces and the clock are reset; only the plastic weights carry over. `mode="continuous"` (persist): the
clip is played 16 times back to back and every state carries over (the clock too, so the 100 ms ticks no longer fall at
the same points in each pass). Everything else identical (routing seeds 0/1/2, 16 passes, snapmean from pass 8, 20 Hz;
exc_scale recalibrated under the new mode).
- Reset arm = the stored lab 6 runs b0/b1/b2 (trio mlp 0.1988 / lda 0.2429). Persist arm: `P_s{0,1,2}` + join `joinP`.
- `wta_screen.py` now takes `mode=` as text (it was parsed as a number).
- Reading (fixed now): a difference of at least 0.01 on both readers in the trio counts; smaller = no difference.

**Result** (each persist network about 11 min alone; healthy: hidden 20.1-20.3 Hz, silent < 0.005%; exc_scale
24.9 / 24.6 / 24.6 vs reset 22.6 / 22.3 / 22.3, since the thresholds stay raised from the previous pass).

| weights (5 s screen) | reset lda / mlp | persist lda / mlp |
|---|---|---|
| routing 0 | 0.2631 / 0.2071 | 0.2610 / 0.2030 ± 0.0052 |
| routing 1 | 0.2633 / 0.2085 | 0.2602 / 0.2056 ± 0.0028 |
| routing 2 | 0.2648 / 0.2074 | 0.2614 / 0.2015 ± 0.0036 |
| **trio** | 0.2429 / 0.1988 | 0.2460 / 0.1983 ± 0.0033 |
| distance same session / same speaker (rel. to stranger, single nets) | 0.640 / 0.876 | 0.615 / 0.869 |

- **No difference by the rule** (trio: mlp -0.0005, lda +0.003).
- Single networks are a little better in persist mode, in all three draws and on both readers (mlp -0.003 to -0.006,
  lda -0.002 to -0.003); the distances move the same way (same session and same speaker slightly closer). The gain
  disappears when the three are joined (lda even 0.003 worse). Too small to act on; persist is not worse, so either mode
  is fine for the paper. Reset stays the default (it is what the full-scale numbers were made with).
- Side note: the input-rate block also moved (lda 0.2952 -> 0.2931) because in persist mode the input layer's state
  carries over too, so the recorded input spikes are not identical to reset mode's.

## 2026-11-17 — speaker scaling test: is persist's lost trio gain a data limit? (user: "ok run the speaker scaling test first")

Persist made every single network better (mlp mean 0.2077 -> 0.2034) but the trio only tied (0.1988 -> 0.1983): the
gain from joining shrank (0.0089 -> 0.0051). User's reading: the screen's 600 training speakers are too few for the
reader to use the trio's gains, so full scale (about 6,000) could show them. Other reading: persist makes the three
networks record more alike things, so joining adds less (more data would not help). Before any full-scale run:
- **Scaling** (`speaker_scaling.py`, stored runs only): readers trained on nested random subsets of the 600 training
  speakers, 150 / 300 (2 draws each) and 600 (= the screen; must reproduce 0.1988 / 0.2429 and 0.1983 / 0.2460); the
  mlp's dev hold-out scales with the subset (1/6). Same subsets for both arms. Trio and each single network.
- **Overlap**: per arm, correlation between the three networks' clip-to-clip distance matrices on the test clips.
- Reading (fixed now): persist's trio edge (reset EER - persist EER) grows from 150 to 600 speakers by >= 0.005 on
  both readers -> supports the data reading, full scale worth a shot. Flat or shrinking -> not supported. Overlap
  clearly higher in persist (e.g. +0.05) -> supports the other reading.

**Result** (`results/speaker_scaling.json`, log `results/logs/speaker_scaling.log`, 27 min). Validity: 600 speakers
reproduces the screen trios exactly (reset 0.1988 / 0.2429, persist 0.1983 / 0.2460). Singles here use the stored float16
weights, as join_heads.py (about 0.003 off the screen's own single numbers; same for both arms).
"edge" = reset EER - persist EER (> 0: persist better); 150 / 300 = mean of 2 subset draws.

| training speakers | 150 | 300 | 600 |
|---|---|---|---|
| trio edge, mlp | -0.0038 | +0.0007 | +0.0006 |
| trio edge, lda | +0.0017 | +0.0019 | -0.0031 |
| singles edge (mean of 3), mlp | -0.0006 | +0.0020 | +0.0055 |
| singles edge (mean of 3), lda | +0.0017 | +0.0036 | +0.0030 |
| gain from joining, reset / persist, mlp | -0.0116 / -0.0147 | 0.0076 / 0.0063 | 0.0104 / 0.0054 |
| gain from joining, reset / persist, lda | 0.0178 / 0.0177 | 0.0199 / 0.0183 | 0.0209 / 0.0148 |

Overlap (correlation of the clip-to-clip distance matrices between the three networks): reset 0.986-0.987, persist
0.990-0.991. Both near the ceiling (the shared input dominates), +0.004 < the +0.05 bar; in other words persist keeps
about 30% less structure of its own per network (1 - r 0.0097 vs 0.0138). Weak.

- **The data reading is not supported** (rule: trio edge grows by >= 0.005 from 150 to 600 on both readers). mlp:
  -0.004 -> +0.001 -> +0.001 (rises up to 300, then flat at about zero); lda: +0.002 -> +0.002 -> -0.003 (shrinks).
- The single networks' edge does grow with speakers on the mlp (-0.001 -> +0.002 -> +0.006), but the trio's does not
  follow: with more speakers, reset gains more from joining its three networks (0.0104 at 600) than persist (0.0054),
  and the gap between the two grows with data (lda 0.000 -> 0.002 -> 0.006). That is the pattern of the other reading:
  persist's three networks overlap more, which costs more as the reader gets better. More speakers make persist's
  singles better and its trio no better.
- By the rule set before, a full-scale persist run is not supported. User's call.

## 2026-11-17 — idea parked for another day (user: "note that idea down, we will try it another day"): weight-dependence exponent mu

Gütig et al. 2003: potentiation `A+ (timing) (wmax - w)^mu`, depression `A- (timing) (w - wmin)^mu`. mu = 1 is the
current rule (multiplicative), mu = 0 additive (strong competition, all-or-nothing weights), small mu (about 0.1)
in between. Measured on b0: the weights live at median 0.07, 99.9% < 0.23, max 0.51 (the start), and every column sits at
the budget (5.905), so `(1 - w)` is 0.77-0.93 (potentiation nearly additive) while depression is fully multiplicative;
wmax = 1 never binds. Plan when picked up: add mu to the two weight factors of the kernel (mu = 1 must reproduce
F_sparse24 bit for bit), screen mu 0 / 0.1 / 0.3 / 0.5 (rescale A- so the balance at the typical weight is kept, or
the screen also tests a different balance), and `wmax` about 0.2-0.3 (no code change) as a side arm.
Other STDP levers listed the same day: the timing window (taupre / taupost 20 ms, tau_x / tau_y 100 / 125 ms) and the
depression / potentiation balance (A2- / A2+ = 1.2).

## 2026-11-17 night — the 4 STDP-rule ideas, planned and launched (user: "i agreed with those 4 ... you are allowed to freely explore those 4 ideas, start now")

Architecture frozen (F_sparse24x3); only the excitatory STDP rule changes. 5 s screen, same split / readers as every
lab_07 screen. Code: `snnfp/network.py` (per-synapse bounds `wlo`/`whi`, exponent `mu`, `norm_fixed` 2 = zero-sum
around the anchor, 3 = none), `snnfp/fullwta.py` (anchor mode `dev`), `wta_screen.py` (options `dev`, `dev_mean`,
`mu`, `mu_bal`, `ratio`; extra feature set `rel` = w / a in anchor mode), `run_night.sh` (resumable queue).

**Bit-exactness.** The champion (F_sparse24 settings, 2 training clips, 16 passes) gives identical w, w_last, hidden
and input counts before and after the kernel change.

**Ideas / arms** (phase 1 = routing seed 0 only, vs b0 single 0.2071 mlp / 0.2631 lda):
1. Anchor ± deviation: fixed part = the whole budget (alpha 1) = anchor a; plastic w = a·d, start 0,
   soft bounds ±0.2a via the multiplicative factors (on post: × (0.2a − w); on pre: × (w + 0.2a)); exc_scale
   recalibrated to 20 Hz. N1a = no budget, N1b = zero-sum budget (each tick, column sum of w removed in
   proportion to a). 1c (±100%) / 1d (±20% of the neuron's mean anchor) only if both fail.
   Probe (3 clips, chained passes): N1a d → strong +7%, weak +4% (mean +4.5%, the mean-field estimate was +4.6%);
   N1b strong +1.7%, weak −3.8%; corr(pass 8, pass 16) 0.97–0.98, pass 12 0.99 → converged enough for snapmean 8–15.
2. Timing window: taupre = taupost = 5 / 10 / 40 / 80 ms (champion 20), amplitudes unchanged.
3. Pair-term balance A2−/A2+ = 1.0 / 1.5 (champion 1.2), triplet terms unchanged.
4. mu = 0 / 0.1 / 0.3 / 0.5, depression amplitudes rescaled by mean(w)/mean(w^mu) over b0's plastic weights
   (×0.074 / 0.096 / 0.163 / 0.274) so the mean drift balance stays; wmax side arm later if time.

**Reading rule.** Phase 1 is a sieve: an arm goes to a trio (seeds 1, 2 + join) when its single is better than b0
on at least one reader and not clearly worse (> 0.005) on the other. A trio passes when it beats the base trio
(0.1988 mlp / 0.2429 lda) by >= 0.01 on BOTH readers. Single-run mlp noise is about ±0.004.

## 2026-11-18 night — results, phase 1 (singles, routing seed 0) and idea 1 fallbacks

All singles through `run_night.sh` (log: `results/logs/night_heartbeat.log`). Same pipeline as b0 (calibration lands on
b0's exc_scale 22.597 where the rule leaves drive unchanged). b0 = 0.2071 mlp / 0.2631 lda. Weights only, lda / mlp 3 seeds.

| arm | change | mlp | lda | note |
|---|---|---|---|---|
| N1a | anchor ±20%, no budget | 0.2502 | 0.3121 | d strong +5.8%, weak +3.2%, sd 3%, never at bound |
| N1b | anchor ±20%, zero-sum | 0.2397 | 0.2936 | weights_raw (see bug below); d strong +1.6%, weak −3.6% |
| N1c | anchor ±100%, zero-sum | 0.2436 | 0.2946 | d strong +7.8%, weak −17%, sd 25% |
| N1d | ±20% of neuron's mean anchor, zero-sum | 0.2464 | 0.3006 | |
| NT5 | taupre = taupost 5 ms | 0.2151 | 0.2683 | |
| NT10 | 10 ms | 0.2131 | 0.2662 | |
| NT40 | 40 ms | 0.2053 | 0.2681 | sieve: borderline (lda +0.005) |
| NT80 | 80 ms | 0.2046 | 0.2742 | |
| NR10 | A2−/A2+ 1.0 | 0.2045 | 0.2631 | sieve: pass |
| NR15 | A2−/A2+ 1.5 | 0.2084 | 0.2660 | |
| NM0 | mu 0 (A− ×0.074) | 0.2042 | 0.2633 | sieve: pass |
| NM01 | mu 0.1 | 0.2094 | 0.2631 | |
| NM03 | mu 0.3 | 0.2070 | 0.2631 | |
| NM05 | mu 0.5 | 0.2088 | 0.2638 | |

Input rates alone: 0.2364 / 0.2952. Single-run mlp noise ±0.004.

**Reading.**
- Ideas 2-4 (window, balance, mu): nothing leaves the noise band of b0 except short windows (5 / 10 ms worse by
  0.006-0.008 mlp) and long windows on lda (80 ms +0.011 worse). The rule's fine shape barely matters with fixed
  routing + L1 cap.
- Idea 1 (anchor): every arm fails by about 0.035-0.045 mlp, all worse than the input rates. Likely cause: the deviation
  range and the soft-bound step are both proportional to each synapse's own anchor, so the weak inputs (most of the
  identity) can barely move in absolute terms; and the equilibrium d = dev (P − D) / (P + D) is a squashed function of
  the correlations, while the champion (additive potentiation, multiplicative depression, L1 cap) settles near a ratio.
  Test queued: N1e = ±100% with mu 0 (every synapse the same absolute step).
- Bug found and fixed after N1b: in anchor mode the neuron matching compared the anchor with the deviation (which
  can be negative), so `weights` (matched) was scrambled for N1b (0.2463 / 0.2971); `weights_raw` (no matching; the
  routing is fixed so the order is already right) is the valid number. From N1c on the totals a + w are matched
  (weights = weights_raw again).
- Ops: a second copy of the batch was started by mistake at 23:37 and killed; NT10 rerun from scratch.

Phase 3 (running): trios NR10, NM0, NT40 (+ single NRM0 = ratio 1.0 and mu 0 together). Phase 4: N1e, wmax 0.3 / 0.2.

## 2026-11-18 morning — night results, phases 3-6, and verdict: no idea passes

**Trios** (base trio 0.1988 mlp / 0.2429 lda; pass = 0.01 better on both):

| trio | mlp | lda | singles s0 / s1 / s2 (mlp) |
|---|---|---|---|
| NR10 (A2−/A2+ 1.0) | 0.1979 ± 0.0012 | 0.2429 | 0.2045 / 0.2097 / 0.2069 |
| NT40 (window 40 ms) | 0.1992 ± 0.0021 | 0.2483 | 0.2053 / 0.2048 / 0.2079 |
| NM0 (mu 0) | 0.2009 ± 0.0035 | 0.2462 | 0.2042 / 0.2108 / 0.2090 |
| NTxh (triplet traces halved, 50 / 62.5 ms) | 0.2003 ± 0.0031 | 0.2438 | 0.2053 / 0.2090 / 0.2090 |

All ties with the champion trio. No pass.

**More singles** (b0 0.2071 / 0.2631):

| arm | change | mlp | lda |
|---|---|---|---|
| NRM0 | A2−/A2+ 1.0 + mu 0 | 0.2111 | 0.2633 |
| N1e | anchor ±100%, zero-sum, mu 0 (same absolute step for every synapse) | 0.2748 | 0.3260 (weights_raw) |
| NW03 | wmax 0.3 | 0.2126 | 0.2735 |
| NW02 | wmax 0.2 | 0.2248 | 0.2896 |
| NTa1040 | taupre 10 / taupost 40 | 0.2126 | 0.2671 |
| NTa4010 | taupre 40 / taupost 10 | 0.2071 | 0.2679 |
| NTxh | tau_x 50 / tau_y 62.5 | 0.2053 | 0.2625 |
| NTxd | tau_x 200 / tau_y 250 | 0.2089 | 0.2638 |

**Plain reading.**
- The champion's rule sits on a flat plateau: changing the timing window, the balance of weakening vs strengthening,
  or how the step depends on the weight moves the result by no more than run-to-run noise. Things that clearly hurt:
  short windows (5-10 ms), a low ceiling on the weights (wmax 0.2-0.3), and the anchor design.
- Anchor ± deviation fails in every form (5 arms, 0.24-0.27 mlp, all worse than the input rates). The explanation I
  gave after phase 1 (weak inputs cannot move) is refuted by N1e: letting them move freely (weak +51%) made it worse.
  Cause not known. What all anchor arms share and the champion does not: the plastic part starts at 0 and is signed,
  and its budget is tied to the anchor (zero-sum or none) instead of the champion's separate positive 25% budget
  with a down-only L1 cap.
- N1e's matched weights differ from weights_raw (large deviations still disturb the total-based matching); raw is
  the valid number.
- Not tried: anchor with the champion's own factor shape (additive potentiation, multiplicative depression) and a
  down-only cap on the deviation budget — the one way left to tell whether the signed deviation or the budget is
  what breaks it.

## 2026-11-18 — anchor with the champion's update shape (user: "run the anchor test with the champion's update shape")

Anchor = the whole budget (alpha 1), deviation w starts at 0, champion shape: potentiation × (wmax − w) with wmax 1
(about additive), depression × (w + dev·a) = multiplicative on the total weight a + w. Option `ashape=1` (network.py
`dev_cap`, fullwta.py); champion still bit-exact. Singles, routing seed 0, b0 = 0.2071 / 0.2631.

| arm | deviation | budget | mlp | lda | d strong / weak |
|---|---|---|---|---|---|
| N1f | signed, floor −a | down-only cap, 25% of the budget (the champion's) | 0.2115 | 0.2648 | +0.5% / +79% |
| N1g | signed, floor −a | zero-sum | 0.2620 (raw) | 0.3502 (raw) | −99% / +224% |
| N1h | ≥ 0 | down-only cap 25% | 0.2077 | 0.2635 | +6% / +67% |

**Plain reading.**
- N1h ties b0: putting the fixed part at 100% and starting the plastic part at 0 changes nothing. The anchor framing
  itself is harmless.
- N1f is close (−0.004 mlp, within noise to slightly worse): letting the deviation go negative costs little.
- N1g fails hard: the zero-sum budget kills the strong inputs (all at the floor) and piles everything on the weak
  ones. With N1a (symmetric soft bounds, no budget: fails) this gives the answer: idea 1 failed because of the
  update shape (steps tied to ±dev·a) AND the budget (zero-sum or none). It works only with the champion's shape and
  its down-only cap, i.e. when it becomes the champion again. Nothing to promote.

## 2026-11-19 — data side + designed routing (user: "try 3 more things ... you are allowed to freely explore, do this in lab7")

User's three ideas: (1) data side: longer sessions, augmentation, random cut / reorder between passes (15 s clip = ABC,
pass 1 ABC, pass 2 BAC ...); (2) more random kernels with designed strong routing, as different as possible between
all kernels; (3) both together.

**Code.** `design_routes.py` (balanced coverage + low overlap over all neurons of all networks; `results/routes_D0..7.npy`),
`snnfp/network.py` `pass_order` = same / perm3 / rot / crop (`crop_frac`), seeded by the clip seed and the pass,
pass 0 always the whole clip; `order_probe.py`; `check_cache15.py`; `test_rule_exact.py` (champion bit-exact vs a23ff70:
True, also after pass_order). Caches rebuilt: `cache_j3x8000` (15 s, = lab_06's J15 input: input spike counts identical on
4 clips, weights equal up to float16) and `cache_j6x8000` (up to 6 utterances: median 28.5 s, mean 22.2 s, 55% full).

**Designed routing** (8 networks x 24 neurons x 8 strong inputs): mean pairwise overlap 0.76 shared inputs (the minimum
that balanced coverage allows; random seeds 0.80), max 4 (random 5); every input strong 19-20 times over the 8 networks
(random 11-30), 2-3 times per network.

**Order probe** (16 clips of 15 s, champion, 1 − corr of the weights, relative to rerunning with another noise seed):

| what each pass plays | x noise seed | share of the same-session distance |
|---|---|---|
| perm3 (ABC, BAC, CAB, ...) | 3.3 | 3% |
| rot (random cut, swap) | 3.9 | 4% |
| crop 60% | 30 | 29% |
| crop 33% | 39 | 38% |
| another clip of the same session | 104 | 100% |
| another speaker | 588 | |

Plain: reordering the pieces leaves the weights practically unchanged (STDP's memory is ~0.1 s, the order of 5 s pieces
does not matter) -> not screened. Random crops change the weights -> screened at 15 s.

**Singles** (5 s screen, weights, mlp / lda): designed RD0-7 mean 0.2082 / 0.2609; random (b0-b2, RS3-7) mean
0.2081 / 0.2632. Tie on mlp, designed −0.002 on lda.

| join | mlp | lda |
|---|---|---|
| random x3 (base trio) | 0.1988 | 0.2429 |
| random x5 | 0.2003 | 0.2394 |
| random x8 | 0.2013 | 0.2356 |
| designed x3 | 0.2012 | 0.2425 |
| designed x5 | 0.1999 | 0.2346 |
| designed x8 | 0.1983 | 0.2294 |

Plain: more networks help the lda reader a little (−0.007 at x8) and the mlp reader not at all. Designed x3 ties
the random trio.

**Crop 60% at 15 s (DC60, single, routing 0):** weights 0.1621 mlp / 0.1929 lda vs J15_s0 0.1560 / 0.1762 (input rates
0.2131 / 0.2652). Worse on both readers (+0.006 / +0.017): playing a random 60% per pass loses more than it gains.
Numbers read from results/logs/DC60.log (the run was stopped at the pause before its json was written; the remaining
feature sets were not scored). DC33 not run (crop 60% already hurts; 33% shows more change in the probe).

**PAUSED 16:30-17:00** (user closes the laptop). To resume:
1. `../../venv/bin/python join_heads.py jRD5 RD0,RD1,RD2,RD3,RD4 jRD8 RD0,RD1,RD2,RD3,RD4,RD5,RD6,RD7`
   (skip any already in results/join_jRD*.json)
2. `./run_night.sh results/logs/data_phase2.txt` (L30, 30 s clips). Joins and screens should not run at the same time
   (they share the 4 cores: this afternoon both ran ~3x slower).

## 2026-11-19 evening — resumed: designed x5 / x8, and 30 s sessions

Designed x5 0.1999 / 0.2346, x8 0.1983 / 0.2294 (random x8 0.2013 / 0.2356). With more networks the designed routing pulls
ahead a little (x8: −0.003 mlp, −0.006 lda vs random x8); vs the base trio x8 gains lda −0.0135 but mlp only −0.0005 -> no
pass (rule: both readers).

**30 s sessions (L30, single, routing 0, cache_j6x8000, champion unchanged, exc_scale 23.896 -> 20.0 Hz):**

| | weights mlp | weights lda | input mlp | input lda | full mlp |
|---|---|---|---|---|---|
| 15 s J15_s0 | 0.1560 | 0.1762 | 0.2053 | 0.2417 | 0.1535 |
| 30 s L30 | 0.1422 | 0.1539 | 0.1933 | 0.2258 | 0.1397 |

Plain: longer sessions help again: −0.014 mlp / −0.022 lda, single vs single (beats 0.01 on both). The weights' lead over
the input rates holds (+0.051 mlp). No leak: a 30 s clip may contain the session's other test utterance, but same-session
pairs are never scored; different sessions share no audio. Distances: same session 0.189 (low because of that shared audio,
not scored), speaker 0.810.

Running: L30 trio (routing 1, 2) vs J15 trio 0.1481 / 0.1529; then designed D0-2 on 30 s (idea 3) and its join.

**30 s trios (data_phase3):**

| | mlp | lda |
|---|---|---|
| 15 s trio J15 (random 0/1/2) | 0.1481 | 0.1529 |
| 30 s trio joinL30 (random 0/1/2) | 0.1385 ± 0.0033 | 0.1367 |
| 30 s trio jLD3 (designed D0/D1/D2) | 0.1412 ± 0.0119 [0.1346, 0.1341, 0.1550] | 0.1321 |

Singles at 30 s: random s0/s1/s2 mlp 0.1422 / 0.1502 / 0.1398, lda 0.1539 / 0.1471 / 0.1539; designed D0/D1/D2 mlp
0.1433 / 0.1458 / 0.1433, lda 0.1448 / 0.1523 / 0.1450.

Plain: the 30 s trio beats the 15 s trio by −0.0096 mlp / −0.0162 lda: lda passes, mlp misses 0.01 by 0.0004 (inside seed
spread) -> formally no pass, but consistent with the single-vs-single win. Designed routing at 30 s (idea 3) ties random:
lda −0.0046, mlp +0.0027 with one unstable mlp seed (0.155; other two 0.134). Best lab_07 numbers: joinL30 (mlp) / jLD3 (lda).
Nothing queued after this.

## 2026-11-23 — lab_07 CLOSED (user: "ok close lab 7 and clean up the caches")

Verdict: **screen lab; only longer sessions passed**, and that was taken to full scale in lab_08 (30 s windows,
vox1 EER 0.0698 vs 15 s 0.0721; POSITIVE on EER, see lab_08_fullscale_30s/DIARY.md).

- NO PASS / stopped: C0 no-learning co-activation control (stopped after 5 s, outside the paper's claim); B; C (E/I,
  plastic and fixed recurrent weights); persist vs reset between passes (persist loses the trio gain; the speaker scaling
  test did not change that); the 4 STDP-rule ideas; the anchor with the champion's update shape; pass order / crop;
  designed routing (x3 / x5 / x8 tie random; at 30 s designed ties random too).
- PASS: 30 s sessions. Single L30 vs J15: -0.014 mlp / -0.022 lda; trio joinL30 0.1385 mlp / 0.1367 lda vs J15
  0.1481 / 0.1529 (lda passes, mlp misses the 0.01 rule by 0.0004, inside seed spread).
- Parked for a future lab (user, 2026-11-17): weight-dependence exponent mu (Gütig 2003); plan in the 2026-11-17 entry.

Cleanup: deleted cache_j3x8000 (5.9 GB) and cache_j6x8000 (10 GB), __pycache__. Rebuild with
`build_cache_join.py 3 8000` / `build_cache_join.py 6 8000` (as data_chain.sh). Kept: runs/ (2.8 GB), results/,
the `cache` link to lab_01.

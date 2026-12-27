# lab_13 plan — online pair rule

## Question
lab_12: the input->input pair STDP layer matches C2 only after an offline fix. Make the synapse apply the fix itself,
then find the best configuration. Same screen as lab_12 (6000 clips, mel20 front end, lda + PCA-front mlp 3 seeds).

## The rule (online13.py)
On each spike of B, for every A != B:
    w_AB += (x_A - m_A) / sqrt(max(r_A, rmin) max(r_B, rmin))
x_A = A's trace (tau), m_A = A's running mean trace, r_A = A's running spike rate. All local to the synapse.
Readout: (w + w^T) upper triangle, per learning step, + the 80 input rates (C2 has them too).

## Phase 1 arms (one build, ~15 min; score ~12 min)
| arm | what | why |
|---|---|---|
| REF10/20/40 | lab_12 offline N2S (rebuilt here) | reproduction target: REF20 should give ~0.1123 / 0.1185 |
| O20 | online, exact clip rates (oracle) | sanity: must equal REF20 |
| P1_10/20/40 | pass 1 measures m, r; pass 2 learns | the 2-pass local rule; tau window |
| C1_20 | P1 without the rate division | is "divide by activity" needed? |
| E1s/E5s/E30s_20 | both passes learn, running averages (1 / 5 / 30 s) | fully online, one stream |
| D10s_20 | P1 + 10 s weight forgetting, snapshot mean over pass 2 | bounded weights, S-style readout |
| c2, c2_lag1 | controls from the same spikes | the bars |

## Pass rule (unchanged from lab_12)
- MATCH: within 0.003 of C2 on both readers. WIN: better than C2 on both.
- Also reported against lagged C2 (the stronger bar).
- Expectation: O20 = REF20 exactly; P1 ~ REF; EMA arms worse the slower they adapt; C1 worse (lab_12 N1 was poor
  the other way round, so the division may matter less than the centring — open).

## Phase 2 (decided after phase 1, needs a new go)
Tune around the best online arm: tau 15/20/30, tau_bar 0.5-2 s, rmin, warm start for EMA (m, r from the first
second), learning in both passes vs pass 2 only, asymmetric readout (w full) as an extra block. Then full scale and
VoxCeleb1-O for the single best arm (Kaggle steps need the user's go).

## Cost
Phase 1: about 30 min local on 4 CPUs. Phase 2: about 30-60 min per grid.

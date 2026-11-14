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

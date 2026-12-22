# lab_12 plan (written 2026-12-22 before any run)

Screen = lab_11 phase 1 mel20 (6000 clips, same split, readers lda + mlp x3). References (lab_11):
trio joinM20 lda 0.1304 / mlp 0.1332; C2 (c0all = input rates + all 3,160 pairs) lda 0.1165 / mlp 0.1223;
trio + C2 lda 0.1096 / mlp 0.1195. Single seed M20_s0 weights lda 0.1448 / mlp 0.1359.

## Phase A — diagnostics, no STDP runs (diag12.py)
- A1 C2 rebuilt from top-k components, k 1..32. Prediction: if few k already reach the trio's EER, STDP's loss is
  coverage (it keeps only strong patterns).
- A2 trio + input rates. Prediction: small gain (rates alone 0.19; single-seed "full" did not help in lab_11).
- A3 lagged C2 (10 / 20 ms, full asymmetric). This is the fair stronger control: if lags help C2, the bar for STDP rises.

## Phase B — single-seed STDP screen (routing seed 0), one axis at a time, hidden rate re-calibrated to 20 Hz
R0 reproduction; competition inh 0.5 / 0.25; plastic budget alpha 0.5 / 0.9; STDP window tau 10 / 40 ms;
routing width k 4 / 16; depression ratio 1.0 / 1.4; capacity H 48; noise lr 0.1 with 4 passes.
Paired against R0 (same routing seed). Promote to a trio (seeds 1, 2 + join) if mlp improves by >= 0.003
without lda getting worse by > 0.003; at most the 3 best. Then one combination trio of the best axes.
Also: 3 extra routing seeds of the base -> 6-routing join (coverage at the system level; larger vector, noted).

## Rule
Trio vs C2 on both readers. MATCH = within 0.003 of c0all on both; WIN = better on both. Anything that helps STDP
is also checked against lagged C2 (A3). Framing: which function of the input is more useful, never "STDP learns more
than the input". Screen only: nothing goes to full scale or Kaggle without the user.

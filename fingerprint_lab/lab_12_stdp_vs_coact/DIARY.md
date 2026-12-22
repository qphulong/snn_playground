# lab_12_stdp_vs_coact diary

## 2026-12-22 22:10 — opened (user: "open lab 12 ... take charge completely" overnight); plan written, phases A+B launched
Code copied from lab_11 @ bef1b1d. diag12 smoke: zero-lag matrices of the new pass equal the stored C0all exactly
(3 clips, max diff 0.0); top-80 rebuild error 1e-15.

## 2026-12-22 22:20 — centred STDP option added (idea "fairness", the local analogue of C2's centring)
`cen=1`: potentiation uses X_i - Xbar_i, depression Y_j - Ybar_j (running means, tau_bar 1 s, carried across passes).
test_cen_exact.py: cen=0 bit-identical to 2ec34ea on 2 clips; cen=1 runs, hidden 20 Hz, same weight mean (column cap),
smaller weight spread (sd 0.030 vs 0.035). Installed while phase B runs (later arms import it; default path identical).

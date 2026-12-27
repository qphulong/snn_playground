# lab_13_online_pair_rule

Opened 2026-12-27 by the user, after lab_12 phase H: input->input pair STDP matched C2 only with an OFFLINE
rescale (subtract chance, divide by sqrt(n_A n_B), symmetric part). Question: can one online, local learning rule
do that rescale itself, and which configuration is best?

- Plan, arms, pass rule: `PLAN.md`; log: `DIARY.md`; run: `run_lab13.sh` (local only, no Kaggle; needs the user's go)
- Code = lab_12_stdp_vs_coact @ 2aae73d (all *.py + snnfp/). Copied `results/split.json` and the mel20 in_gain.
  `cache` -> `../lab_01/cache`, `cache_j6x8000_mel20` -> `../lab_11_mel_vs_cochlea/cache_j6x8000_mel20`.
- New: `online13.py` (the online rule, controls from the same spikes, check / build / score).
  No lab_12 runs/ files are needed: C2, lagged C2 and the offline reference are rebuilt from the replayed input spikes.

## Smoke check (2026-12-27, `online13.py check`, 2 clips) — PASS
- Oracle rule (exact clip rates) vs lab_12 offline N2: relative difference 2e-8 / 8e-8.
- P1 (pass 1 measures rates, pass 2 learns): correlation 1.00000 with the offline N2 on both clips.
- Fully online EMA versions drift from it as tau_bar grows (corr 0.97 at 1 s, 0.87-0.89 at 5 s, 0.65-0.67 at 30 s):
  the running averages start at zero and are still far off for most of a 30 s clip.
- Features 0.3 s per clip (first call includes numba compile).

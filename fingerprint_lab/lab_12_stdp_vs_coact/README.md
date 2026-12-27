# lab_12_stdp_vs_coact

Opened 2026-12-22 by the user ("open lab 12 ... take charge completely" for the night), after the professor's answer
(2026-12-21): STDP must at least match co-activation (C2), or show an application.
Question: why does C2 beat the STDP fingerprint, and can a change to STDP close the gap?

- Plan, arms, rule: `PLAN.md`; log: `DIARY.md`; run: `run_lab12.sh [A|B]` (local only, no Kaggle)
- Code = lab_11_mel_vs_cochlea @ bef1b1d (screen scripts + snnfp/). Copied: `results/split.json`, the mel20 in_gain,
  lab_11's M20 reference jsons (`results/reference_lab11/`), runs `wta_M20_s0..2.npz` and `c0_M20.npz`.
  `cache` -> `../lab_01/cache`, `cache_j6x8000_mel20` -> `../lab_11_mel_vs_cochlea/cache_j6x8000_mel20`.

## lab_12 code changes
- New: `diag12.py` (step 0 diagnostics: C2 top-k, trio + input rates, lagged C2), `run_lab12.sh`.
- `snnfp/network.py`: `cen=1` centred STDP (pre trace minus its running mean in potentiation, post trace minus its
  running mean in depression; `tau_bar` ms, default 1000; sign decides the soft-bound factor). `cen=0` default is
  bit-identical to the kernel at 2ec34ea (`test_cen_exact.py`: 2 clips, w / w_last / counts equal).

## 2026-12-27 cleanup
- `runs/` deleted (4.9 GB, user decision): re-scoring lab_12 needs a rebuild. Results JSONs, logs and DIARY kept.
- lab_13_online_pair_rule continues idea 2 (online version of the fix). lab_12 stays OPEN.

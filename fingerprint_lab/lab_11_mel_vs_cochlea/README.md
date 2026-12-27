# lab_11_mel_vs_cochlea

Opened 2026-12-07 by the user ("open lab 11, write the plan ... prepare and wait for my go first"), after lab_10.
Question: does the F_sparse24x3 2-pass fingerprint work as well (or better) on a mel front end as on the gammatone
cochlea? The cochlea's physical meaning is mostly gone after framing/pooling/ZCA, and mel is ~7x cheaper and ECAPA's input.

- Plan, arms, rule: `PLAN.md`; log: `DIARY.md`
- Code = lab_08_pass_protocol @ 6d72356 (the screen whose 2-pass trio gave joinP2 0.1402 / 0.1363); its diary, results
  and run scripts not copied. `results/split.json` and the P2 reference jsons (`results/reference_lab08pp/`) copied.
  `cache` -> `../lab_01/cache`.

## lab_11 code changes
- `snnfp/encoders.py`: front ends `mel20`, `mel80p`, `gtfft20` (front_power20 / front_dbn); `zca_features` picks one by
  `cal["front"]` (absent = cochlea, old code path unchanged); `calibrate_zca(..., front=)`.
- `screen.py`: `zca_cal(entries, front, root)` stores/reads the front in zca20_cal.npz; `build_cache(..., front=)`.
- `build_cache_join.py --front F` -> `cache_j6x8000_<F>/` with its own calibration.
- `wta_screen.py`: calibration read next to the cache; `in_gain=` option (default = the cochlea's IN_GAIN).
- `c0_control.py`: optional IN_GAIN argument; calibration next to the cache.
- New: `calib_in.py` (input-rate match), `run_screen.sh` (phase 1), `summary.py`, `test_fronts.py` (smoke checks).

Status: open, prepared; phase 1 waits for the user's go.

## 2026-12-27 cleanup
- Deleted (user decision): `cache_j6x8000` (cochlea), `cache_j6x8000_gtfft20`, `cache_j6x8000_mel80p` (30 GB).
  Kept `cache_j6x8000_mel20` (used by lab_12 and lab_13). Re-running the cochlea / gammatone / mel80p screens needs a cache rebuild.

# lab_11_mel_vs_cochlea diary

## 2026-12-07 — opened, plan written, phase 1 prepared (waits for the user's go)
User: "there is something we have not try, that is try our sparse24x3 on mel ... cochlea was used to mimic some physical
meaning but now with the sparse24x3, that physical meaning does not do that much"; then "open lab 11, write the plan,
you are allow to run many test as much as possible since i am gonna leave the machine afk for the night, but prepare
and wait for my go first". My first launch attempt of the overnight run was blocked; read as: the run itself waits
for the go. Only small smoke checks were run.

Setup: code = lab_08_pass_protocol @ 6d72356 + front-end changes (README). PLAN.md: arms Z / Zc / M20 / M80p / G, rule,
phase 2 (full scale) only after the screen and the user's go.

**Smoke checks** (`test_fronts.py`, ~1.5 min; 8 calibration clips at 5 s, scratch cache):
- cochlea path unchanged: zca_features with cache/zca20_cal.npz = lab_01 cache/zca20 bit for bit (clean clips 0, 1;
  augmented copies checked through build_cache_join --check 3 at 1 x 5000: 3/3 identical).
- gtfft20 weights = |FFT|^2 of the filterbank's own impulse response, max rel err 1.4e-4.
- First clip, mean per-band correlation of the 20-band dB with the cochlea: gtfft20 0.962, mel80p 0.861, mel20 0.856
  (mel bands sit at other frequencies, 20-7600 Hz mel vs 50-8000 Hz ERB).
- Calibration per front (64 clips, same target Hz sust 5.17 / onset 5.44): gains sust / onset — coch 0.1585 / 7.614,
  mel20 0.1617 / 5.374, mel80p 0.1622 / 5.361, gtfft20 0.1607 / 5.424.
- Input rate at the cochlea's in_gain 3.134 (8 clips): coch 19.84, mel20 20.21, mel80p 20.09, gtfft20 20.21 Hz;
  in_gain match for mel20: 3.0835 -> 19.88 Hz.
- One F_sparse24 2-pass run on a mel20 clip (exc lab_08 s0): weights finite, hidden 20.27 Hz, input 19.62 Hz.

Ready: `./run_screen.sh` (~4-5 h, local, idempotent; heartbeat results/logs/heartbeat.log).

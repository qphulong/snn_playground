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
- 21:31 phase 1 launched (user: "go"): run_screen.sh in the background.

## 2026-12-08 04:16 — phase 1 screen DONE (run_screen.sh 21:31 -> 04:16, exit 0); verdict by the rule: M20 "mixed" (better on both readers, below the 0.01 win bar)
Full table: results/summary.md. Trio join (2-pass, 3 routings), weights, clean test clips; mlp = mean of 3 reader seeds.

| arm | front end | trio mlp | trio lda | Δ vs Zc mlp / lda | per-seed weights mlp | per-seed weights lda | input-rates reader mlp / lda | C0 (input co-activation) mlp / lda |
|---|---|---|---|---|---|---|---|---|
| Z / Zc | cochlea | 0.1402 ± 0.0063 | 0.1363 | – | 0.1448 / 0.1501 / 0.1418 | 0.1529 / 0.1495 / 0.1562 | 0.1933 / 0.2258 | 0.1243 / 0.1252 |
| **M20** | mel 20 | **0.1332 ± 0.0032** | **0.1304** | **-0.0070 / -0.0059** | 0.1359 / 0.1384 / 0.1373 | 0.1448 / 0.1440 / 0.1444 | 0.1896 / 0.2202 | 0.1223 / 0.1165 |
| M80p | mel 80 -> 20 | 0.1383 ± 0.0043 | 0.1269 | -0.0019 / -0.0094 | 0.1404 / 0.1436 / 0.1415 | 0.1415 / 0.1429 / 0.1407 | 0.1930 / 0.2306 | 0.1293 / 0.1223 |
| G | FFT gammatone | 0.1394 ± 0.0038 | 0.1406 | -0.0008 / +0.0043 (TIE) | 0.1444 / 0.1467 / 0.1453 | 0.1567 / 0.1506 / 0.1590 | 0.1951 / 0.2254 | 0.1234 / 0.1271 |

- **Reproduction:** Z = lab_08_pass_protocol P2 bit for bit (every seed's mlp seeds and lda identical; join 0.1402 / 0.1363).
- **Zc = Z exactly:** the 2-pass exc calibration lands on lab_08's values (23.896 / 23.565 / 23.565; hidden 19.94-20.03 Hz),
  so the cochlea reference is the same under both rules. Every arm: hidden 19.87-20.10 Hz, input matched to 19.94 Hz
  (in_gain mel20 3.0866, mel80p 3.0887, gtfft20 3.0803 vs 3.1340); exc lands on the same two grid values in all arms.
- **M20:** better on both readers (-0.0070 mlp, -0.0059 lda = ~5 % / 4 %) and on EVERY routing seed for both readers
  (3/3 mlp, 3/3 lda), with smaller spread across seeds. By the rule: neither WIN (>= 0.01 both) nor TIE (<= 0.005 both) -> mixed.
- **M80p:** lda clearly better (-0.0094), mlp a tie (-0.0019). **G (option B):** TIE -> computing cochlea bands by FFT
  costs nothing; the IIR filterbank itself is not what matters.
- **C0 control moves the same way** (M20 0.1223 / 0.1165 vs cochlea 0.1243 / 0.1252): the mel gain is in the input
  statistic, and STDP passes it through — consistent with STDP being a function of its input. (On this screen C0 beats the
  trio for every front end, as in lab_07; at full scale lab_10 C2 0.0624 vs S 0.0679.)
- Plain: mel is at least as good as the cochlea for our fingerprint and probably a little better (~5 %), at ~1/7 of the
  front-end compute and the same input as ECAPA. Phase 2 (full scale) = user's call (rule: mixed).
- Disk: 4 caches x 10 GB (git-ignored), runs/ 0.97 GB.

# DIARY — lab_02_ecapa_on_spike_encoding

## 2026-10-27 — lab opened (user)

Question: which spike encoding keeps the most speaker identity in the input layer's spikes alone
(no STDP, no hidden layer), read by the lab_02_ceiling ECAPA. Decisions (user): 80 neurons, 20 Hz
mean rate, adaptive LIF for all but delta coding, 10 ms counts, 5 candidates (zca20 split into 2
type mixes), new extraction on vox2 s01-05 + vox1, screen only (no full scale), then a rate scan of
the winner and a 1 ms check only if the winner is gammatone or delta. `DESIGN.md`, `PLAN.md`.

## 2026-10-27 — code + 20 Hz calibration (wave 1)

- `spike_encodings.py`: the input layer's adaptive LIF (`lif_counts`) is bit-identical to the lab_02
  network's input layer for the same current; candidate zca20_4t reproduces lab_02's
  `Extractor(B_hz20_in20).current` exactly (tests in `test_encodings.py`). About 0.9 s per 5 s clip
  for all six encodings (local CPU).
- `calibrate.py` on Kaggle (qphulong prepare-fingerprint-triplet-stdp v84, 0.08 h), vox2 shard01, the
  SNN's 64 calibration picks (8 for the rates), vox1 never used. Achieved mean rates:
  zca20_4t (shipped SNN gains, untouched) sust 20.85 / onset 19.23 Hz (mean 20.0, = the SNN's 20.01);
  zca40_sust 20.00; zca40_on 19.98 / 20.00; gamma40 19.98 / 20.00; mel80_rate 20.00; delta40 20.00
  (step 0.132). Gains in `calibration/calibration_spikes.json`.

## 2026-10-27/28 — features extracted (wave 3) + training smoke (wave 4)

- Extraction smoke (qphulong v85) ran 2.9 s/row/worker; `_lif`/`_delta` moved to numba (local 1.06 →
  0.69 s/row/worker, identical spikes).
- Full extraction: 12 sessions (qphulong v86-92 vox2 s01-05; jexinselena v66-67, jselena v55-57,
  longquanph v42-43 vox1 dev_01-07). qphulong v88/v91 and longquanph v40/v42 never started (stopped by the
  user, re-pushed as v92 / v43). `verify_features.py` ALL OK: vox2 249,086 rows (1,000 speakers), vox1
  116,855 rows (1,251 speakers). Achieved rates 19.4-21.5 Hz, except **delta40 17.1-19.1 Hz (~10% under
  the 20 Hz target; the calibration step was fit on shard01 only)**. 240 files, 58.20 GB, uploaded by the
  user as `qphulong/spike-encodings-input-layer` (checked byte-exact).
- Training smoke (qphulong ann-backend-triplet-fingerprints v71, 2 epochs × 300 steps per input): all three
  data paths load (spk / ceiling zca80 / mel); 285 ms/step on a T4.

## 2026-10-28 — RESULT: the screen (wave 5) — spiking at 20 Hz keeps the identity

ECAPA C=512 (ceiling recipe), 10 epochs, train vox2 s01-05 (k=8 + 1 aug copy, 249,086 rows, 1,000
speakers), eval full vox1 (116,855 clips, same-session pairs excluded). 8 runs, 2 per account, all
COMPLETE (~95 min each). Logs `results/log_*`, parsed `results/screen.json` (each log's own `input` line
checked against its label).

| input | run | best EER (epoch) | last EER | rank-1 | vs zca80 |
|---|---|---|---|---|---|
| mel80 (no spikes, reference) | quanphulong03 v5 | **0.0591** (9) | 0.0591 | 0.876 | −27% |
| spk:zca40_sust | phlongquan v5 | 0.0790 (7) | 0.0790 | 0.780 | −2% |
| spk:mel80_rate | quanphulong03 v4 | 0.0795 (9) | 0.0795 | 0.766 | −1% |
| zca80 drive (no spikes, reference) | qphulong v73 | 0.0807 (8) | 0.0809 | 0.774 | — |
| spk:zca20_4t (the SNN's input) | qphulong v72 | 0.0821 (7) | 0.0832 | 0.750 | +2% |
| spk:zca40_on | phlongquan v6 | 0.0873 (8) | 0.0875 | 0.734 | +8% |
| spk:gamma40 | phulongquan02 v3 | 0.0922 (9) | 0.0922 | 0.694 | +14% |
| spk:delta40 | phulongquan02 v4 | 0.1624 (9) | 0.1624 | 0.391 | +101% |

Reading (against the DESIGN rule fixed before the runs: within ~20% of the zca80 drive = spiking keeps
identity):

- **5 of 6 spike encodings pass.** Turning the ZCA cochleagram into 20 Hz adaptive-LIF spike counts costs
  nothing measurable: zca40_sust, mel80_rate and the SNN's own zca20_4t sit within ±2% of the drive they
  were made from. Every run but mel80 has flattened by epoch 9 (ep8→9 change ≤ 0.0007), so 10 epochs is
  enough for this comparison; differences of ~2% are within run-to-run noise (single seed each).
- **The SNN's current input (zca20_4t) is not the bottleneck.** The best alternative (zca40_sust, 0.0790)
  is only 4% better — not worth re-plumbing the SNN for.
- **Onset neurons do not help.** zca40_on (sust + onset) is worse than zca40_sust (sust ON/OFF) at the same
  80 neurons; gamma40 (sust + onset, gammatone) is worse again.
- **delta40 fails** (2× the drive EER). Its rate was ~10% low (~18 Hz), but that is far too small a
  shortfall to explain a doubling; send-on-delta of log-energy throws away the level information the
  others keep.
- **The front end, not the spiking, is where identity is lost before the SNN**: mel80 (0.059) beats the
  ZCA drive (0.081) by 27% on this subset, as it did at full scale in lab_02_ceiling (0.029 vs 0.036).
  Note mel80_rate (spiked mel) lands with the ZCA family, not with mel80 — so spiking mel *does* cost
  ~35% here; with ZCA it costs nothing. Open question, not tested here.
- Versus the SNN's fingerprint backend (EER 0.163, full scale): even this 1/6-data screen of the raw input
  spikes is 2× better. Confirms lab_02_ceiling: the loss is in the STDP/fingerprint step.

Next (user decides): rate scan of the winner (5/10/20/50/100 Hz); 1 ms check is not triggered (winner is
not gamma40 or delta40).

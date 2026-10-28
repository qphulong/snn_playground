# lab_02_ecapa_on_spike_encoding — which spike encoding keeps the speaker identity?

Opened 2026-10-27 by the user, next to lab_02 and lab_02_ceiling (not a successor). lab_02_ceiling
showed that the SNN's input drive carries the speaker identity (ECAPA vox1 EER 0.036, log-mel 0.029)
while the STDP fingerprint reaches 0.163. This lab removes STDP and the hidden layer: an ECAPA-TDNN
learns directly from the spike counts of the 80 input neurons, for several encodings at the same
20 Hz mean rate, to find which encoding spikes best and what spiking itself costs.

Design: `DESIGN.md` (approved 2026-10-27). Plan: `PLAN.md`. Experiments: `DIARY.md`.

Copied (snapshots, not imported):
- from `lab_02_ceiling` @ 7f4fab2: `snnfp/{__init__,encoders,audio}.py`,
  `calibration/calibration_B_hz20_in20.json` (the full-scale SNN's ZCA and gains).
- from `lab_02` @ 7f4fab2: `snnfp/network.py` (only for the test that the spike generator here is
  bit-identical to the SNN's input layer).

Comparable numbers (same reader and protocol, full data): zca80 drive 0.036, mel80 0.029, SNN 0.163.

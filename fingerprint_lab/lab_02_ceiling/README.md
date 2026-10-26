# lab_02_ceiling — how much speaker identity is in the SNN's input?

Opened 2026-10-25 by the user, next to lab_02 (not its successor). After lab_02's second layer and
delay taps added nothing, and per-clip STDP was shown to forget its starting weights, the question
became whether the zca20 input itself caps the fingerprint. This lab trains a standard speaker model
(ECAPA-TDNN) directly on the SNN's input frames, with no SNN, plus the same model on log-mel as a
control. Design: `DESIGN.md` (approved 2026-10-25). Experiments: `DIARY.md`.

Copied from `lab_02` @ 051f321 (snapshot, not imported):
- `snnfp/encoders.py`, `snnfp/audio.py`: the zca20 encoder and the augmentation, unchanged.
- `calibration/calibration_B_hz20_in20.json`: the full-scale SNN's ZCA matrix and gains.

Comparable numbers: SNN fingerprint + attention backend 0.163 (lab_01 v64), same protocol.

**Result (2026-10-26):** ECAPA on the SNN's own input frames reaches vox1 EER 0.036 after 9 epochs
(still falling); the log-mel control 0.029 after 22. The zca20 encoding keeps the speaker identity;
the gap to the SNN's 0.163 is lost in the STDP / fingerprint step. Numbers: `results/ceiling_runs.json`,
details: `DIARY.md`.

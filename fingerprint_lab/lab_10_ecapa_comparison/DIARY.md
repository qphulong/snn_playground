# lab_10_ecapa_comparison diary

## 2026-11-30 — lab opened

User: "use input co-activation for C2, open lab 10". The professor asked for ECAPA on the same protocol as the SNN and
"how much SNN is smaller than ECAPA"; the user chose a full comparison lab instead of a single run.

Agreed in discussion (PLAN.md):
- Arms S (lab_09 B, 0.0679), C1 (shuffled, 0.1508, have), C2 (same backend on input co-activation, no SNN),
  E1 (ECAPA C=1024 mel), E2 (ECAPA on our cochlea input), E3 (small ECAPA, backprop weights = our backend's).
- Metrics: accuracy (EER, minDCF, VoxCeleb1-O, length curve), size by kind (backprop / no labels / fixed), compute per
  stage per s of audio, wall time, training cost, labels needed; structural rows for 2-stage vs end-to-end.
- Weight counts include backprop weights for both systems (user).
- C2 definition = lab_07's C0 (rates + zero-lag co-activation, all pairs). Framing as recorded 2026-11-14: C2 says
  which encoding the same backend finds easier to use, not which holds more information.

Code copied (README). Open questions in PLAN.md section D; nothing runs before the user answers them.

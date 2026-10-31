# lab_04 — diary

## 2026-10-31 — lab opened (nothing run)

User: "close lab 3, prepare the lab 4 directory, but dont do anything yet, i want a html file to
study the new architecture first". lab_03 closed (closing notes in its DIARY / README). lab_04 =
lab_03 full-scale tools + lab_03_sound_types screen tools (README). `ARCHITECTURE.html`: study guide
for F_sparse24 (pipeline, neuron model, fixed + plastic synapse pair, the real seed-0 routing pattern,
why the routing must be fixed and data-free, per-clip schedule, example plastic weights from the
screen run v_sparse, the reader, old vs new table, lab_03 learning curves, leak check, knob list).

Candidate knobs (proposed 2026-10-31, not decided): k (8), weak (0.05), alpha (0.75), H (24),
inh (1.0), routing seed, STDP scale (x0.25), passes (16/8), vth_jump / tau_vth (0.05 / 2 s),
hidden rate (20 Hz). Yardstick: screen weights-only mlp EER < 0.207 by >= 0.01 before full scale.

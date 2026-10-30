# fingerprint_lab

One folder per lab. Each lab is a self-contained snapshot: code, `README.md` (what it is, how to
run it, the Kaggle protocol) and `DIARY.md` (every experiment, decision and result). A new lab is
opened only when the user decides to, usually after a breakthrough; it starts as a copy of the
previous lab's code with a fresh diary. Older labs are not edited afterwards.

| lab | started | from | question | best vox1 EER |
|---|---|---|---|---|
| [lab_01](lab_01/) | 2026-10-23 | `training/tonotopic_plasticity_bound_fingerprint_analysis/` @ 3b00b6b | improve the STDP network so the fingerprint carries more speaker identity | 0.174 -> 0.163 (B_hz20_in20, firing rate ~20 Hz) |
| [lab_02](lab_02/) | 2026-10-24 | `lab_01` @ 39d20ef | other SNN architectures (first: layer-wise tonotopic pyramid) | 0.163 (start) |
| [lab_02_ceiling](lab_02_ceiling/) | 2026-10-25 | `lab_02` @ 051f321 (encoder only) | side lab: how much identity is in the SNN's zca20 input (ECAPA on the input, no SNN) | – |
| [lab_03_sound_types](lab_03_sound_types/) | 2026-10-30 | `lab_02` @ 56aa80d | does input co-activation per sound type carry more identity than whole-clip? (no STDP) | – (screen: no pass, 0.258 vs 0.230) |

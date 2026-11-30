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
| [lab_03_sound_types](lab_03_sound_types/) | 2026-10-30 | `lab_02` @ 56aa80d | what the weights record; per-sound-type co-activation (no pass), session dominance, CMN (negative); exp 4: fully connected soft-WTA + data-free sparse fixed routing (pass) | screen weights 0.207 (v_sparse) |
| [lab_03](lab_03/) | 2026-10-30 | `lab_03_sound_types` exp 4 (v_sparse) + `lab_02` full-scale tools | fully connected soft-WTA, data-free sparse fixed routing (F_sparse24) at full scale | 0.109 (F_sparse24) |
| [lab_04](lab_04/) | 2026-10-31 | `lab_03` + `lab_03_sound_types` screen tools | configuration search for F_sparse24; joining independent routings | 0.097 (F_sparse24x3) |
| [lab_05](lab_05/) | 2026-11-06 | `lab_04` @ 513a941 | three kernels with different STDP time scales and rates (20/10/5 Hz), joined (screen no pass); one wider network F_sparse120 at full scale | 0.0965 (F_sparse120, ties lab 4; closed, not positive) |
| [lab_06](lab_06/) | 2026-11-12 | `lab_05` @ 138c09f | different methods on the F_sparse24 trio: routes learned from one person, plastic hidden-to-hidden synapses, clip length; then 15 s windows at full scale | CLOSED 2026-11-14, positive: 15 s windows full-scale EER 0.0721 (lab 4 0.0971), shuffled 0.1608, gap 0.0887 (rule 0.094 missed, accepted), leak check clean |
| [lab_07](lab_07/) | 2026-11-14 | `lab_06` @ a4b3417 | screen lab: C0 control (stopped, outside the claim), per-neuron tau, E/I network, STDP-rule tweaks, reset vs persist, designed routing, crops, 30 s sessions | CLOSED 2026-11-23: only 30 s sessions passed (screen trio 0.1385 / 0.1367), taken to lab_08 |
| [lab_08_fullscale_30s](lab_08_fullscale_30s/) | 2026-11-20 | `lab_06` full-scale scripts @ 657f481 | F_sparse24x3 on 30 s windows (6 pieces, k 2) at full scale; protocol = lab_06 15 s run, only the window changes | CLOSED 2026-11-23, positive: 0.0698 (3 backend seeds 0.0696 ± 0.0006 vs 15 s 0.0718 ± 0.0003), shuffled 0.1519, leak clean |
| [lab_08_cut_shuffle](lab_08_cut_shuffle/) | 2026-11-23 | `lab_07` @ e1b556a | a fresh random cut-and-shuffle of the 30 s clip on every STDP pass; screen first | CLOSED 2026-11-23, NO PASS: every cut-and-shuffle arm (4-256 pieces) ties the unshuffled 30 s run; CS16 trio 0.1407 / 0.1359 vs 0.1385 / 0.1367 |
| [lab_08_pass_protocol](lab_08_pass_protocol/) | 2026-11-23 | `lab_08_cut_shuffle` @ 542c520 | which passes the fingerprint averages (last n, window a..b, 4-32 passes) + convergence check; screen at 30 s | CLOSED 2026-11-23, TIE at 1/8 cost: weights converge by pass 2; no window beats 16 passes; 2-pass trio ties it (0.1402 / 0.1363 vs 0.1385 / 0.1367) -> 8x cheaper extraction |
| [lab_09_fullscale_2pass](lab_09_fullscale_2pass/) | 2026-11-23 | `lab_08_fullscale_30s` @ 55077ee | full scale: F_sparse24x3 with the 2-pass fingerprint, every 30 s VoxCeleb2 window (per-session resampling in the backend), eval = lab_08's | CLOSED 2026-11-26, positive: B (all windows) 0.0679 ± 0.0003 over 3 backend seeds (best 0.0676) = new best; A (2 passes, lab_08 data) 0.0707 ± 0.0002 passes; shuffled 0.1508 (gap 0.0832), leak clean |
| [lab_10_ecapa_comparison](lab_10_ecapa_comparison/) | 2026-11-30 | `lab_09_fullscale_2pass` + `lab_07` C0 + `ecapa_baseline.ipynb` @ ef1491b | our system (STDP + ANN) vs ECAPA on the same protocol: accuracy, size by kind, compute, time, labels; controls C1 shuffled / C2 input co-activation / E3 same backprop budget | open |

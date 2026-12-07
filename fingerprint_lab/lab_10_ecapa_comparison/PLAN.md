# lab_10 plan: our system vs ECAPA on the same protocol (2026-11-30)

**CLOSED 2026-12-07** — results and verdict in DIARY.md (final table incl. E4, closing entry).

Every Kaggle push, launch, download and upload needs the user's go.

Why: the professor asked for (1) ECAPA on the same protocol as the SNN and (2) how much smaller the SNN is. Our system
has two stages (STDP without labels -> frozen fingerprint -> ANN backend with labels); ECAPA is one network trained end
to end with labels. So the lab also measures which stage does the work.

Framing (2026-11-14 correction holds): STDP is a function of its input and adds no information. Every comparison here
asks which encoding a given reader finds easier to use, never "STDP holds more than the input".

## A. Arms

| arm | what | why | status |
|---|---|---|---|
| **S** | lab_09 B: F_sparse24x3, 2 passes, every 30 s window, backend | our system | have it: EER 0.0679 ± 0.0003 |
| **C1** | same backend on shuffled SNN weights | the backend alone, no speaker info in its input | have it: 0.1508 (seed 1234) |
| **C2** | same backend on the input co-activation (user, 2026-11-30): rates + zero-lag co-activation C0 of the SNN's input spikes, all pairs (lab_07 `c0_control.py` definition), no SNN | how much the SNN's encoding helps the backend vs its raw input | new |
| **E1** | ECAPA C=1024 on mel, standard recipe | reference ceiling | new |
| **E2** | ECAPA C=1024 on our cochlea input (zca80) | front end vs encoder | new |
| **E3** | small ECAPA on mel, backprop weights ≈ our backend's | same labelled-learning budget | new |

## B. Shared protocol

| item | setting |
|---|---|
| train | full VoxCeleb2 (as S) |
| test | the same 33,055 VoxCeleb1 30 s windows, same retrieval eval as `ann_backend.py` |
| seeds | 3 per arm, mean ± sd |

## C. Metrics

| # | group | metric | how | S | ECAPA arms |
|---|---|---|---|---|---|
| 1 | accuracy | EER | same eval, 3 seeds | 0.0679 | measure |
| 2 | accuracy | minDCF (p = 0.01, 0.05) | from the same scores | measure | measure |
| 3 | accuracy | VoxCeleb1-O EER | standard trial list | measure | measure (E1 at least) |
| 4 | accuracy | EER vs test length 5 / 10 / 15 / 30 s | crop test audio | measure (extraction) | measure |
| 5 | size | weights learned by backprop | count | backend only | all |
| 6 | size | weights learned without labels | count | 5,760 (STDP) | 0 |
| 7 | size | fixed weights | count | cochlea, routing synapses | mel filters |
| 8 | size | model memory (bytes) | file size | measure | measure |
| 9 | compute | front end, ops per s of audio | count / profile | gammatone cochlea | mel |
| 10 | compute | encoder, ops per s of audio | SNN: synaptic events from real spikes; ECAPA: MACs from a profiler | measure | measure |
| 11 | compute | backend / head, MACs per embedding | profiler | measure | (inside encoder) |
| 12 | time | wall time to embed 30 s, same CPU, 1 thread, per stage | timer | partly known: decode 0.30 / cochlea 1.53 / SNN 0.31 s | measure |
| 13 | time | ECAPA embed time on GPU | timer, reference | – | measure |
| 14 | training | ops to learn | ECAPA ~3 x forward x epochs x audio; S: synaptic events x 2 passes x audio + backend backprop | from counts | from counts |
| 15 | training | hardware time | GPU / CPU hours | ~300 CPU session-h extraction + backend | measure |
| 16 | training | labels needed | which parts use speaker labels | backend only | everything |

Structural rows (text / table, no measurement): how it is trained (2 stages vs 1); what the trained part sees (the
backend sees only the 3 x 80 x 24 fingerprint, never audio); making one embedding (S learns on the test clip itself,
2 STDP passes, then one backend pass; ECAPA one forward pass).

Main paper table = rows 1, 2, 5, 6, 10, 12, 16. Left out: shuffled control / leak check on ECAPA (they test our
weights), energy estimates (footnote at most), EER vs number of labelled speakers (later lab).

Story: S vs C1 = the weights carry the speaker; S vs C2 = the SNN's encoding is easier for the backend to use than the
raw input; S vs E3 = same labelled budget; S vs E1 = distance to full ECAPA and at what cost.

## D. Protocol decisions (2026-11-30, my defaults)

The user said "freely prepare everything ... stop at real push", so these are my defaults, built into the code. Each
is one flag or one line to change before the real pushes.

1. **ECAPA training audio = S's rows.** The same windows, clean + 2 corrupted copies (lab_09 rows, same seeds), and the
   same per-epoch sampling as S (<= 2 windows per session at random, clean row + 1 corrupted row, 441,344 rows per
   epoch), 40 epochs, batch 256 (S's backend: 40 epochs, batch 256). ECAPA keeps its own recipe inside that:
   2 s random crops, SpecAugment, Adam 1e-3 x 0.97 per epoch, AAM m 0.2 s 30.
   **Storage cut (disk):** each training row stores ONE third of its window. The clean row and its 2 copies get the
   window's 3 thirds in a seeded order, so all of a window's audio is kept once (one third clean, two thirds
   corrupted). The eval rows keep the whole window. Full windows x 3 rows would be ~330 GB; thirds ~110 GB.
2. **Augmentation = ours** (noise / babble / reverb / reverb+noise, generated, no MUSAN / RIR) for every arm.
3. **C2 on the full B data** (every window, clean + 2 copies), computed in the same CPU wave as the frames, since that
   wave is needed anyway. C2 token = input neuron i: [C0 row i (80), input rates (80), own rate] = 161 numbers, the same
   shape as S's token; same backend (0.64M weights), 80 tokens instead of 72.
4. **E3 = ECAPA with every width x C/1024**, C = 184: 652,879 backprop weights vs S's backend 634,881.
5. **Length curve (row 4): not in this lab** (needs extra SNN extraction). Left for the ablation lab.
6. **VoxCeleb1-O (row 3): not built yet.** Our eval is the 33,055 windows. Vox1-O utterances are ~8 s, so S on them
   is a short-audio point.
7. **ECAPA time:** measured in the GPU smoke. C=1024 needs ~19 min per epoch (13 train + 6 eval), so 40 epochs is
   ~12.7 h = 2 sessions per seed with resume. E3 is ~3 min per epoch, so 3 seeds fit in one session.
8. **Reading rule:** two arms differ if their 3 seeds do not overlap (as lab_08 / lab_09).

## E. Steps

| step | what | where | who |
|---|---|---|---|
| 1 (done) | complexity, local (`complexity.py`, results/complexity.json) | local | |
| 2 (done, my defaults) | section D | | user may change |
| 3 (done) | `ecapa10.py` (E1-E3), `build_ecapa_notebook.py`; local CPU tests incl. resume | local | |
| 4 (done) | `features10.py` (C0 + frames in one pass), C0 in `ann_backend.py`, minDCF; local checks vs lab_09 / lab_02 | local | |
| 5 (done) | Kaggle smokes: CPU features vox2 / vox1, GPU ECAPA (E1 / E2 / E3), GPU C2 backend | Kaggle | user allowed smokes |
| 5b (done) | S re-scored with minDCF (`s_rescore.py`) | local | |
| 6 | **feature wave** (72 CPU sessions, lab_09's rows, 2 waves) | Kaggle CPU | **user's go** |
| 7 | download, verify, flatten -> 3 datasets, **upload** (user), share with the 8 accounts | local / Kaggle | **user** |
| 8 | **GPU round 1** (8 sessions: E1 x3, E2 x3, E3 3 seeds, C2 3 seeds), then **round 2** (6 resumes) | Kaggle T4 | **user's go** |
| 9 | tables (accuracy + cost), DIARY | local | |

## F. Ready to push (each line needs the user's go)

| what | command (in this folder) | cost |
|---|---|---|
| wave 1 (38 CPU sessions) | `python make_schedule.py --wave w1 --start HH:MM` then `python launch.py --schedule kernels/schedule_L10_w1.json > kernels/launch_L10_w1.log` | est. max 5.2 h / session, 126 h total |
| wave 2 (34 CPU sessions) | same with `w2` (after wave 1, as lab_09) | est. max 4.7 h, 122 h |
| fetch / verify / flatten | `python fetch10.py --schedule kernels/schedule_L10_wN.json --log kernels/launch_L10_wN.log --out outputs_wN`; `python verify10.py outputs_w1/* outputs_w2/*`; `python flatten10.py outputs_w1/* outputs_w2/* --dest upload` | ~114 GB download (mel ~74, zca ~18, C0 ~15, vox1 ~6) |
| upload (user) | DONE 2026-12-02: 4 batches into `qphulong/vox1and2-fingerprints-tripletstdp` v33-v36 (public), 792 files, 110.2 GB | |
| GPU round 1 | `python prepare_gpu_round.py --round 1 --push` | E1 / E2 ~11.5 h each, E3 ~7 h, C2 ~4 h |
| GPU round 2 | `python prepare_gpu_round.py --round 2 --push` (after round 1) | ~1.5 h each (6) |

GPU total ~90 T4 hours (8 accounts, under 30 h each per week).

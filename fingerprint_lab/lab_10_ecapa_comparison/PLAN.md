# lab_10 plan: our system vs ECAPA on the same protocol (2026-11-30)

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

## D. Open questions for the user (nothing runs before these are answered)

1. **ECAPA training audio.** The old notebook uses 1 random utterance per session; S uses every 30 s window of every
   session. Proposal: ECAPA trains on the same audio as S, with its own standard 2 s random crops (crop length is part
   of its recipe).
2. **Augmentation.** S uses generated noise / babble / reverb (no external corpus); ECAPA's standard is MUSAN + RIR.
   Proposal: ours for every arm, so no arm sees extra data.
3. **C2 data and size.** C0 cannot be computed from stored files (input spikes were not kept), so C2 needs its own
   cochlea pass over the data (the cochlea is most of lab_09's ~300 session-hours). Options: (a) full B data;
   (b) lab_08's windows only (<= 2 per session, 1 copy) and compare with arm A (0.0707), much cheaper.
   C0 all pairs + rates = 3,240 numbers vs the fingerprint's 5,760; the backend's first layer is adapted to that
   input (80 input neurons as tokens, 81 numbers each), the rest unchanged.
4. **E3 size.** Target = our backend's backprop weight count, measured in step 1.
5. **Length curve (row 4)** here or in the ablation lab (it needs extra SNN extraction at 5 / 10 / 15 s).
6. **VoxCeleb1-O (row 3).** Its utterances are ~8 s, shorter than our 30 s windows; S on them is a short-audio point.
7. **ECAPA time budget.** C=1024, 80 epochs on all of VoxCeleb2 is many T4 hours, more than one 12 h Kaggle session
   per seed: the notebook needs checkpoint + resume across sessions. Exact time from the smoke.
8. **Reading rule** (proposed): two arms differ only if their 3 seeds do not overlap (as lab_08 / lab_09).

## E. Steps

| step | what | where | who |
|---|---|---|---|
| 1 | complexity, local: count weights by kind (rows 5-8) for S's backend, STDP, ECAPA C=1024 / E3; SNN synaptic events per s from a local run; ECAPA MACs by profiler; wall time per stage on this CPU (rows 9-12) | local | |
| 2 | user answers section D | | **user** |
| 3 | ECAPA notebook to the lab protocol (data, eval = 33,055 windows, augmentation, resume, minDCF, timing); E2 front end; local verify | local | |
| 4 | C2: co-activation extraction script (on the SNN's exact input) + backend input adapter; local smoke | local | |
| 5 | Kaggle smokes (ECAPA, C2 extraction) | Kaggle | **user's go** |
| 6 | E1 / E2 / E3 runs, 3 seeds | Kaggle T4 | **user's go** |
| 7 | C2 extraction wave + backend, 3 seeds | Kaggle | **user's go** |
| 8 | minDCF for every arm from saved scores; VoxCeleb1-O; final tables | local | |

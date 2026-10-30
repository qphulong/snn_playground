# lab_03_sound_types — is there more speaker identity in co-activation per sound type?

Opened 2026-10-30 by the user, after lab_02 (spike encoding screen 2026-10-28: the SNN's input keeps
the identity, the loss is in the STDP / fingerprint step). Experiments: `DIARY.md`.

Question: a clip's STDP weights record which inputs fire together, averaged over the whole clip.
On the screen that summary (input rates + zero-lag co-activation, mlp EER 0.2296) ties the weights
(0.234). A voice is many sound types, each said a bit differently by each speaker; one average mixes
them. If the same co-activation table measured separately for each sound type carries clearly more
identity, hidden neurons that specialise by sound type (strong competition) are worth building.

Copied from `lab_02` @ 56aa80d (snapshot, not imported): `snnfp/`, `evaluate.py`, `screen.py`,
`step0_lags.py`, `results/split.json`, `results/step0_lags.json` (baseline). `cache` -> `../lab_01/cache`
(the screen's zca20 encoder cache, 6000 clips).

Run (local, CPU, no STDP, no Kaggle):

    ../../venv/bin/python sound_types.py      # -> results/sound_types.json, runs/*.npz (reused)

Comparable numbers (screen, same 6000 clips, same readers): rates + C0 0.2296 mlp / 0.2137 lda,
SNN B_hz20_in20 weights 0.234 mlp. Not comparable: full-scale 0.163 (more data).

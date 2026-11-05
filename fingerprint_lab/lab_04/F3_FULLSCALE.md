# F_sparse24x3 at full scale: launch plan

Status 2026-11-05: **full-scale win.** v78 real 0.0971 / 0.0995 / 0.0977, v79 shuffled best 0.1909, gap 0.0938, leak check clean. See `DIARY.md`.
Every push, launch and download needs the user's go. Protocol as `FULLSCALE_PROTOCOL.md`.

## What it is

Three independent F_sparse24 networks, routing seeds 0, 1, 2: `F_sparse24`, `F_sparse24_s1`, `F_sparse24_s2` in
`snnfp/variants.py`. Inhibition only inside each network. Same clips and input spikes. Fingerprint = 72 neurons x 80 inputs.
**All three are extracted fresh (user's decision).** The stored lab_03 files are not used.

Screen: weights mlp 0.1988, lda 0.2429 (lean, not a win; the user chose to test it). Other seed trios: 0.2001 / 0.2458,
0.2008 / 0.2446, 0.2025 / 0.2481, so the typical value is about 0.2005 / 0.245, and this trio is a little lucky.

## To count as better than F_sparse24 (0.1088 best, 0.1115 mean ep10-39, 0.1098 final; shuffled 0.1906)

- Real beats F_sparse24 on best, mean and final.
- Gap between shuffled and real at least 0.082.
- Leak check clean.

## Steps

| # | Step | Where | Cost | Status |
|---|---|---|---|---|
| 1 | Local smoke: extraction, verify, backend join and shuffled | Local | | Done |
| 2 | Kaggle extraction smoke, `kernels/qphulong__snnfp-vox2-s31-k8-f3smoke` (vox2 s31, 200 utterances, 3 seeds) | qphulong, CPU | About 10 min | Done: qphulong v1, 15 min, verify ALL OK |
| 3 | `verify_outputs.py` on it; `fix_exc.py <dir> F_sparse24_s1 F_sparse24_s2` writes the exc_scale values to ship | Local | Small download | Done: seed 1 21.368870661442717, seed 2 21.669572316239066 |
| 3b | Second smoke `kernels/qphulong__snnfp-vox2-s31-k8-f3tog` (same 200 utterances, networks together); must equal the first smoke exactly | qphulong, CPU | Done: qphulong v1, 5 min, 182 s per 400 fp | See `DIARY.md` |
| 4 | **One extraction wave**: 38 sessions on 8 accounts, all 3 networks together in each | Kaggle CPU | Largest shard about 7.3 h, about 204 session-hours | Done: pushed 2026-11-03, all 38 COMPLETE, versions in `fetch_outputs.py --set F3` |
| 5 | Download, verify (one exc_scale per seed everywhere; rows equal across seeds) | Local | 21.7 GB | Done: `outputs_f3/`, verify ALL OK |
| 6 | Upload all 114 files as one dataset (user) | User | | Done: `qphulong/vox1and2-fingerprints-tripletstdp`, 114 files, sizes equal, 3 files byte-identical; local copies deleted |
| 7 | Backend smoke `--version F_sparse24 --join F_sparse24_s1,F_sparse24_s2 --smoke`: RAM and ms/step | qphulong, T4 | About 30 min | Done: v77, peak 20.6 GB, 37 ms/step |
| 8 | Backend real and `--shuffle-weights`, 40 epochs, settings as v75 / v76 | T4 | Unknown until step 7; v75 took 1.4 h, 72 tokens cost more | Done: v78, v79, about 2.9 h each |
| 9 | `leak_check.py`, extended to the joined fingerprint | Local | Small download | Done: clean, `results/leak_check_join3.json` |

Launch, one wave (`kernels/schedule_F3_draft.json`; the times are placeholders):

```
python launch.py --together --schedule kernels/schedule_F3_draft.json --versions F_sparse24 F_sparse24_s1 F_sparse24_s2 \
    --calibration calibration/exc_fixed/calibration_F_sparse24.json calibration/exc_fixed/calibration_F_sparse24_s1.json calibration/exc_fixed/calibration_F_sparse24_s2.json
```

## Decisions made while preparing

- **One wave (user's idea).** The networks only share the input. Each clip is loaded and encoded once, then the three existing networks run on the same
  currents, and one file per seed is written. Timed: encoding 65% of a fingerprint, network 35%, so 3 networks cost about 1.7 times one: about 7.3 h on the largest shard, under the 11.3 h limit.
  Checked locally: every array identical to separate runs, on 240 rows and all 3 seeds, including a resume from saved parts.
- **Seed 0 keeps exc_scale 21.669572316239066.** Otherwise a flip in the calibration's last step (seen in lab_03: 21.67 vs 21.97)
  would change the baseline network and mix that into the comparison. Fresh extraction, same constant.
- **Seeds 1 and 2 get their exc_scale once, from the Kaggle smoke, then ship it** in every session, the lab_03 fix.

## Risks to watch

- **RAM:** weights are 18.0 GB train + 1.3 GB eval, about 3 times F_sparse24. A T4 session has about 30 GB. Only step 7 can show if it fits.
- **Backend time:** 72 tokens instead of 24; attention cost grows faster than the token count.
- **Before pushing:** commit the code, otherwise labels read `code@...+dirty`.
- Local smoke data is unfit for `--shuffle-weights` when one speaker holds over half of the rows: no valid permutation exists and it loops forever.
  Tested on data with sessions relabelled as speakers. Full scale is fine (v76 ran).

# lab_08_fullscale_30s

Opened 2026-11-20 by the user: a dedicated lab for the full-scale run of the champion (F_sparse24x3) on 30 s
windows (6 consecutive ~5 s pieces of a session), following lab_07's screen (30 s trio 0.1385 / 0.1367 vs 15 s
0.1481 / 0.1529). Protocol = lab_06 full scale on 15 s windows (EER 0.0721); only the window changes.

- Plan, data counts, rules, steps: `PLAN.md`
- Log of what was run and found: `DIARY.md`
- Code: lab_06's full-scale scripts, copied unchanged (`fullscale.py`, `build_kaggle_notebook.py`, `launch.py`,
  `push.py`, `fetch_outputs.py`, `verify_outputs.py`, `build_ann_notebook.py`, `ann_backend.py`, `leak_check.py`,
  `fix_exc.py`, `snnfp/`). How the Kaggle runs work: `../lab_06/FULLSCALE_PROTOCOL.md`, `../lab_06/JOINED_FULLSCALE.md`.

Status: wave W6 (38 sessions) complete, downloaded to `outputs_w6/` and verified ALL OK; next = dataset upload (user), then backend smoke.

# lab_02 — other SNN architectures for the speaker fingerprint

Started 2026-10-24 as a copy of `fingerprint_lab/lab_01/` (code at commit 39d20ef; lab_01 is kept
unchanged). A new lab is opened only when the user decides to (usually after a breakthrough).

**State at the start of this lab.** lab_01 found that the firing rate matters: B_final retuned to
~20 Hz hidden / ~20 Hz input (**B_hz20_in20**) lowered the full-scale vox1 EER from 0.174 to
**0.163** (attention backend, v64) and widened the real-vs-shuffled weight gap from 0.012 to
**0.020** (v63). The reader and the amount of training data are not the limit, so the next gains
have to come from the network itself. This lab tries other STDP architectures.

## Baseline to beat

| | B_hz20_in20 (current network) |
|---|---|
| input | 20 zca20 bands x (sust ON, onset ON, sust OFF, onset OFF) = 80 neurons, ~20 Hz |
| hidden | 40 (2 per band), each wired to bands within +-5, ~20 Hz, lateral inhibitory STDP |
| learning | triplet STDP, 8 passes over the clip (state reset each pass, weights kept), L1 weight budget |
| fingerprint | weight image (4, 11, 40) + whole-clip spike counts |
| local screen (mlp reader) | full 0.234, weights only 0.234 (`results/eval_B_hz20_in20.json`) |
| full scale (attention backend) | EER 0.163 best / 0.167 mean, rank-1 0.402; shuffled weights 0.183 |

Rules carried over: every layer is calibrated to ~20 Hz; every candidate gets the
shuffled-weights control; screen locally first, full scale only after the user's go.

## Layout

Same tools as lab_01 (`snnfp/` network + encoders, `screen.py` / `evaluate.py` local screen,
`fullscale.py` + `build_kaggle_notebook.py` / `launch.py` / `push.py` / `verify_outputs.py` /
`fetch_outputs.py` for full-scale extraction, `ann_backend.py` + `build_ann_notebook.py` for the
backend). Full-scale procedure and pitfalls: `FULLSCALE_PROTOCOL.md`. Since 39d20ef full-scale
files hold no per-frame spike counts (`fullscale.py --frames` to keep them).

`cache` is a symlink to `../lab_01/cache` (2.2 GB zca20 screen features + `zca20_cal.npz`,
gitignored; also on Kaggle as `qphulong/fp-screen-zca20-cache`). `results/` starts with the screen
split and the two reference evals (B_final = `B_r5_h40`, B_hz20_in20). Pushes are logged in
`kernels/PUSH_LOG.md` (fresh; Kaggle version numbers continue from lab_01's log).

Experiments, decisions and results: `DIARY.md`.

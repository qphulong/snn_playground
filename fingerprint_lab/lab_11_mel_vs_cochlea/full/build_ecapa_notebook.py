"""build_ecapa_notebook.py — lab_10: the Kaggle GPU (T4) notebook that runs ecapa10.py (arms E1 / E2 / E3).

Adapted from lab_02_ceiling/build_train_notebook.py: an account's existing GPU notebook (ann-backend-triplet-fingerprints)
pushed as a new version, heartbeat, ecapa10.py + ann_backend.py (window table / per-session sampling) written out with
%%writefile, --frames local (frames copied once to the session's /tmp), --stop-at 11.5 h, resume across sessions.
Push with push.py (logs to kernels/PUSH_LOG.md).

  python build_ecapa_notebook.py --runs "--input mel80 --arch c1024 --smoke" "--input zca80 --arch c1024 --smoke" \
      "--input mel80 --arch small --smoke" --kernel-sources qphulong/l10feat-vox2-s31-smoke qphulong/l10feat-vox1-s07-smoke
  python build_ecapa_notebook.py --runs "--input mel80 --arch c1024 --seed 1234" --owner phlongquan        # session 1
  python build_ecapa_notebook.py --runs "--input mel80 --arch c1024 --seed 1234" --owner jselena \
      --resume-from phlongquan/ann-backend-triplet-fingerprints                                           # session 2+
Data (lab_11, real runs): qphulong/vox1and2-fingerprints-tripletstdp (snn, zca, mel0) + qphulong/snn-lab-11-temp-dataset
(mel1, mel2), flatten11.py names; the notebook globs <parent>/*/<pattern> over both mounts:
  mel80: vox2_<shard>-mel0/1/2__* (93 prefixes, a window's clean / #aug1 / #aug2 rows matched by label) + vox1_<part>-mel0__*
  zca80: vox2_<shard>-zca__* (31) + vox1_<part>-zca__* (7). One input kind per session.
"""
import argparse
import json
import os
import re
import subprocess
import time

from build_kaggle_notebook import HEARTBEAT

HERE = os.path.dirname(os.path.abspath(__file__))
SLUG, TITLE = "ann-backend-triplet-fingerprints", "ANN backend Triplet Fingerprints"   # existing GPU notebooks
DATA_OWNER = "qphulong"
MAIN, TEMP = "vox1and2-fingerprints-tripletstdp", "snn-lab-11-temp-dataset"
# lab_11: snn / zca / mel0 in MAIN; mel1 / mel2 in TEMP (adding them to MAIN gave a Kaggle internal server error, 2026-12-10)
DATASETS = {"mel80": (MAIN, TEMP), "zca80": (MAIN,)}
# lab_11 file patterns: (train glob, eval glob, train prefixes, eval prefixes)
PATTERNS = {"mel80": ("vox2_*-mel?__meta.json", "vox1_*-mel0__meta.json", 93, 7),
            "zca80": ("vox2_*-zca__meta.json", "vox1_*-zca__meta.json", 31, 7)}
SMOKE_PATTERNS = {"mel80": ("ecapa-mel?__vox2__*", "ecapa-mel0__vox1__*"), "zca80": ("ecapa-zca__vox2__*", "ecapa-zca__vox1__*")}
STOP_H = 11.5


def git_rev():
    run = lambda *a: subprocess.run(a, cwd=HERE, capture_output=True, text=True).stdout.strip()  # noqa: E731
    rev = run("git", "rev-parse", "--short", "HEAD") or "nogit"
    return rev + ("+dirty" if run("git", "status", "--porcelain", "--", "ecapa10.py", "ann_backend.py") else "")


def lines(s):
    return s.splitlines(keepends=True)


def build(runs, owner, resume_from=None, kernel_sources=(), epochs=40, slug=SLUG, title=TITLE, fresh=()):
    """runs resume from resume_from's ckpt (if given); fresh = runs started from scratch after them, same session."""
    n_res = len(runs) if resume_from else 0
    runs = list(runs) + list(fresh)
    inputs = sorted({re.search(r"--input (\S+)", r).group(1) for r in runs})
    if not kernel_sources:
        assert len(inputs) == 1, "one input kind (= one dataset) per real session"
    flags = [r + ("" if "--smoke" in r or "--epochs" in r else f" --epochs {epochs}") for r in runs]
    label = (f"L11 ECAPA {' | '.join(flags)}{f' resume<{resume_from} (first {n_res})' if resume_from else ''} "
             f"code@{git_rev()} {time.strftime('%Y-%m-%d %H:%M')}")
    src = open(os.path.join(HERE, "ecapa10.py")).read()
    doc = src.split('"""')[1].strip()
    if kernel_sources:
        assert len(inputs) == 1, "smoke: one input kind per notebook"
        sp = SMOKE_PATTERNS[inputs[0]]
        data = (f"TRAIN = '/kaggle/input/**/{sp[0]}/meta.json'\n"
                f"EVAL  = '/kaggle/input/**/{sp[1]}/meta.json'\n"
                "print(glob.glob(TRAIN, recursive=True), glob.glob(EVAL, recursive=True), flush=True)\n"
                "assert glob.glob(TRAIN, recursive=True) and glob.glob(EVAL, recursive=True)\n"
                )
        datasets = []
    else:
        dss = DATASETS[inputs[0]]
        data = ("def find(rel):\n"
                f"    for base in (\"/kaggle/input/datasets/{DATA_OWNER}\", \"/kaggle/input\"):\n"
                "        if os.path.isdir(f\"{base}/{rel}\"):\n"
                "            return f\"{base}/{rel}\"\n"
                "    raise FileNotFoundError((rel, os.listdir(\"/kaggle/input\")))\n"
                f"DATAS = [find(d) for d in {list(dss)!r}]\n"
                "PARENT = os.path.dirname(DATAS[0])\n"
                "assert all(os.path.dirname(d) == PARENT for d in DATAS), DATAS   # one glob over every mounted dataset\n"
                f"TRAIN, EVAL = f'{{PARENT}}/*/{PATTERNS[inputs[0]][0]}', f'{{PARENT}}/*/{PATTERNS[inputs[0]][1]}'\n"
                "n_tr, n_ev = len(glob.glob(TRAIN)), len(glob.glob(EVAL))\n"
                "print(DATAS, n_tr, 'train prefixes', n_ev, 'eval prefixes', flush=True)\n"
                f"assert (n_tr, n_ev) == {PATTERNS[inputs[0]][2:]}, (n_tr, n_ev)      # lab_11 5-wave layout\n")
        datasets = [f"{DATA_OWNER}/{d}" for d in dss]
    resume = ("RESUME = '--resume ' + os.path.dirname(glob.glob('/kaggle/input/**/ckpt_*.pt', recursive=True)[0])\n"
              "print(RESUME, glob.glob('/kaggle/input/**/ckpt_*.pt', recursive=True), flush=True)\n"
              if resume_from else "RESUME = ''\n")
    cells = [
        ("markdown", f"# lab_11 — ECAPA-TDNN on the same protocol as the SNN system\n\n**Version label:** `{label}`\n\n"
                     f"Code: `ecapa10.py` in `fingerprint_lab/lab_10_ecapa_comparison/` (written out below), generated by "
                     f"`build_ecapa_notebook.py`.\n\n```\n{doc}\n```\n"),
        ("code", HEARTBEAT),
        ("code", "import os, glob, time, subprocess\n"
                 "T_START = time.time()\n"
                 f"print('session started', time.strftime('%H:%M:%S'), 'cpus:', os.cpu_count(), '| {label}', flush=True)\n"
                 "print(subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv'],\n"
                 "                     capture_output=True, text=True, timeout=60).stdout)\n"
                 "print(subprocess.run(['free', '-g'], capture_output=True, text=True, timeout=60).stdout)\n"
                 "print(subprocess.run(['df', '-h', '/tmp', '/kaggle/working'], capture_output=True, text=True, timeout=60).stdout)\n"),
        ("code", "%%writefile ecapa10.py\n" + src),
        ("code", "%%writefile ann_backend.py\n" + open(os.path.join(HERE, "ann_backend.py")).read()),
        ("code", f"FLAGS = {flags!r}\n"
                 f"STOP_AT = T_START + {STOP_H} * 3600     # no epoch starts if it would end after this\n" + data + resume),
        *[("code", f"FL = FLAGS[{i}]\n"
                   "!python -u ecapa10.py $FL --train \"{TRAIN}\" --eval \"{EVAL}\" --out /kaggle/working --frames local "
                   "--stop-at {STOP_AT}" + (" {RESUME}" if i < n_res else "") + "\n") for i in range(len(flags))],
        ("code", "import json\n"
                 "for f in sorted(glob.glob('/kaggle/working/history_*.json')):\n"
                 "    h = json.load(open(f))\n"
                 "    print(os.path.basename(f), 'cost:', json.dumps(h['cost']))\n"
                 "    print('  best:', {k: h['best'][k] for k in ('epoch', 'eer', 'eer_leaky', 'rank1', 'mindcf01', 'mindcf05')})\n"
                 "    for r in h['history']:\n"
                 "        print(f\"  ep {r['epoch']:2d} loss {r['loss']:.3f} acc {r['train_acc']:.3f} EER {r['eer']:.4f} \"\n"
                 "              f\"minDCF {r['mindcf01']:.3f} rank1 {r['rank1']:.3f} train {r['train_s'] / 60:.1f} min \"\n"
                 "              f\"eval {r['eval_s'] / 60:.1f} min\")\n"
                 "print('session', round((time.time() - T_START) / 3600, 2), 'h')\n"),
    ]
    nb = dict(cells=[dict(cell_type=t, id=f"cell-{i:02d}", metadata={}, source=lines(s),
                          **({"outputs": [], "execution_count": None} if t == "code" else {}))
                     for i, (t, s) in enumerate(cells)],
              metadata=dict(kernelspec=dict(display_name="Python 3", language="python", name="python3"),
                            language_info=dict(name="python")),
              nbformat=4, nbformat_minor=5)
    kd = os.path.join(HERE, "kernels", f"{owner}__{slug}")
    os.makedirs(kd, exist_ok=True)
    json.dump(nb, open(os.path.join(kd, f"{slug}.ipynb"), "w"), indent=1)
    json.dump(dict(id=f"{owner}/{slug}", title=title, code_file=f"{slug}.ipynb", language="python",
                   kernel_type="notebook", is_private=slug != SLUG, enable_gpu=True, enable_tpu=False,
                   enable_internet=True, keywords=["gpu"], dataset_sources=datasets,
                   kernel_sources=list(kernel_sources) + ([resume_from] if resume_from else []),
                   competition_sources=[], model_sources=[], machine_shape="NvidiaTeslaT4"),
              open(os.path.join(kd, "kernel-metadata.json"), "w"), indent=2)
    print(kd)
    print("label:", label)
    return kd


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="ecapa10.py flag strings, run one after the other")
    ap.add_argument("--owner", default="qphulong")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--resume-from", help="<owner>/<slug> whose latest output holds ckpt_<tag>.pt")
    ap.add_argument("--kernel-sources", nargs="*", default=[], help="smoke: feature smoke kernels instead of datasets")
    ap.add_argument("--slug", nargs=2, metavar=("SLUG", "TITLE"), default=(SLUG, TITLE),
                    help="notebook (default: the account's existing GPU notebook); smoke: a new one, e.g. l10-ecapa-smoke l10-ecapa-smoke")
    a = ap.parse_args()
    build(a.runs, a.owner, a.resume_from, a.kernel_sources, a.epochs, *a.slug)

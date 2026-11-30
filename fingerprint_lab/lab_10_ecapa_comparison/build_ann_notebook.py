"""build_ann_notebook.py — the Kaggle notebook that trains ann_backend.py on the fingerprint dataset.

Writes kernels/<owner>__ann-backend-triplet-fingerprints/ (default owner qphulong) as a new version
of that notebook (same slug and exact title); push with push.py, which logs to kernels/PUSH_LOG.md.

  python build_ann_notebook.py --family A --smoke
  python build_ann_notebook.py --family B --epochs 20
  python build_ann_notebook.py --family B --epochs 40 --runs "--speaker-frac 0.25" ""   # 2 runs in one session
  python build_ann_notebook.py --family B --epochs 40 --extra "--version B2_hz20 --stack l1+l2x4"
"""
import argparse
import json
import os
import re
import subprocess
import time

from build_kaggle_notebook import HEARTBEAT

HERE = os.path.dirname(os.path.abspath(__file__))
OWNER, SLUG, TITLE = "qphulong", "ann-backend-triplet-fingerprints", "ANN backend Triplet Fingerprints"
DATA_OWNER = "qphulong"                  # the dataset stays on qphulong; --owner only moves the notebook
DATASET = "vox1and2-fingerprints-tripletstdp"
STOP_H = 11.5


def git_rev():
    run = lambda *a: subprocess.run(a, cwd=HERE, capture_output=True, text=True).stdout.strip()  # noqa: E731
    rev = run("git", "rev-parse", "--short", "HEAD") or "nogit"
    return rev + ("+dirty" if run("git", "status", "--porcelain", "--", "ann_backend.py") else "")


def pinned_data(version):
    """Notebook code for an older dataset version (kernel metadata cannot pin one: `/versions/N` is refused at push).
    The dataset is always attached (mounts the latest version); a mounted copy with the right sizes is used if any (lab_09: the zip of v32, 14.7 GB, is 404 over HTTP); otherwise kagglehub downloads it over HTTP (DISABLE_KAGGLE_CACHE: the in-Kaggle attach path
    refuses new versions in pushed sessions). Stops unless every file's size equals kernels/dataset_v<version>_sizes.json."""
    sizes = json.load(open(os.path.join(HERE, "kernels", f"dataset_v{version}_sizes.json")))
    return (f"import json, glob\n"
            f"SIZES = json.loads({json.dumps(json.dumps(sizes, sort_keys=True))})\n"
            f"def size_ok(d):\n"
            f"    return [n for n, s in SIZES.items() if not os.path.exists(f'{{d}}/{{n}}') or os.path.getsize(f'{{d}}/{{n}}') != s]\n"
            f"DATA = None\n"
            f"for d in sorted({{os.path.dirname(p) for p in glob.glob('/kaggle/input/**/fp_*__vox1__dev_01.npz', recursive=True)}}):\n"
            f"    bad = size_ok(d)\n"
            f"    print('mounted', d, 'mismatching files:', len(bad), flush=True)\n"
            f"    if not bad:\n"
            f"        DATA = d\n"
            f"if DATA is None:\n"
            f"    os.environ['DISABLE_KAGGLE_CACHE'] = 'true'\n"
            f"    import kagglehub\n"
            f"    for attempt in range(1, 6):\n"
            f"        try:\n"
            f"            DATA = kagglehub.dataset_download(\"{DATA_OWNER}/{DATASET}/versions/{version}\")\n"
            f"            break\n"
            f"        except Exception as e:   # noqa: BLE001\n"
            f"            print('kagglehub try', attempt, 'failed:', repr(e)[:400], flush=True)\n"
            f"            if attempt == 5:\n"
            f"                raise\n"
            f"            time.sleep(60 * attempt)\n"
            f"    print('kagglehub', kagglehub.__version__, '->', DATA, flush=True)\n"
            f"    bad = size_ok(DATA)\n"
            f"    assert not bad, ('dataset version mismatch', len(bad), bad[:5])\n"
            f"print('dataset v{version}:', len(SIZES), 'file sizes match in', DATA, flush=True)\n")


def lines(s):
    return s.splitlines(keepends=True)


def build(family, smoke, epochs, extra="", runs=None, owner=OWNER, data_version=None, dataset=DATASET, kernel_sources=()):
    """lab_10: dataset = the dataset holding the fp_<version> files (C2: lab10-c0-fingerprints); kernel_sources =
    notebooks whose output holds them instead (smoke: the feature smoke kernels; DATA = the folder that has them)."""
    runs = runs if runs else [extra]                          # one ann_backend.py call per entry, in order
    extra = " | ".join(x or "(default)" for x in runs) if len(runs) > 1 else runs[0]
    label = (f"ANN attn {family} {'smoke' if smoke else f'e{epochs}'}{' ' + extra if extra else ''} "
             f"{f'data v{data_version} ' if data_version else ''}code@{git_rev()} {time.strftime('%Y-%m-%d %H:%M')}")
    src = open(os.path.join(HERE, "ann_backend.py")).read()
    doc = src.split('"""')[1].strip()
    base = f"--family {family} " + ("--smoke" if smoke else f"--epochs {epochs}")
    flags = [base + (f" {x}" if x else "") for x in runs]
    versions = sorted({(re.findall(r"--version (\S+)", f) or [f"{family}_final"])[-1] for f in flags}
                      | {v for f in flags for x in re.findall(r"--join (\S+)", f) for v in x.split(",")})
    cells = [
        ("markdown", f"# ANN backend — attention between hidden neurons, family {family}\n\n"
                     f"**Version label:** `{label}`\n\n"
                     f"Data: `{DATA_OWNER}/{dataset}` + kernels {list(kernel_sources)} (fingerprints {', '.join(versions)}; vox2 train, vox1 eval).\n"
                     f"Code: `ann_backend.py` in "
                     f"`fingerprint_lab/{os.path.basename(HERE)}/` (written out below).\n\n"
                     f"```\n{doc}\n```\n"),
        ("code", HEARTBEAT),
        ("code", "import os, time, subprocess\n"
                 "T_START = time.time()\n"
                 f"print('session started', time.strftime('%H:%M:%S'), 'cpus:', os.cpu_count(), "
                 f"'| {label}', flush=True)\n"
                 "print(subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv'],\n"
                 "                     capture_output=True, text=True, timeout=60).stdout)\n"
                 "print(subprocess.run(['free', '-g'], capture_output=True, text=True, timeout=60).stdout)\n"
                 "print(subprocess.run(['df', '-h', '/tmp', '/kaggle/working'], capture_output=True, text=True, timeout=60).stdout)\n"),
        ("code", f"FAMILY = \"{family}\"\n"
                 f"FLAGS  = {flags!r}\n"
                 f"VERSIONS = {versions!r}               # fp_<version>__*.npz the runs read\n"
                 f"STOP_AT = T_START + {STOP_H} * 3600     # no epoch starts if it would end after this\n\n"
                 "def find(rel):\n"
                 f"    for base in (\"/kaggle/input/datasets/{DATA_OWNER}\", \"/kaggle/input\"):\n"
                 "        if os.path.isdir(f\"{base}/{rel}\"):\n"
                 "            return f\"{base}/{rel}\"\n"
                 "    raise FileNotFoundError((rel, os.listdir(\"/kaggle/input\")))\n"
                 + (pinned_data(data_version) if data_version else
                    "import glob\nDATA = sorted({os.path.dirname(f) for f in glob.glob('/kaggle/input/**/fp_*__vox2__*.npz', recursive=True)})\n"
                    "assert len(DATA) >= 1, os.listdir('/kaggle/input')\n"
                    "if len(DATA) > 1:                      # smoke: vox2 and vox1 in different kernel outputs -> link together\n"
                    "    os.makedirs('/kaggle/tmp_data', exist_ok=True)\n"
                    "    for f in glob.glob('/kaggle/input/**/fp_*.npz', recursive=True):\n"
                    "        d = os.path.join('/kaggle/tmp_data', os.path.basename(f))\n"
                    "        if not os.path.exists(d): os.symlink(f, d)\n"
                    "    DATA = ['/kaggle/tmp_data']\n"
                    "DATA = DATA[0]\n" if kernel_sources else f"DATA = find(\"{dataset}\")\n")
                 + "for v in VERSIONS:\n"
                 "    print(DATA, len([f for f in os.listdir(DATA) if f.startswith(f'fp_{v}__')]), 'files for', v)\n"),
        ("code", "%%writefile ann_backend.py\n" + src),
        *[("code", f"FL = FLAGS[{i}]\n"
                   "!python -u ann_backend.py $FL --data {DATA} --out /kaggle/working --stop-at {STOP_AT}\n")
          for i in range(len(flags))],
        ("code", "import glob, json\n"
                 "for f in sorted(glob.glob(f'/kaggle/working/history_{FAMILY}*.json')):\n"
                 "    h = json.load(open(f))\n"
                 "    print(os.path.basename(f), 'best:', {k: h['best'][k] for k in ('epoch', 'eer', 'eer_leaky', 'rank1', 'mindcf01', 'mindcf05') if k in h['best']})\n"
                 "    for r in h['history']:\n"
                 "        print(f\"  ep {r['epoch']:2d} loss {r['loss']:.3f} acc {r['train_acc']:.3f} \"\n"
                 "              f\"EER {r['eer']:.4f} leaky {r['eer_leaky']:.4f} rank1 {r['rank1']:.3f}\")\n"),
    ]
    nb = dict(cells=[dict(cell_type=t, id=f"cell-{i:02d}", metadata={}, source=lines(s),
                          **({"outputs": [], "execution_count": None} if t == "code" else {}))
                     for i, (t, s) in enumerate(cells)],
              metadata=dict(kernelspec=dict(display_name="Python 3", language="python", name="python3"),
                            language_info=dict(name="python")),
              nbformat=4, nbformat_minor=5)
    kd = os.path.join(HERE, "kernels", f"{owner}__{SLUG}")
    os.makedirs(kd, exist_ok=True)
    json.dump(nb, open(os.path.join(kd, f"{SLUG}.ipynb"), "w"), indent=1)
    json.dump(dict(id=f"{owner}/{SLUG}", title=TITLE, code_file=f"{SLUG}.ipynb", language="python",
                   kernel_type="notebook", is_private=False, enable_gpu=True, enable_tpu=False,
                   enable_internet=True, keywords=["gpu"], dataset_sources=[] if kernel_sources else [f"{DATA_OWNER}/{dataset}"],
                   kernel_sources=list(kernel_sources), competition_sources=[], model_sources=[],
                   machine_shape="NvidiaTeslaT4"),
              open(os.path.join(kd, "kernel-metadata.json"), "w"), indent=2)
    print(kd)
    print("label:", label)
    return kd


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", choices=("A", "B", "F"), required=True)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--owner", default=OWNER, help="account that owns the notebook (token in ~/.kaggle/accounts)")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--extra", default="", help="more ann_backend.py flags, e.g. '--batch 512'")
    ap.add_argument("--data-version", type=int, help="pin an older dataset version (fetched with kagglehub)")
    ap.add_argument("--runs", nargs="+", help="several runs in one session: one flag string each ('' = default)")
    ap.add_argument("--dataset", default=DATASET, help="lab_10 C2: lab10-c0-fingerprints")
    ap.add_argument("--kernel-sources", nargs="*", default=[], help="lab_10 smoke: <owner>/<slug> outputs holding the npz")
    a = ap.parse_args()
    assert not (a.runs and a.extra), "--runs or --extra, not both"
    build(a.family, a.smoke, a.epochs, a.extra, a.runs, a.owner, a.data_version, a.dataset, a.kernel_sources)

"""launch.py — push sessions at scheduled times (kernels/schedule_draft.json). lab_11: builds S-mel extraction notebooks
(build_l11_notebook.py extract); --per-session / --versions / --aug-copies / --calibration / --together / --window are ignored.

Each row (optional "per_session" / "aug_copies" / "split" override the flags for that row): build that account's Prepare_fingerprint notebook for the shard (new version), wait
until the row's time, push via push.py (which logs to kernels/PUSH_LOG.md), and record the
actual push time; a push more than 10 s late is flagged.

  lab_11: python launch.py --wave snn|zca|mel0|mel1|mel2 --schedule kernels/schedule_L11_<wave>.json [--dry-run]
  python launch.py [--per-session 8] [--versions B_final] [--aug-copies 0] [--schedule ...] [--dry-run]
"""
import argparse
import datetime as dt
import json
import os
import subprocess
import sys
import time

KAGGLE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "venv", "bin", "kaggle")


def status(kernel_id):
    """Latest-version status of a notebook, as its owner."""
    acc = kernel_id.split("/")[0]
    env = dict(os.environ, KAGGLE_API_TOKEN=os.path.expanduser(f"~/.kaggle/accounts/{acc}.token"))
    out = subprocess.run([KAGGLE, "kernels", "status", kernel_id], env=env, capture_output=True,
                         text=True).stdout
    return out.strip().split('"')[-2] if '"' in out else out.strip()

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
# each account's existing notebook (slug, exact title)
NOTEBOOK = {a: ("prepare-fingerprint-triplet-stdp", "Prepare_fingerprint_triplet_STDP")
            for a in ("qphulong", "phlongquan", "phulongquan02", "quanphulong03", "selenajexin",
                      "jexinselena")}
NOTEBOOK.update({a: ("prepare-fingerprint-tripletstdp", "Prepare_fingerprint_tripletSTDP")
                 for a in ("jselena", "longquanph")})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--schedule", default=os.path.join(HERE, "kernels", "schedule_draft.json"))
    ap.add_argument("--per-session", type=int, default=8, help="0 = all utterances")
    ap.add_argument("--versions", nargs="+", default=["A_final", "B_final"])
    ap.add_argument("--aug-copies", type=int, default=None, help="default: vox2 1, vox1 0")
    ap.add_argument("--calibration", nargs="+", default=None, help="calibration json(s) shipped in every notebook")
    ap.add_argument("--together", action="store_true", help="the versions run together in one session")
    ap.add_argument("--window", type=int, default=0, help="lab_06: one row = this many consecutive pieces joined")
    ap.add_argument("--wave", required=True, choices=("snn", "zca", "mel0", "mel1", "mel2"),
                    help="lab_11 extraction wave (each wave = every schedule row, one push each)")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    rows = json.load(open(a.schedule))
    today = dt.date.today()
    prev = None
    for r in rows:
        slug, title = NOTEBOOK[r["account"]]
        kd = os.path.join(HERE, "kernels", f"{r['account']}__{slug}")
        subprocess.run([PY, os.path.join(HERE, "build_l11_notebook.py"), "extract", "--corpus", r["corpus"],   # lab_11
                        "--shard", str(r["shard"]), "--account", r["account"], "--kernel", slug, title]
                       + (["--split", r["split"]] if r.get("split") else []) + ["--wave", a.wave],
                       check=True, capture_output=True)
        meta = json.load(open(os.path.join(kd, "kernel-metadata.json")))
        target = dt.datetime.combine(today, dt.time.fromisoformat(r["time"]))
        wait = (target - dt.datetime.now()).total_seconds()
        print(f"#{r['n']:2d} {r['time']} {r['account']:14s} {r['corpus']} {r['shard']:02d} {r.get('split', '')} {a.wave} "
              f"-> {meta['id']} {meta['dataset_sources']} (wait {wait:.0f}s)", flush=True)
        if a.dry_run:
            continue
        if wait > 0:
            time.sleep(max(0.0, wait - 8))
        if prev:   # guard: the previous push must not have errored (its setup fails within ~1 min)
            st = status(prev)
            print(f"    previous {prev}: {st}", flush=True)
            if "ERROR" in st:
                print(f"HALT: {prev} errored; not pushing #{r['n']} or later", flush=True)
                return
        wait = (target - dt.datetime.now()).total_seconds()
        if wait > 0:
            time.sleep(wait)
        t_push = dt.datetime.now()
        late = (t_push - target).total_seconds()
        note = (f"wave {a.wave}, scheduled {r['time']}, pushed {t_push:%H:%M:%S}"
                + (f" LATE {late:.0f}s" if late > 10 else ""))
        p = subprocess.run([PY, os.path.join(HERE, "push.py"), kd, "--note", note],
                           capture_output=True, text=True)
        print(f"    {t_push:%H:%M:%S} {'LATE %.0fs ' % late if late > 10 else ''}"
              f"{p.stdout.strip().splitlines()[-1] if p.stdout.strip() else ''} {p.stderr.strip()[-300:]}",
              flush=True)
        prev = meta["id"]
    print("all rows done", flush=True)


if __name__ == "__main__":
    main()

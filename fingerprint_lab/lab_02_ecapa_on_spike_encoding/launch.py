"""launch.py — push the extraction sessions at scheduled times (kernels/schedule_features.json).

Adapted from lab_02/launch.py. Each row {n, time, account, corpus, shard}: build that account's
existing notebook for the shard (new version), wait until the row's time, check the previous push
has not errored (else HALT), push via push.py (logs to kernels/PUSH_LOG.md).

  python launch.py [--schedule kernels/schedule_features.json] [--dry-run]
"""
import argparse
import datetime as dt
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
KAGGLE = os.path.join(HERE, "..", "..", "venv", "bin", "kaggle")
# each account's existing notebook (slug, exact title) = lab_02's
NOTEBOOK = {a: ("prepare-fingerprint-triplet-stdp", "Prepare_fingerprint_triplet_STDP")
            for a in ("qphulong", "phlongquan", "phulongquan02", "quanphulong03", "selenajexin", "jexinselena")}
NOTEBOOK.update({a: ("prepare-fingerprint-tripletstdp", "Prepare_fingerprint_tripletSTDP")
                 for a in ("jselena", "longquanph")})


def status(kernel_id):
    acc = kernel_id.split("/")[0]
    env = dict(os.environ, KAGGLE_API_TOKEN=os.path.expanduser(f"~/.kaggle/accounts/{acc}.token"))
    out = subprocess.run([KAGGLE, "kernels", "status", kernel_id], env=env, capture_output=True, text=True).stdout
    return out.strip().split('"')[-2] if '"' in out else out.strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--schedule", default=os.path.join(HERE, "kernels", "schedule_features.json"))
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    today, prev = dt.date.today(), None
    for r in json.load(open(a.schedule)):
        slug, title = NOTEBOOK[r["account"]]
        kd = os.path.join(HERE, "kernels", f"{r['account']}__{slug}")
        subprocess.run([PY, os.path.join(HERE, "build_kaggle_notebook.py"), "--job", "features", "--corpus", r["corpus"],
                        "--shard", str(r["shard"]), "--account", r["account"], "--kernel", slug, title],
                       check=True, capture_output=True)
        meta = json.load(open(os.path.join(kd, "kernel-metadata.json")))
        target = dt.datetime.combine(today, dt.time.fromisoformat(r["time"]))
        wait = (target - dt.datetime.now()).total_seconds()
        print(f"#{r['n']:2d} {r['time']} {r['account']:14s} {r['corpus']} {r['shard']:02d} -> {meta['id']} "
              f"{meta['dataset_sources']} (wait {wait:.0f}s)", flush=True)
        if a.dry_run:
            continue
        if wait > 0:
            time.sleep(max(0.0, wait - 8))
        if prev:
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
        note = f"features {r['corpus']} s{r['shard']:02d}: scheduled {r['time']}, pushed {t_push:%H:%M:%S}" + (
            f" LATE {late:.0f}s" if late > 10 else "")
        p = subprocess.run([PY, os.path.join(HERE, "push.py"), kd, "--note", note], capture_output=True, text=True)
        print(f"    {t_push:%H:%M:%S} {p.stdout.strip().splitlines()[-1] if p.stdout.strip() else ''} "
              f"{p.stderr.strip()[-300:]}", flush=True)
        prev = meta["id"]
    print("all rows done", flush=True)


if __name__ == "__main__":
    main()

"""fetch_gpu10.py — download the outputs of the lab_10 GPU sessions, by account + notebook version (resumable).

  python fetch_gpu10.py --list                 # names and sizes only
  python fetch_gpu10.py --out outputs_gpu_cont --slug l10-ecapa-cont --versions jselena=1
  python fetch_gpu10.py --out outputs_gpu_r1   # download; every file's size must equal Kaggle's
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fetch_outputs as FO   # noqa: E402
from fetch10 import size     # noqa: E402

SLUG = "ann-backend-triplet-fingerprints"
ROUND1 = {"qphulong": 118, "phlongquan": 17, "phulongquan02": 1, "quanphulong03": 1,   # kernels/PUSH_LOG.md 2026-12-02
          "selenajexin": 2, "jexinselena": 1, "jselena": 2, "longquanph": 2}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "outputs_gpu_r1"))
    ap.add_argument("--slug", default=SLUG)
    ap.add_argument("--versions", nargs="+", help="account=version (default: round 1)")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    vers = {x.split("=")[0]: int(x.split("=")[1]) for x in a.versions} if a.versions else ROUND1
    total, bad = 0, []
    for acc, v in vers.items():
        FO.NOTEBOOK[acc] = (a.slug,) + tuple(FO.NOTEBOOK[acc][1:])
        files = [f for f in FO.list_files(acc, v) if not f.file_name.endswith(".pyc")]
        for f in files:
            n = size(f.url)
            total += n
            p = os.path.join(a.out, acc, f.file_name)
            st = ""
            if not a.list:
                os.makedirs(os.path.dirname(p), exist_ok=True)
                if not (os.path.exists(p) and os.path.getsize(p) == n):
                    FO.download(f.url, p)
                st = "ok" if os.path.getsize(p) == n and n > 0 else "SIZE MISMATCH"
                if st != "ok":
                    bad.append(p)
            print(f"{acc:14s} v{v:<4d} {f.file_name:38s} {n:>12,d} {st}", flush=True)
    print(f"total {total / 1e9:.2f} GB, {len(bad)} bad {bad}")


if __name__ == "__main__":
    main()

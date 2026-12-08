"""flatten11.py — hard-link verified lab_11 session folders into ONE flat upload folder (no copy, no extra disk):

  upload/lab11-mel-fingerprints/  fp_P2M_s{0,1,2}__<corpus>__<stem>.npz  (arm S-mel, ann_backend.py --version P2M_s*)
                                  fp_C0M__<corpus>__<stem>.npz           (arm C2-mel, input co-activation)
A name clash (two sessions giving the same file name) is an error, not a skip. Prints file count and size.

  python flatten11.py outputs_w1/* outputs_w2/* --dest upload
"""
import argparse
import glob
import os
import sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folders", nargs="+")
    ap.add_argument("--dest", default="upload")
    ap.add_argument("--name", default="lab11-mel-fingerprints")
    a = ap.parse_args()
    d = os.path.join(a.dest, a.name)
    os.makedirs(d, exist_ok=True)
    src = {}
    for f in sorted(a.folders):
        fps = sorted(glob.glob(os.path.join(f, "fp_*.npz")))
        if len(fps) != 4:
            sys.exit(f"{f}: expected 4 fp_*.npz, found {len(fps)}")
        for p in fps:
            b = os.path.basename(p)
            if b in src:
                sys.exit(f"name clash: {b} in {src[b]} and {p}")
            src[b] = p
    for b, p in src.items():
        q = os.path.join(d, b)
        if os.path.exists(q):
            if not os.path.samefile(p, q):
                sys.exit(f"{q} exists and is not {p}")
            continue
        os.link(p, q)
    files = os.listdir(d)
    gb = sum(os.path.getsize(os.path.join(d, x)) for x in files) / 1e9
    print(f"{d}: {len(files)} files, {gb:.1f} GB (hard links)")


if __name__ == "__main__":
    main()

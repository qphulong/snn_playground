"""flatten11.py — hard-link one verified lab_11 extraction wave into ONE flat upload folder (no copy, no extra disk):

  upload/lab11-snn/   fp_P2M_s{0,1,2}__<corpus>__<stem>.npz        (S-mel / C1-mel, ann_backend.py --version P2M_s*)
                      fp_C0M__<corpus>__<stem>.npz                 (C2-mel)
  upload/lab11-<W>/   <corpus>_<part>-<W>__{K,K_off,person,session,label,aug_kind,third}.npy + __meta.json
                      W = zca (K = zca: E2-mel / E4-mel) | mel0 / mel1 / mel2 (K = mel: E1 / E3)
                      ecapa10.py --train "<dir>/vox2_*-mel?__meta.json" (or -zca__) reads them; a window's 3 mel rows
                      sit in 3 prefixes and are matched by label (ann_backend.window_table), not by position.
All waves go to the same dataset: names never clash across waves. A clash is an error, not a skip.

  python flatten11.py --wave W outputs_W/* --dest upload
"""
import argparse
import glob
import os
import sys

WAVES = ("snn", "zca", "mel0", "mel1", "mel2")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wave", required=True, choices=WAVES)
    ap.add_argument("folders", nargs="+")
    ap.add_argument("--dest", default="upload")
    a = ap.parse_args()
    d = os.path.join(a.dest, f"lab11-{a.wave}")
    os.makedirs(d, exist_ok=True)
    src = {}

    def add(b, p):
        if b in src:
            sys.exit(f"name clash: {b} in {src[b]} and {p}")
        if not os.path.isfile(p):
            sys.exit(f"missing {p}")
        src[b] = p

    key = "zca" if a.wave == "zca" else "mel"
    for f in sorted(a.folders):
        name = os.path.basename(f.rstrip("/"))                 # vox2_shard01
        corpus = name.split("_", 1)[0]
        fps = sorted(glob.glob(os.path.join(f, "fp_*.npz")))
        ecs = glob.glob(os.path.join(f, f"ecapa*__{corpus}__*"))
        if a.wave == "snn":
            if len(fps) != 4 or ecs:
                sys.exit(f"{f}: expected 4 fp_*.npz and no frames, found {len(fps)} + {ecs}")
            for p in fps:
                add(os.path.basename(p), p)
            continue
        if fps or len(ecs) != 1 or not os.path.basename(ecs[0]).startswith(f"ecapa-{a.wave}__"):
            sys.exit(f"{f}: expected one ecapa-{a.wave}__ folder only, found {fps} + {ecs}")
        for fn in [f"{key}.npy", f"{key}_off.npy", "person.npy", "session.npy", "label.npy", "aug_kind.npy",
                   "third.npy", "meta.json"]:
            add(f"{name}-{a.wave}__{fn}", os.path.join(ecs[0], fn))
    for b, p in src.items():
        q = os.path.join(d, b)
        if os.path.exists(q):
            if not os.path.samefile(p, q):
                sys.exit(f"{q} exists and is not {p}")
            continue
        os.link(p, q)
    files = os.listdir(d)
    gb = sum(os.path.getsize(os.path.join(d, x)) for x in files) / 1e9
    print(f"{d}: {len(files)} files, {gb:.2f} GB (hard links)")


if __name__ == "__main__":
    main()

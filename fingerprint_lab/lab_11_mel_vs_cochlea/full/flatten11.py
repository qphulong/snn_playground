"""flatten11.py — hard-link verified lab_11 session folders into ONE flat upload folder (no copy, no extra disk):

  upload/lab11-mel/  fp_P2M_s{0,1,2}__<corpus>__<stem>.npz           (arms S-mel / C1-mel, ann_backend.py --version P2M_s*)
                     fp_C0M__<corpus>__<stem>.npz                    (arm C2-mel, input co-activation)
                     <corpus>_<part>__{zca,zca_off,mel,mel_off,person,session,label,aug_kind,third}.npy + __meta.json
                                                                     (ECAPA arms; = lab_10's flattened layout, ecapa10.py
                                                                      --train "<dir>/vox2_*__meta.json")
A name clash is an error, not a skip. Prints file count and size.

  python flatten11.py outputs_one/* --dest upload
"""
import argparse
import glob
import os
import sys

EC_FILES = ["zca.npy", "zca_off.npy", "mel.npy", "mel_off.npy", "person.npy", "session.npy", "label.npy",
            "aug_kind.npy", "third.npy", "meta.json"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folders", nargs="+")
    ap.add_argument("--dest", default="upload")
    ap.add_argument("--name", default="lab11-mel")
    a = ap.parse_args()
    d = os.path.join(a.dest, a.name)
    os.makedirs(d, exist_ok=True)
    src = {}

    def add(b, p):
        if b in src:
            sys.exit(f"name clash: {b} in {src[b]} and {p}")
        if not os.path.isfile(p):
            sys.exit(f"missing {p}")
        src[b] = p

    for f in sorted(a.folders):
        name = os.path.basename(f.rstrip("/"))                 # vox2_shard01
        corpus = name.split("_", 1)[0]
        fps = sorted(glob.glob(os.path.join(f, "fp_*.npz")))
        ecs = glob.glob(os.path.join(f, f"ecapa__{corpus}__*"))
        if len(fps) != 4 or len(ecs) != 1:
            sys.exit(f"{f}: expected 4 fp_*.npz + 1 ecapa folder, found {len(fps)} + {len(ecs)}")
        for p in fps:
            add(os.path.basename(p), p)
        for fn in EC_FILES:
            add(f"{name}__{fn}", os.path.join(ecs[0], fn))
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

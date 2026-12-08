"""flatten10.py — hard-link verified lab_10 feature folders into three upload folders (rename only, no copy):

  upload/lab10-c0-fingerprints/  fp_C0__<corpus>__<part>.npz                          (arm C2; ann_backend.py --version C0)
  upload/lab10-ecapa-mel/        <corpus>_<part>__{mel,mel_off,person,session,label,aug_kind,third}.npy + __meta.json
  upload/lab10-ecapa-zca/        <corpus>_<part>__{zca,zca_off,...}.npy + __meta.json   (arms E1/E3 mel, E2 zca)
each with a dataset-metadata.json (private, owner qphulong). Prints sizes and the upload commands (the user's step).

  python flatten10.py outputs_w1/* outputs_w2/* --dest upload
  python flatten10.py outputs_w1/vox2_shard0* ... --dest upload --one lab10-features-w1a
      # all three kinds in ONE folder / dataset (file names do not clash; the shared label files are linked once)
"""
import argparse
import glob
import json
import os

COMMON = ["person.npy", "session.npy", "label.npy", "aug_kind.npy", "third.npy", "meta.json"]
SETS = {"lab10-c0-fingerprints": "lab_10 C2: input co-activation C0 in fingerprint format (fp_C0__*.npz)",
        "lab10-ecapa-mel": "lab_10 E1/E3: log-mel frames of lab_09's rows (train thirds, eval whole windows)",
        "lab10-ecapa-zca": "lab_10 E2: SNN input zca frames of lab_09's rows (train thirds, eval whole windows)"}


def link(src, dst):
    if not os.path.exists(dst):
        os.link(src, dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folders", nargs="+")
    ap.add_argument("--dest", default="upload")
    ap.add_argument("--one", help="dataset name: put C0 + mel + zca into this one folder (one upload)")
    a = ap.parse_args()
    if a.one:
        SETS.clear()
        SETS[a.one] = "lab_10 features: input co-activation C0 (fp_C0__*.npz) + log-mel + zca frames of lab_09's rows"
    for s in SETS:
        os.makedirs(os.path.join(a.dest, s), exist_ok=True)
    for f in sorted(a.folders):
        name = os.path.basename(f.rstrip("/"))
        corpus, part = name.split("_", 1)
        (fp,) = glob.glob(os.path.join(f, f"fp_C0__{corpus}__*.npz"))       # stem = the dataset folder name (as lab_09)
        link(fp, os.path.join(a.dest, a.one or "lab10-c0-fingerprints", os.path.basename(fp)))
        ec = os.path.join(f, "ecapa__" + os.path.basename(fp)[len("fp_C0__"):-len(".npz")])
        for key, s in (("mel", "lab10-ecapa-mel"), ("zca", "lab10-ecapa-zca")):
            for fn in [f"{key}.npy", f"{key}_off.npy"] + COMMON:
                link(os.path.join(ec, fn), os.path.join(a.dest, a.one or s, f"{corpus}_{part}__{fn}"))
    for s, title in SETS.items():
        d = os.path.join(a.dest, s)
        json.dump(dict(title=s, id=f"qphulong/{s}", subtitle=title[:80], licenses=[dict(name="apache-2.0")]),
                  open(os.path.join(d, "dataset-metadata.json"), "w"), indent=1)
        files = [x for x in os.listdir(d) if x != "dataset-metadata.json"]
        gb = sum(os.path.getsize(os.path.join(d, x)) for x in files) / 1e9
        print(f"{s}: {len(files)} files, {gb:.1f} GB")
        print(f"   upload (user): KAGGLE_API_TOKEN=~/.kaggle/accounts/qphulong.token ../../venv/bin/kaggle datasets create "
              f"-p {d} --dir-mode skip   # private by default")


if __name__ == "__main__":
    main()

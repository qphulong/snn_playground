"""verify10.py — check downloaded lab_10 feature folders before upload; ALL OK or a list of problems.

Per session folder (<out>/<corpus>_<part>/): fp_C0__<corpus>__<part>.npz + ecapa__<corpus>__<part>/ + summary.json.
  rows:    C0 rows = frame rows, same labels in the same order; = the rows lab_09 extracted for that part
           (lab_09 outputs_w*/<part>/summary.json P2_s0 N), no failed rows, no unfinished parts;
  C0:      weights (N, 4, 20, 80) finite, |c| <= 1 (+ f16 rounding), the reconstructed 80 x 80 is symmetric with
           diagonal 1 (0 for a silent input); in_counts = hid_counts; input rate ~20 Hz;
  frames:  offsets consistent; zca in [-120, 120]; mel and zca frame counts per row equal (+-1);
           vox2: every window has rows copy 0/1/2 with thirds a permutation of 0/1/2 and labels #aug1/#aug2;
           vox1: clean only, whole windows (thirds -1);
  ids:     no speaker in two parts' different corpora; vox1 / vox2 speakers disjoint.

  python verify10.py outputs_w1/* outputs_w2/*
"""
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
L9 = os.path.join(HERE, "..", "lab_09_fullscale_2pass")


def lab09_rows():
    n = {}
    for d in glob.glob(os.path.join(L9, "outputs_w*", "*", "summary.json")):
        s = json.load(open(d))
        n[os.path.basename(os.path.dirname(d))] = sum(v["N"] for k, v in s["files"].items() if "P2_s0" in k)
    return n


def check(folder, ref, spk):
    bad = []
    name = os.path.basename(folder.rstrip("/"))                     # vox2_shard01-h1of2
    corpus, part = name.split("_", 1)
    fps = glob.glob(os.path.join(folder, f"fp_C0__{corpus}__*.npz"))       # file stem = the dataset folder name
    if len(fps) != 1:
        return [f"expected one fp_C0__{corpus}__*.npz, found {fps}"]
    fp = fps[0]
    ec = os.path.join(folder, "ecapa__" + os.path.basename(fp)[len("fp_C0__"):-len(".npz")])
    for p in (fp, os.path.join(ec, "meta.json"), os.path.join(folder, "summary.json")):
        if not os.path.exists(p):
            return [f"missing {p}"]
    s = json.load(open(os.path.join(folder, "summary.json")))
    if s.get("unfinished_parts"):
        bad.append(f"unfinished {s['unfinished_parts']}")
    z = np.load(fp)
    N = len(z["labels"])
    meta = json.loads(str(z["meta_json"]))
    if N != meta["n_jobs"]:
        bad.append(f"{meta['n_jobs'] - N} failed rows")
    if name in ref and ref[name] != N:
        bad.append(f"rows {N} != lab_09's {ref[name]}")
    if name not in ref:
        bad.append("no lab_09 row count to compare")
    W = z["weights"]
    if W.shape[1:] != (4, 20, 80):
        bad.append(f"weights shape {W.shape}")
    k = np.random.default_rng(0).choice(N, min(500, N), replace=False)
    Wk = W[np.sort(k)].astype(np.float32)
    if not np.isfinite(Wk).all() or np.abs(Wk).max() > 1.001:
        bad.append("C0 not finite or |c| > 1")
    idx = z["in_idx"][:, :, 0].ravel()
    C = np.zeros((len(Wk), 80, 80), np.float32)
    C[:, idx, :] = Wk.reshape(len(Wk), 80, 80)
    if np.abs(C - C.transpose(0, 2, 1)).max() > 1e-3:
        bad.append("C0 not symmetric")
    dg = np.diagonal(C, axis1=1, axis2=2)
    ic = z["in_counts"][np.sort(k)]
    if np.abs(dg - (ic > 0)).max() > 1e-3:
        bad.append("C0 diagonal != 1 (non-silent) / 0 (silent)")
    if not np.array_equal(z["in_counts"], z["hid_counts"]):
        bad.append("in_counts != hid_counts")
    clean = z["aug_kind"] == ""
    hz = float((z["in_counts"].astype(float) / (z["T_ms"][:, None] / 1000))[clean].mean())
    if not 17 < hz < 24:
        bad.append(f"input rate {hz:.1f} Hz")
    lab = np.load(os.path.join(ec, "label.npy"))
    if not np.array_equal(lab, z["labels"]):
        bad.append("frame rows != C0 rows")
    zo, mo = np.load(os.path.join(ec, "zca_off.npy")), np.load(os.path.join(ec, "mel_off.npy"))
    zq = np.load(os.path.join(ec, "zca.npy"), mmap_mode="r")
    mq = np.load(os.path.join(ec, "mel.npy"), mmap_mode="r")
    if len(zo) != N + 1 or len(mo) != N + 1 or zo[-1] != len(zq) or mo[-1] != len(mq) or (np.diff(zo) <= 0).any():
        bad.append("offsets inconsistent")
    if np.abs(np.diff(zo) - np.diff(mo)).max() > 1:
        bad.append("zca / mel frame counts differ by > 1")
    smp = zq[:: max(len(zq) // 200000, 1)]
    if smp.min() < -120 or smp.max() > 120:
        bad.append("zca out of range")
    th = np.load(os.path.join(ec, "third.npy"))
    base = np.array([x.split("#aug")[0] for x in lab])
    copy = np.array([int(x.split("#aug")[1]) if "#aug" in x else 0 for x in lab])
    if corpus == "vox2":
        u, inv = np.unique(base, return_inverse=True)
        cnt = np.bincount(inv, minlength=len(u))
        tsum = np.bincount(inv, weights=th, minlength=len(u))
        csum = np.bincount(inv, weights=copy, minlength=len(u))
        if (cnt != 3).any() or (tsum != 3).any() or (csum != 3).any() or (th < 0).any():
            bad.append(f"windows without exactly clean + #aug1 + #aug2 / thirds 0+1+2: {(cnt != 3).sum()} / {(tsum != 3).sum()}")
    else:
        if (~clean).any() or (th != -1).any():
            bad.append("vox1 rows not clean / not whole windows")
    for p in set(z["person_ids"].astype(str)):
        spk.setdefault(p, set()).add(corpus)
    return bad


def main():
    ref = lab09_rows()
    spk, problems, n = {}, {}, 0
    for f in sorted(sys.argv[1:]):
        if not os.path.isdir(f):
            continue
        b = check(f, ref, spk)
        n += 1
        print(f"{os.path.basename(f)}: {'OK' if not b else b}", flush=True)
        if b:
            problems[f] = b
    both = [p for p, c in spk.items() if len(c) > 1]
    if both:
        problems["speakers"] = f"{len(both)} speakers in vox1 and vox2"
    print(f"\n{n} folders: " + ("ALL OK" if not problems else f"{len(problems)} with problems"))


if __name__ == "__main__":
    main()

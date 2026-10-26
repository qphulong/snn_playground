"""verify_features.py — check downloaded feature folders before upload.

  python verify_features.py outputs          # features.py folders <corpus>__<shard>/
  python verify_features.py upload_dir       # or flattened: <corpus>_sNN__<file>

Per folder: every job produced a row; array lengths and offsets consistent; zca within +-Z_CLIP*ZQ;
mel exactly on the expected rows (vox2: pick rank < 2, vox1: all) with the same frame count as zca;
each vox2 clip has its clean row and its augmented copy; no row over 8 s.
Totals against the SNN full scale (lab_02 B2 verification): vox2 1,562,018 rows (781,009 clean),
6,112 speakers; vox1 116,855 rows, 1,251 speakers; train/eval speakers disjoint.
"""
import glob
import json
import os
import sys

import numpy as np

EXPECT = dict(vox2=dict(rows=1562018, clean=781009, speakers=6112, shards=31),
              vox1=dict(rows=116855, clean=116855, speakers=1251, shards=7))


def check(d):
    """d = file prefix of one shard ("<folder>/" or "<dir>/vox2_s01__")."""
    m = json.load(open(f"{d}meta.json"))
    L = lambda k: np.load(f"{d}{k}.npy", mmap_mode="r")  # noqa: E731
    zo, mo, aug, rank, lab = L("zca_off"), L("mel_off"), L("aug_kind"), L("rank"), L("label")
    pid, ses = L("person"), L("session")
    n = m["rows"]
    prob = []
    if n != m["jobs"]:
        prob.append(f"{m['jobs'] - n} jobs without a row")
    for k, a in (("zca_off", zo), ("mel_off", mo)):
        if len(a) != n + 1 or a[0] != 0 or (np.diff(a) < 0).any():
            prob.append(f"{k} malformed")
    for k, a in (("aug_kind", aug), ("rank", rank), ("label", lab), ("person", pid), ("session", ses)):
        if len(a) != n:
            prob.append(f"{k} has {len(a)} rows, not {n}")
    z = L("zca")
    mel = L("mel")
    if z.shape != (zo[-1], 20) or mel.shape != (mo[-1], 80):
        prob.append(f"shapes zca {z.shape} mel {mel.shape}")
    if np.abs(np.asarray(z[::97], np.int16)).max() > m["z_clip"] * m["ZQ"]:
        prob.append("zca out of range")
    nz, nm = np.diff(zo), np.diff(mo)
    want = (rank < m["mel_k"])
    if not np.array_equal(nm > 0, want):
        prob.append(f"mel rows {(nm > 0).sum()} != expected {want.sum()}")
    if not np.array_equal(nm[want], nz[want]):
        prob.append("mel / zca frame counts differ")
    if nz.max() > m["max_ms"] // 10 + 1 or nz.min() < 40:
        prob.append(f"frames per row {nz.min()}..{nz.max()}")
    clean = aug == ""
    if m["aug_copies"]:
        base = np.array([s.split("#aug")[0] for s in lab])
        if not np.array_equal(np.sort(base[clean]), np.sort(base[~clean])):
            prob.append("clean / augmented rows do not pair up")
    return dict(rows=n, clean=int(clean.sum()), mel=int((nm > 0).sum()), speakers=set(pid.tolist()),
                labels=set(lab.tolist()), frames=int(zo[-1]), MB=sum(os.path.getsize(f) for f in glob.glob(f"{d}*")) / 1e6,
                problems=prob)


def main():
    root = sys.argv[1]
    bad, spk = 0, {}
    for corpus in ("vox2", "vox1"):
        dirs = sorted(m[:-len("meta.json")] for pat in (f"{corpus}__*/meta.json", f"{corpus}_s*__meta.json")
                      for m in glob.glob(os.path.join(root, pat)))
        tot = dict(rows=0, clean=0, mel=0, frames=0, MB=0.0)
        spk[corpus], labels = set(), set()
        for d in dirs:
            r = check(d)
            dup = labels & r["labels"]
            if dup:
                r["problems"].append(f"{len(dup)} labels also in another shard")
            labels |= r["labels"]
            spk[corpus] |= r["speakers"]
            for k in tot:
                tot[k] += r[k]
            bad += bool(r["problems"])
            print(f"{os.path.basename(d.rstrip('/')):42s} rows {r['rows']:6d} clean {r['clean']:6d} mel {r['mel']:6d} "
                  f"{r['MB']:6.0f} MB  {'OK' if not r['problems'] else 'PROBLEMS ' + '; '.join(r['problems'])}")
        e = EXPECT[corpus]
        ok = (len(dirs) == e["shards"] and tot["rows"] == e["rows"] and tot["clean"] == e["clean"]
              and len(spk[corpus]) == e["speakers"])
        bad += not ok
        print(f"== {corpus}: {len(dirs)} shards, {tot['rows']} rows ({tot['clean']} clean), {tot['mel']} mel rows, "
              f"{len(spk[corpus])} speakers, {tot['frames'] / 360000:.0f} h of frames, {tot['MB'] / 1e3:.1f} GB "
              f"-> {'matches the SNN full scale' if ok else 'EXPECTED ' + json.dumps(e)}")
    if spk["vox2"] & spk["vox1"]:
        print(f"PROBLEM: {len(spk['vox2'] & spk['vox1'])} speakers in both corpora")
        bad += 1
    print("ALL OK" if not bad else f"{bad} problem(s)")


if __name__ == "__main__":
    main()

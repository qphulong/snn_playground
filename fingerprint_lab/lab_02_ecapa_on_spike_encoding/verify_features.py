"""verify_features.py — check extracted shards (flat <corpus>_sNN__<file>) before upload.

  python verify_features.py outputs [--no-totals]

Per shard: every job a row (at most --max-missing undecodable, default 0.1 %; the ceiling lab had 0); every encoding and mel have N + 1
monotone offsets and frame counts within one 10 ms bin of mel's; packed arrays (frames, 40) uint8;
mean rate per encoding on the clean rows within 15-25 Hz (meta.json); each vox2 clean row has its
augmented copy; no label in two shards. Totals (unless --no-totals) against the ceiling lab's
verified extraction of the same picks: vox2 s01-05 249,086 rows (124,543 clean), 1,000 speakers;
vox1 116,855 rows, 1,251 speakers; no speaker in both corpora.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from spike_encodings import ENCODINGS                      # noqa: E402

EXPECT = dict(vox2=dict(rows=249086, clean=124543, speakers=1000, shards=5),
              vox1=dict(rows=116855, clean=116855, speakers=1251, shards=7))
HZ_RANGE = (15.0, 25.0)


def check(pre, max_missing, hz_range=HZ_RANGE):
    m = json.load(open(f"{pre}meta.json"))
    L = lambda k: np.load(f"{pre}{k}.npy", mmap_mode="r")  # noqa: E731
    n, prob = m["rows"], []
    if m["jobs"] - n > max_missing * m["jobs"]:
        prob.append(f"{m['jobs'] - n} jobs without a row (undecodable)")
    for k in ("aug_kind", "rank", "label", "person", "session"):
        if len(L(k)) != n:
            prob.append(f"{k} has {len(L(k))} rows, not {n}")
    moff = L("mel_off")
    if len(moff) != n + 1 or L("mel").shape != (moff[-1], 80):
        prob.append("mel malformed")
    for e in ENCODINGS:
        off, x = L(f"{e}_off"), L(e)
        if len(off) != n + 1 or off[0] != 0 or (np.diff(off) < 0).any() or x.shape != (off[-1], 40) or x.dtype != np.uint8:
            prob.append(f"{e} malformed")
        elif len(moff) == n + 1 and np.abs(np.diff(off) - np.diff(moff)).max() > 1:
            prob.append(f"{e} frame counts differ from mel")
        hz = m["hz"].get(e, 0)
        if not hz_range[0] <= hz <= hz_range[1]:
            prob.append(f"{e} mean rate {hz:.1f} Hz outside {tuple(hz_range)}")
    aug, lab = L("aug_kind"), L("label")
    clean = aug == ""
    if m["aug_copies"] and len(lab) == n:
        base = np.array([s.split("#aug")[0] for s in lab])
        if not np.array_equal(np.sort(base[clean]), np.sort(base[~clean])):
            prob.append("clean / augmented rows do not pair up")
    return dict(rows=n, clean=int(clean.sum()), jobs=m["jobs"], hz=m["hz"], speakers=set(L("person").tolist()),
                labels=set(lab.tolist()), MB=sum(os.path.getsize(f) for f in glob.glob(f"{pre}*")) / 1e6,
                problems=prob)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--no-totals", action="store_true")
    ap.add_argument("--hz-range", type=float, nargs=2, default=HZ_RANGE)
    ap.add_argument("--max-missing", type=float, default=0.001, help="tolerated fraction of undecodable jobs")
    a = ap.parse_args()
    bad, spk = 0, {}
    for corpus in ("vox2", "vox1"):
        pres = sorted(p[:-len("meta.json")] for p in glob.glob(os.path.join(a.root, f"{corpus}_s*__meta.json")))
        tot = dict(rows=0, clean=0, MB=0.0)
        spk[corpus], labels = set(), set()
        for pre in pres:
            r = check(pre, a.max_missing, a.hz_range)
            dup = labels & r["labels"]
            if dup:
                r["problems"].append(f"{len(dup)} labels also in another shard")
            labels |= r["labels"]
            spk[corpus] |= r["speakers"]
            for k in tot:
                tot[k] += r[k]
            bad += bool(r["problems"])
            hz = " ".join(f"{k} {v:.1f}" for k, v in r["hz"].items())
            print(f"{os.path.basename(pre):12s} rows {r['rows']:6d} (jobs {r['jobs']:6d}) clean {r['clean']:6d} "
                  f"{r['MB']:6.0f} MB | Hz {hz} | {'OK' if not r['problems'] else 'PROBLEMS ' + '; '.join(r['problems'])}")
        if not pres:
            continue
        e = EXPECT[corpus]
        ok = (len(pres) == e["shards"] and tot["rows"] == e["rows"] and tot["clean"] == e["clean"]
              and len(spk[corpus]) == e["speakers"])
        if not a.no_totals:
            bad += not ok
        print(f"== {corpus}: {len(pres)} shards, {tot['rows']} rows ({tot['clean']} clean), {len(spk[corpus])} speakers, "
              f"{tot['MB'] / 1e3:.1f} GB" + ("" if a.no_totals else
                                             f" -> {'matches' if ok else 'EXPECTED ' + json.dumps(e)}"))
    if spk.get("vox2", set()) & spk.get("vox1", set()):
        print(f"PROBLEM: {len(spk['vox2'] & spk['vox1'])} speakers in both corpora")
        bad += 1
    print("ALL OK" if not bad else f"{bad} problem(s)")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()

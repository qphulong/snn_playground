"""test_backend_sampling.py — lab_09 step 3 checks of ann_backend.py's --k-subset and --per-session-epoch.

1. k-subset = the extraction's own pick: on every local VoxCeleb1 shard, the windows k_subset_rows(k) keeps out of an
   all-windows label list (with 2 fake augmented copies per window) are exactly the windows fullscale.enumerate_shard
   picks with --per-session k (k = 1, 2, 3), and only clean + #aug1 rows are kept.
2. epoch_rows(k=2): every epoch <= 2 windows per session, each with its clean row and exactly one of its copies; the
   same size every epoch (= sum of min(2, windows) x 2); fresh draws; over 40 epochs almost every window is seen;
   both copies are used about equally.
  python test_backend_sampling.py
"""
import glob
import os
import sys
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ann_backend as AB   # noqa: E402
import fullscale as FS     # noqa: E402

ok = True


def check(c, msg):
    global ok
    print(("OK   " if c else "FAIL ") + msg, flush=True)
    ok &= bool(c)


roots = sorted(glob.glob("/home/qphulong/workspace/snn_playground/datasets/vox1/dev_*"))
all_lbl = []
for root in roots:
    allw = [e["label"] for e in FS.enumerate_shard(root, 0, 6)]
    lbl = np.array([x + s for x in allw for s in ("", "#aug1", "#aug2")])
    t = AB.window_table(lbl)
    check(len(t["wkey"]) == len(allw) and (t["clean"] >= 0).all() and (t["augs"] >= 0).all(),
          f"{os.path.basename(root)}: table {len(allw)} windows, every window has clean + 2 copies")
    for k in (1, 2, 3):
        ref = {e["label"] for e in FS.enumerate_shard(root, k, 6)}
        rows, keep = AB.k_subset_rows(t, k)
        got = set(t["wkey"][keep])
        cp = Counter(int(c) for c in t["copy"][rows])
        check(got == ref and cp[0] == len(ref) and cp[1] == len(ref) and 2 not in cp,
              f"{os.path.basename(root)} k={k}: subset = extraction pick ({len(ref)} windows), rows clean + #aug1 only")
    all_lbl.append(lbl)

lbl = np.concatenate(all_lbl)
t = AB.window_table(lbl)
n_s = np.bincount(t["wsess"])
expect = int(np.minimum(n_s, 2).sum()) * 2
rng = np.random.default_rng(5)
seen, copies, sizes, prev, same = np.zeros(len(t["wkey"]), bool), Counter(), set(), None, 0
good = True
for ep in range(40):
    r = AB.epoch_rows(t, 2, rng)
    sizes.add(len(r))
    w = t["win"][r]
    cl = r[t["copy"][r] == 0]
    au = r[t["copy"][r] > 0]
    per_s = np.bincount(t["wsess"][t["win"][cl]], minlength=len(n_s))
    good &= (per_s == np.minimum(n_s, 2)).all()                                      # <= 2 windows per session
    good &= set(t["win"][au]) == set(t["win"][cl]) and len(au) == len(cl)           # one copy per drawn window
    good &= len(np.unique(r)) == len(r)
    seen[w] = True
    copies.update(int(c) for c in t["copy"][au])
    if prev is not None:
        same += set(cl) == prev
    prev = set(cl)
check(good, "40 epochs: exactly min(2, windows) windows per session, each with its clean row + one copy, no repeats")
check(sizes == {expect}, f"epoch size constant = {expect} rows (of {len(lbl)})")
check(same == 0, "fresh draw every epoch")
cov = seen.mean()
check(cov > 0.99, f"windows seen over 40 epochs: {cov:.4f}")
r1 = copies[1] / (copies[1] + copies[2])
check(abs(r1 - 0.5) < 0.01, f"copy #1 share {r1:.3f} (copy #2 {1 - r1:.3f})")
big = np.argmax(n_s)
print(f"largest session: {n_s[big]} windows; share of its speaker's rows per epoch now <= 2 windows")
print("ALL OK" if ok else "SOME FAILED")

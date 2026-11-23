"""conv_check.py — lab_05 idea 2: did 16 passes converge? Per clip, the change of the fingerprint
(matched weights, snapmean) from 16 passes to 32 passes, compared with the distance between two
different clips of the same run (32 passes). Ratio near 0 = converged; near 1 = the clip changed as much
as a different clip would.

  python conv_check.py run16:run32 [...]    -> results/conv_check.json
"""
import json
import os
import sys

import numpy as np

from join_heads import find

HERE = os.path.dirname(os.path.abspath(__file__))


def mw(z):
    return np.stack([x[:, p] for x, p in zip(z["Wraw"].astype(np.float32), z["perm"])]).reshape(len(z["perm"]), -1)


out = {}
for pair in sys.argv[1:]:
    a, b = pair.split(":")
    za, zb = np.load(find(a)), np.load(find(b))
    assert np.array_equal(za["idx"], zb["idx"])
    A, B = mw(za), mw(zb)
    clean = ~zb["aug"].astype(bool)
    A, B = A[clean], B[clean]
    change = np.linalg.norm(A - B, axis=1)
    rng = np.random.default_rng(0)
    i, j = rng.integers(0, len(B), 4000), rng.integers(0, len(B), 4000)
    ok = i != j
    other = np.linalg.norm(B[i[ok]] - B[j[ok]], axis=1)
    pid = zb["person_ids"].astype(str)[clean]; sid = zb["session_ids"].astype(str)[clean]
    same_sess = [(x, y) for x, y in zip(i[ok], j[ok]) if sid[x] == sid[y] and pid[x] == pid[y]]
    r = dict(change_median=float(np.median(change)), other_clip_median=float(np.median(other)),
             ratio=float(np.median(change) / np.median(other)), rel_to_norm=float(np.median(change / np.linalg.norm(B, axis=1))))
    out[pair] = r
    print(f"{pair:16s} 16->32 change {r['change_median']:.4f}  other clip {r['other_clip_median']:.4f}  ratio {r['ratio']:.3f}  "
          f"(change / |W| {r['rel_to_norm']:.4f})", flush=True)
json.dump(out, open(os.path.join(HERE, "results", "conv_check.json"), "w"), indent=1)

"""join_spread.py — lab_05 idea 3: join screen runs made by wta_screen_spread.py and score
mean (WJ), spread (SJ) and mean + spread (WJ + SJ, separate PCA blocks), weights only.

  python join_spread.py NAME run1,run2,... [NAME runs ...]    -> results/join_spread_<NAME>.json
"""
import json
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

import evaluate as EV
from join_heads import find

HERE = os.path.dirname(os.path.abspath(__file__))


def matched(z, key):
    return np.stack([x[:, p] for x, p in zip(z[key].astype(np.float32), z["perm"])]).reshape(len(z["perm"]), -1)


def score(name, runs):
    zs = [np.load(find(r)) for r in runs]
    for z in zs:
        assert np.array_equal(zs[0]["idx"], z["idx"])
    z0 = zs[0]
    d = dict(WJ=np.hstack([matched(z, "Wraw") for z in zs]), SJ=np.hstack([matched(z, "Sraw") for z in zs]),
             pid=z0["person_ids"].astype(str), sid=z0["session_ids"].astype(str),
             split=z0["split"].astype(str), aug=z0["aug"].astype(bool))
    EV.PCA_DIMS.update(WJ=200, SJ=200)
    tr = (d["split"] == "train") & ~d["aug"]
    te = (d["split"] == "test") & ~d["aug"]
    out = dict(name=name, runs=runs)
    for sname, blk in (("mean", ("WJ",)), ("spread", ("SJ",)), ("mean_spread", ("WJ", "SJ"))):
        E = EV.LDAReader().fit(d, blk, tr).embed(d, te)
        e, sd = EV.eer_with_floor(E, d["pid"][te], d["sid"][te])
        v = [EV.mlp_eer(d, blk, s) for s in (1, 2, 3)]
        out[sname] = dict(lda=dict(eer=e, sd=sd), mlp=dict(eer=float(np.mean(v)), sd=float(np.std(v, ddof=1)), seeds=v))
        print(f"{name:14s} {sname:11s} lda {e:.4f} mlp {np.mean(v):.4f} ± {np.std(v, ddof=1):.4f} {np.round(v, 4).tolist()} | {'+'.join(runs)}", flush=True)
    json.dump(out, open(os.path.join(HERE, "results", f"join_spread_{name}.json"), "w"), indent=1)


if __name__ == "__main__":
    a = sys.argv[1:]
    for i in range(0, len(a), 2):
        score(a[i], a[i + 1].split(","))

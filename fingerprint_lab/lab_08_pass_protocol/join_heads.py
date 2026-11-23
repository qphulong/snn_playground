"""join_heads.py — score stored screen runs joined as heads that do not inhibit each other (generalises heads.py).

Runs are found in runs/ then ../lab_03_sound_types/runs/. Weights are the stored float16, as in heads.py, so compare with those
results (1 head about 0.2095 / 0.264, 2 heads 0.2018 / 0.2471, 3 heads 0.1988 / 0.2429).

  python join_heads.py NAME run1,run2,... [NAME run1,run2,... ...]    -> results/join_<NAME>.json

lab_06: run@lat = that run's hidden->hidden weights only (needs Winh, i.e. lateral STDP on), run@both = its
input->hidden weights + hidden->hidden weights. A plain name = input->hidden weights, as before.
"""
import json
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

import evaluate as EV
from content_vs_speaker import levels

HERE = os.path.dirname(os.path.abspath(__file__))


def find(run):
    for base in (os.path.join(HERE, "runs"), os.path.join(HERE, "..", "lab_03_sound_types", "runs")):
        p = os.path.join(base, f"wta_{run}.npz")
        if os.path.exists(p):
            return p
    raise FileNotFoundError(run)


def score(name, runs):
    parts = [r.partition("@") for r in runs]
    zs = [np.load(find(r)) for r, _, _ in parts]
    W = []
    for z, (_, _, what) in zip(zs, parts):
        assert np.array_equal(zs[0]["idx"], z["idx"])
        assert what in ("", "lat", "both"), what
        if what in ("", "both"):
            w = np.stack([x[:, p] for x, p in zip(z["Wraw"].astype(np.float32), z["perm"])])
            W.append(w.reshape(len(w), -1))
        if what in ("lat", "both"):
            L = z["Winh"].astype(np.float32)
            offd = ~np.eye(L.shape[1], dtype=bool)
            W.append(np.stack([l[np.ix_(p, p)][offd] for l, p in zip(L, z["perm"])]))
    z0 = zs[0]
    d = dict(WJ=np.hstack(W), pid=z0["person_ids"].astype(str), sid=z0["session_ids"].astype(str),
             split=z0["split"].astype(str), aug=z0["aug"].astype(bool))
    EV.PCA_DIMS.update(WJ=200)
    tr = (d["split"] == "train") & ~d["aug"]
    te = (d["split"] == "test") & ~d["aug"]
    E = EV.LDAReader().fit(d, ("WJ",), tr).embed(d, te)
    e, sd = EV.eer_with_floor(E, d["pid"][te], d["sid"][te])
    v = [EV.mlp_eer(d, ("WJ",), s) for s in (1, 2, 3)]
    dist = levels(d["WJ"][te], d["pid"][te], d["sid"][te], None, np.random.default_rng(0))
    json.dump(dict(name=name, runs=runs, dims=d["WJ"].shape[1], lda=dict(eer=e, sd=sd),
                   mlp=dict(eer=float(np.mean(v)), sd=float(np.std(v, ddof=1)), seeds=v), distances=dist),
              open(os.path.join(HERE, "results", f"join_{name}.json"), "w"), indent=1)
    print(f"{name:14s} dims {d['WJ'].shape[1]} lda {e:.4f} mlp {np.mean(v):.4f} ± {np.std(v, ddof=1):.4f} {np.round(v, 4).tolist()} "
          f"sess/spk {dist['sess']['rel']:.3f} {dist['spk']['rel']:.3f} | {'+'.join(runs)}", flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    for i in range(0, len(a), 2):
        score(a[i], a[i + 1].split(","))

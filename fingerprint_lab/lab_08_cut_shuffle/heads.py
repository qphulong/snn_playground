"""heads.py — N F_sparse24 networks that do not inhibit each other, read as one fingerprint (see two_heads.py).

Joins stored screen weights of routing seeds 0..3: seeds 0-2 from lab_03_sound_types, seed 3 from lab_04 (s5_seed3).
Scored on the same float16 weights and code as two_heads.py, so compare with its single heads and two heads.

  python heads.py    -> results/heads.json
"""
import json
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

import evaluate as EV
from content_vs_speaker import levels, show

HERE = os.path.dirname(os.path.abspath(__file__))
LAB3 = os.path.join(HERE, "..", "lab_03_sound_types", "runs")
PATHS = [os.path.join(LAB3, "wta_v_sparse.npz"), os.path.join(LAB3, "wta_v_sparse_s1.npz"),
         os.path.join(LAB3, "wta_v_sparse_s2.npz"), os.path.join(HERE, "runs", "wta_s5_seed3.npz")]


def main():
    zs = [np.load(p) for p in PATHS]
    for z in zs[1:]:
        assert np.array_equal(zs[0]["idx"], z["idx"])
        assert np.array_equal(zs[0]["in_counts"], z["in_counts"]), "all heads must hear the same input spikes"
    W = []
    for z in zs:
        w = np.stack([x[:, p] for x, p in zip(z["Wraw"].astype(np.float32), z["perm"])])
        W.append(w.reshape(len(w), -1))
    z0 = zs[0]
    d = dict(W1=W[3], W3=np.hstack(W[:3]), W4=np.hstack(W),
             pid=z0["person_ids"].astype(str), sid=z0["session_ids"].astype(str),
             split=z0["split"].astype(str), aug=z0["aug"].astype(bool))
    EV.PCA_DIMS.update(W1=200, W3=200, W4=200)
    tr = (d["split"] == "train") & ~d["aug"]
    te = (d["split"] == "test") & ~d["aug"]
    out = dict(lda={}, mlp={}, distances={})
    for name, key in (("head_seed3", "W1"), ("three_heads", "W3"), ("four_heads", "W4")):
        E = EV.LDAReader().fit(d, (key,), tr).embed(d, te)
        e, sd = EV.eer_with_floor(E, d["pid"][te], d["sid"][te])
        v = [EV.mlp_eer(d, (key,), s) for s in (1, 2, 3)]
        out["lda"][name] = dict(eer=e, sd=sd)
        out["mlp"][name] = dict(eer=float(np.mean(v)), sd=float(np.std(v, ddof=1)), seeds=v)
        out["distances"][name] = levels(d[key][te], d["pid"][te], d["sid"][te], None, np.random.default_rng(0))
        print(f"{name:12s} dims {d[key].shape[1]} lda {e:.4f} (±{sd:.4f})  mlp {np.mean(v):.4f} ± {np.std(v, ddof=1):.4f} seeds {np.round(v, 4).tolist()}", flush=True)
        json.dump(out, open(os.path.join(HERE, "results", "heads.json"), "w"), indent=1)


if __name__ == "__main__":
    main()

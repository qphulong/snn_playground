"""two_heads.py — two F_sparse24 networks that do not inhibit each other, read as one fingerprint.

Two groups with lateral inhibition only inside each group are two separate networks on the same input, so
no new simulation: join the stored screen weights of routing seeds A and B (48 neurons, 3,840 numbers).
Single heads go through the same code as a check (they must give the stored 0.2071 / 0.2085).

  python two_heads.py    -> results/two_heads.json
"""
import json
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

import evaluate as EV
from content_vs_speaker import levels, show

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "..", "lab_03_sound_types", "runs")


def load(name):
    z = np.load(os.path.join(RUNS, f"wta_{name}.npz"))
    W = np.stack([w[:, p] for w, p in zip(z["Wraw"].astype(np.float32), z["perm"])])
    return z, W.reshape(len(W), -1), np.take_along_axis(z["hid_counts"], z["perm"], 1)


def main():
    za, wa, ha = load("v_sparse")
    zb, wb, hb = load("v_sparse_s1")
    assert np.array_equal(za["idx"], zb["idx"])
    assert np.array_equal(za["in_counts"], zb["in_counts"]), "both heads must hear the same input spikes"
    d = dict(WA=wa, WB=wb, W2=np.hstack([wa, wb]), IA=EV._norm_act(za["in_counts"]),
             HA2=EV._norm_act(np.hstack([ha, hb])),
             pid=za["person_ids"].astype(str), sid=za["session_ids"].astype(str),
             split=za["split"].astype(str), aug=za["aug"].astype(bool))
    EV.PCA_DIMS.update(WA=200, WB=200, W2=200, HA2=100)
    sets = dict(head_seed0=("WA",), head_seed1=("WB",), two_heads=("W2",), two_heads_full=("W2", "IA", "HA2"))
    tr = (d["split"] == "train") & ~d["aug"]
    te = (d["split"] == "test") & ~d["aug"]
    out = dict(lda={}, mlp={})
    for name, blk in sets.items():
        E = EV.LDAReader().fit(d, blk, tr).embed(d, te)
        e, sd = EV.eer_with_floor(E, d["pid"][te], d["sid"][te])
        v = [EV.mlp_eer(d, blk, s) for s in (1, 2, 3)]
        out["lda"][name] = dict(eer=e, sd=sd)
        out["mlp"][name] = dict(eer=float(np.mean(v)), sd=float(np.std(v, ddof=1)), seeds=v)
        print(f"{name:15s} lda {e:.4f} (±{sd:.4f})  mlp {np.mean(v):.4f} ± {np.std(v, ddof=1):.4f}", flush=True)
    out["distances"] = levels(d["W2"][te], d["pid"][te], d["sid"][te], None, np.random.default_rng(0))
    show("two heads distances (clean test)", out["distances"])
    json.dump(out, open(os.path.join(HERE, "results", "two_heads.json"), "w"), indent=1)


if __name__ == "__main__":
    main()

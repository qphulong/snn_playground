"""compare12.py — lab_12: an STDP trio against C2 and lagged C2, same clips, split and readers (lda, mlp 3 seeds).

  python compare12.py TAG run1,run2,run3        e.g.  H48 H48_s0,H48_s1,H48_s2   -> results/compare12_<TAG>.json

Sets: trio (200 PCA dims, as join_heads.py), c0all (input rates + C2), c0_lag1 (+ 10 ms lag, diag12.py),
trio_c0all (trio + rates + C2: does STDP hold identity C2 does not?), and the same trio / c0all / c0_lag1 read with
400 PCA dims per block (is the 200-dim reader the limit for the bigger vectors?).
"""
import json
import os
import sys
import time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import c0_control as C0   # noqa: E402
import evaluate as EV   # noqa: E402


def main():
    tag, runs = sys.argv[1], sys.argv[2].split(",")
    f = np.load(os.path.join(HERE, "runs", "c0_M20.npz"))
    g = np.load(os.path.join(HERE, "runs", "lag_M20.npz"))
    z0, WJ = C0.trio_weights(runs)
    assert np.array_equal(f["idx"], z0["idx"]) and np.array_equal(f["idx"], g["idx"])
    d = dict(IA=EV._norm_act(f["in_counts"].astype(np.float32)), C0all=f["C0all"], L1=g["L1"].astype(np.float32), WJ=WJ,
             pid=z0["person_ids"].astype(str), sid=z0["session_ids"].astype(str),
             split=z0["split"].astype(str), aug=z0["aug"].astype(bool))
    d.update(WJx=d["WJ"], C0allx=d["C0all"], L1x=d["L1"])
    EV.PCA_DIMS.update(WJ=200, C0all=200, L1=200, WJx=400, C0allx=400, L1x=400)
    sets = dict(trio=("WJ",), c0all=("IA", "C0all"), c0_lag1=("IA", "C0all", "L1"), trio_c0all=("WJ", "IA", "C0all"),
                trio_pca400=("WJx",), c0all_pca400=("IA", "C0allx"), c0_lag1_pca400=("IA", "C0allx", "L1x"))
    tr = (d["split"] == "train") & ~d["aug"]
    te = (d["split"] == "test") & ~d["aug"]
    out = dict(tag=tag, runs=runs, dims={k: int(sum(d[b].shape[1] for b in v)) for k, v in sets.items()}, lda={}, mlp={})
    for name, blk in sets.items():
        E = EV.LDAReader().fit(d, blk, tr).embed(d, te)
        e, sd = EV.eer_with_floor(E, d["pid"][te], d["sid"][te])
        v = [EV.mlp_eer(d, blk, s) for s in (1, 2, 3)]
        out["lda"][name] = dict(eer=e, sd=sd)
        out["mlp"][name] = dict(eer=float(np.mean(v)), sd=float(np.std(v, ddof=1)), seeds=v)
        print(time.strftime("%H:%M:%S"), f"[cmp] {tag} {name:15s} dims {out['dims'][name]:6d} lda {e:.4f} (±{sd:.4f})  "
              f"mlp {np.mean(v):.4f} ± {np.std(v, ddof=1):.4f} {np.round(v, 4).tolist()}", flush=True)
        json.dump(out, open(os.path.join(HERE, "results", f"compare12_{tag}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()

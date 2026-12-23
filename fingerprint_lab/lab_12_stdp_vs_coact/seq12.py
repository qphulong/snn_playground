"""seq12.py — lab_12 idea 1 (user): can a reader use the fingerprint's PAST, not only its frozen summary?

STDP side: a trio run with snap_seg=6 (wta_screen.py) -> runs/wseg_<run>.npy = the snapshot mean of the weights over each
1/6 of pass 2 (~5 s), raw neuron order; matched with the run's own perm (wta_<run>.npz), as the final weights.
C2 side (fair twin): C2 over the same 6 pieces of the clip (inpair12.py build -> runs/inpair.npz SEG).

Same split and readers (lda, mlp 3 seeds), 200 PCA dims per block. The over-time reader = the 6 pieces as 6 blocks
(the MLP sees which piece is which), plus two summaries of the trajectory: spread over the pieces (std) and drift
(last piece - first piece).

  python seq12.py TAG run1,run2,run3 [c2]     e.g. SG24 SG24_s0,SG24_s1,SG24_s2 c2   -> results/seq12_<TAG>.json
  (c2: also score the C2 sets; they do not depend on the trio)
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
from join_heads import find   # noqa: E402


def pieces(runs):
    """(n, 6, D) matched trio weights per piece, same row order as wta_<run>.npz."""
    out = []
    for r in runs:
        z = np.load(find(r))
        ws = np.load(os.path.join(HERE, "runs", f"wseg_{r}.npy"), mmap_mode="r")[z["idx"]].astype(np.float32)
        out.append(np.stack([w[:, :, p] for w, p in zip(ws, z["perm"])]).reshape(len(ws), ws.shape[1], -1))
    return np.concatenate(out, 2)


def main():
    tag, runs = sys.argv[1], sys.argv[2].split(",")
    with_c2 = len(sys.argv) > 3 and sys.argv[3] == "c2"
    f = np.load(os.path.join(HERE, "runs", "c0_M20.npz"))
    p = np.load(os.path.join(HERE, "runs", "inpair.npz"))
    z0, WJ = C0.trio_weights(runs)
    assert np.array_equal(f["idx"], z0["idx"]) and np.array_equal(f["idx"], p["idx"])
    WS = pieces(runs)
    check = dict(final_vs_mean_of_pieces_max_abs=float(np.abs(WS.mean(1) - WJ).max()), wj_abs_mean=float(np.abs(WJ).mean()))
    print(time.strftime("%H:%M:%S"), f"[seq] {tag} pieces {WS.shape} check {check}", flush=True)
    d = dict(IA=EV._norm_act(f["in_counts"].astype(np.float32)), C0all=f["C0all"], WJ=WJ,
             WSD=WS.std(1), WDR=WS[:, -1] - WS[:, 0],
             pid=z0["person_ids"].astype(str), sid=z0["session_ids"].astype(str),
             split=z0["split"].astype(str), aug=z0["aug"].astype(bool))
    n = WS.shape[1]
    for k in range(n):
        d[f"WS{k}"] = WS[:, k]
    SEG = p["SEG"].astype(np.float32)
    for k in range(n):
        d[f"CS{k}"] = SEG[:, k]
    d.update(CSD=SEG.std(1), CDR=SEG[:, -1] - SEG[:, 0])
    for k in d:
        if k not in ("pid", "sid", "split", "aug", "IA"):
            EV.PCA_DIMS[k] = 200
    sets = dict(final=("WJ",), pieces=tuple(f"WS{k}" for k in range(n)), final_spread=("WJ", "WSD"),
                final_drift=("WJ", "WDR"), first=("WS0",), last=(f"WS{n - 1}",))
    if with_c2:
        sets.update(c2_whole=("IA", "C0all"), c2_pieces=("IA",) + tuple(f"CS{k}" for k in range(n)),
                    c2_spread=("IA", "C0all", "CSD"), c2_drift=("IA", "C0all", "CDR"))
    tr = (d["split"] == "train") & ~d["aug"]
    te = (d["split"] == "test") & ~d["aug"]
    out = dict(tag=tag, runs=runs, check=check, dims={}, lda={}, mlp={})
    path = os.path.join(HERE, "results", f"seq12_{tag}.json")
    for name, blk in sets.items():
        out["dims"][name] = int(sum(d[b].shape[1] for b in blk))
        E = EV.LDAReader().fit(d, blk, tr).embed(d, te)
        e, sd = EV.eer_with_floor(E, d["pid"][te], d["sid"][te])
        v = [EV.mlp_eer(d, blk, s) for s in (1, 2, 3)]
        out["lda"][name] = dict(eer=e, sd=sd)
        out["mlp"][name] = dict(eer=float(np.mean(v)), sd=float(np.std(v, ddof=1)), seeds=v)
        print(time.strftime("%H:%M:%S"), f"[seq] {tag} {name:13s} dims {out['dims'][name]:6d} lda {e:.4f} (±{sd:.4f})  "
              f"mlp {np.mean(v):.4f} ± {np.std(v, ddof=1):.4f} {np.round(v, 4).tolist()}", flush=True)
        json.dump(out, open(path, "w"), indent=1)


if __name__ == "__main__":
    main()

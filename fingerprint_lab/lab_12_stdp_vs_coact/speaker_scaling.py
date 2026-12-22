"""speaker_scaling.py — lab_07: does persist's edge over reset grow with the number of training speakers?

Readers (the screen's lda and mlp, as join_heads.py) trained on nested random subsets of the 600 screen training
speakers (150, 300, 600; draws 0 and 1 for the subsets, 600 = the full screen). Test set unchanged (200 speakers).
Each subset is used for both arms (paired). The mlp's held-out dev speakers scale with the subset (1/6 of it: 25, 50,
100; 100 of 600 = the screen).
Arms: reset = b0, b1, b2 (lab 6), persist = P_s0, P_s1, P_s2. Feature sets: each single network and the trio.

Overlap: per arm, how alike the three networks' fingerprints are, as the correlation between their clip-to-clip
distance matrices on the clean test clips (each network's weights standardised per synapse, Euclidean distances).

  python speaker_scaling.py   -> results/speaker_scaling.json (written after every job, so a stop keeps what is done)
"""
import json
import os
import sys
import time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

import evaluate as EV
from join_heads import find

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results", "speaker_scaling.json")
ARMS = dict(reset=["b0", "b1", "b2"], persist=["P_s0", "P_s1", "P_s2"])
SIZES = [(150, 0), (150, 1), (300, 0), (300, 1), (600, 0)]


def load(run):
    z = np.load(find(run))
    w = np.stack([x[:, p] for x, p in zip(z["Wraw"].astype(np.float32), z["perm"])])
    return z, w.reshape(len(w), -1)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def overlap(Ws, te):
    """correlation between the networks' clip-to-clip distance matrices (upper triangle), per pair"""
    D = []
    for w in Ws:
        x = w[te]
        x = (x - x.mean(0)) / np.maximum(x.std(0), 1e-12)
        sq = (x * x).sum(1)
        d = np.sqrt(np.maximum(sq[:, None] + sq[None, :] - 2 * x @ x.T, 0))
        D.append(d[np.triu_indices(len(x), 1)])
    return {f"{i}-{j}": float(np.corrcoef(D[i], D[j])[0, 1]) for i in range(3) for j in range(i + 1, 3)}


def main():
    res = json.load(open(OUT)) if os.path.exists(OUT) else dict(jobs={}, overlap={})
    data = {}
    for arm, runs in ARMS.items():
        loaded = [load(r) for r in runs]
        z0 = loaded[0][0]
        for z, _ in loaded:
            assert np.array_equal(z0["idx"], z["idx"]) and np.array_equal(z0["person_ids"], z["person_ids"])
        data[arm] = (z0, [w for _, w in loaded])
    z0 = data["reset"][0]
    assert np.array_equal(z0["idx"], data["persist"][0]["idx"])
    pid, sid = z0["person_ids"].astype(str), z0["session_ids"].astype(str)
    split0, aug = z0["split"].astype(str), z0["aug"].astype(bool)
    te = (split0 == "test") & ~aug
    for arm, (_, Ws) in data.items():
        if arm not in res["overlap"]:
            res["overlap"][arm] = overlap(Ws, te)
            log("overlap", arm, res["overlap"][arm])
            json.dump(res, open(OUT, "w"), indent=1)
    spk = np.array(sorted(set(pid[(split0 == "train") & ~aug])))
    assert len(spk) == 600
    for n, draw in SIZES:
        keep = set(np.random.default_rng(100 + draw).permutation(spk)[:n])      # nested: 150 of draw k inside its 300
        split = np.where((split0 == "train") & ~np.isin(pid, list(keep)), "unused", split0)
        for arm, (_, Ws) in data.items():
            for fs in ("trio", "net0", "net1", "net2"):
                key = f"{arm}|{fs}|{n}|{draw}"
                if key in res["jobs"]:
                    continue
                X = np.hstack(Ws) if fs == "trio" else Ws[int(fs[-1])]
                d = dict(WJ=X, pid=pid, sid=sid, split=split, aug=aug)
                EV.PCA_DIMS.update(WJ=200)
                tr = (split == "train") & ~aug
                E = EV.LDAReader().fit(d, ("WJ",), tr).embed(d, te)
                e, _ = EV.eer_with_floor(E, pid[te], sid[te])
                v = [EV.mlp_eer(d, ("WJ",), s, n_dev=n // 6) for s in (1, 2, 3)]
                res["jobs"][key] = dict(lda=float(e), mlp=float(np.mean(v)), mlp_seeds=[float(x) for x in v])
                log(key, f"lda {e:.4f} mlp {np.mean(v):.4f}")
                json.dump(res, open(OUT, "w"), indent=1)
    log("done")


if __name__ == "__main__":
    sys.exit(main())

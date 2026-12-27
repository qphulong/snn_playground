"""leaky12.py — lab_12 idea 1, the fair C2 twin of the STDP pieces.

Each STDP piece (snap_seg=6) is the mean of the weights over 1/6 of pass 2, and the weights remember all earlier audio
(pass 1 + pass 2 so far, with forgetting). Plain C2 pieces only see their own ~5 s. The twin: "leaky C2" =
running mean of z_i z_j (10 ms bins, z-scored over the whole clip, as C2) with exponential forgetting tau_f over the
2-pass stream (pass 1 + pass 2, identical spikes as the STDP input), averaged over the same 6 pieces of pass 2 (same
cuts: multiples of 100 ms).  tau_f = 3 s, 10 s, 30 s.

  python leaky12.py build      -> runs/leaky.npz (LC<tau> (n, 6, 3160) float16)
  python leaky12.py score      -> results/leaky12.json  (lda + the PCA-front mlp, as ctrl12 pcamlp)
"""
import json
import os
import sys
import time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import multiprocessing as mp

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import inpair12 as IP   # noqa: E402
import c0_control as C0   # noqa: E402

TAUS_S = (3, 10, 30)
NPZ = os.path.join(HERE, "runs", "leaky.npz")
BIN = C0.BIN_MS


def piece_weights(T, tau_bins, n_seg=6, norm_dt=100):
    """(n_seg, 2 nb) weights over the 2-pass stream of 10 ms bins: mean over the piece's bins t of
    (1 - d) sum_{s <= t} d^(t - s) [bin s]."""
    nb = T // BIN
    cuts = [0] + [int(round(T * k / n_seg / norm_dt)) * norm_dt // BIN for k in range(1, n_seg)] + [nb]
    d = np.exp(-1.0 / tau_bins)
    s = np.arange(2 * nb)
    A = np.zeros((n_seg, 2 * nb))
    for k in range(n_seg):
        a, b = nb + cuts[k], nb + cuts[k + 1]
        L = b - a
        before = s < a                                    # sum_{t=a}^{b-1} d^(t-s) = d^(a-s) (1 - d^L) / (1 - d)
        A[k, before] = d ** (a - s[before]) * (1 - d ** L) / (1 - d)
        inside = (s >= a) & (s < b)                       # sum_{t=s}^{b-1} d^(t-s) = (1 - d^(b-s)) / (1 - d)
        A[k, inside] = (1 - d ** (b - s[inside])) / (1 - d)
        A[k] *= (1 - d) / L
    return A


def _one(e):
    if not os.path.exists(os.path.join(IP.CACHE, f"{e['idx']:06d}.npy")):
        return e["idx"], None
    S, _, _ = IP.spikes_for(e)
    T = S.shape[1]
    nb = T // BIN
    x = S[:, :nb * BIN].reshape(80, nb, BIN).sum(2).astype(np.float64)
    z = x - x.mean(1, keepdims=True)
    sd = z.std(1, keepdims=True)
    z = np.where(sd > 0, z / np.maximum(sd, 1e-12), 0.0)
    z2 = np.concatenate([z, z], 1)
    out = {}
    for ts in TAUS_S:
        A = piece_weights(T, ts * 1000 / BIN)
        out[f"LC{ts}"] = np.stack([((z2 * a) @ z2.T)[IP.IU] for a in A]).astype(np.float16)
    return e["idx"], out


def build():
    from screen import split, zca_cal
    entries = split()
    cal = zca_cal(entries, None, os.path.dirname(IP.CACHE))
    IP._init(cal)
    _one(entries[0])
    res, t0 = {}, time.time()
    with mp.get_context("fork").Pool(os.cpu_count() or 2, IP._init, (cal,)) as pool:
        for n, (i, r) in enumerate(pool.imap_unordered(_one, entries, 4), 1):
            if r is not None:
                res[i] = r
            if n % 1000 == 0 or n == len(entries):
                IP.log(f"[leaky] {n}/{len(entries)} clips {time.time() - t0:.0f}s")
    keep = sorted(res)
    np.savez(NPZ, idx=np.array(keep), **{k: np.stack([res[i][k] for i in keep]) for k in res[keep[0]]})


def score():
    import evaluate as EV
    import ctrl12 as CT
    f, d = CT.base()
    q = np.load(NPZ)
    assert np.array_equal(f["idx"], q["idx"])
    tr = (d["split"] == "train") & ~d["aug"]
    te = (d["split"] == "test") & ~d["aug"]
    allm = np.ones(len(d["pid"]), bool)
    out = dict(dims={}, lda={}, mlp={})
    path = os.path.join(HERE, "results", "leaky12.json")
    for ts in TAUS_S:
        LC = q[f"LC{ts}"].astype(np.float32)
        for k in range(6):
            d[f"LC{k}"] = np.ascontiguousarray(LC[:, k]); EV.PCA_DIMS[f"LC{k}"] = 200
        del LC
        for name, blk in ((f"leaky{ts}s_pieces", ("IA",) + tuple(f"LC{k}" for k in range(6))),
                          (f"leaky{ts}s_mean", None)):
            if blk is None:            # mean over the 6 pieces = one leaky-C2 summary (the "final" analogue)
                d["LCm"] = np.mean([d[f"LC{k}"] for k in range(6)], 0); EV.PCA_DIMS["LCm"] = 200
                blk = ("IA", "LCm")
            r = EV.LDAReader().fit(d, blk, tr)
            e, sd = EV.eer_with_floor(r.embed(d, te), d["pid"][te], d["sid"][te])
            dz = dict(Z=r._pca(d, allm).astype(np.float32), pid=d["pid"], sid=d["sid"], split=d["split"], aug=d["aug"])
            v = [EV.mlp_eer(dz, ("Z",), s) for s in (1, 2, 3)]
            out["dims"][name] = int(dz["Z"].shape[1])
            out["lda"][name] = dict(eer=e, sd=sd)
            out["mlp"][name] = dict(eer=float(np.mean(v)), sd=float(np.std(v, ddof=1)), seeds=v)
            IP.log(f"[leaky] {name:18s} reader dims {out['dims'][name]:5d} lda {e:.4f} (±{sd:.4f})  mlp {np.mean(v):.4f}"
                   f" ± {np.std(v, ddof=1):.4f} {np.round(v, 4).tolist()}")
            json.dump(out, open(path, "w"), indent=1)


if __name__ == "__main__":
    {"build": build, "score": score}[sys.argv[1]]()

"""diag12.py — lab_12 step 0: why does co-activation (C2 = c0all) beat the STDP trio on the screen? No STDP runs.

Screen = lab_11 phase 1, mel20 front end (cache_j6x8000_mel20), same split / readers (evaluate.py: lda, mlp 3 seeds).
Reference numbers (lab_11 results/c0_M20.json): c0all lda 0.1165 mlp 0.1223, trio lda 0.1304 mlp 0.1332.

  A1 topk   C2 rebuilt per clip from its top-k eigen-components (k = 1, 2, 4, 8, 16, 32), + input rates.
            How many patterns does C2 need to fall to the trio's level? (coverage hypothesis)
  A2 rates  trio + input rates (C2 carries the 80 input rates, the trio does not).
  A3 lags   one more frozen input pass (same input as C0), 10 ms bins:
              L_k[i, j] = mean_t z_i(t) z_j(t + k)  (k = 1, 2 bins = 10, 20 ms; full 80 x 80, i leads j)
            sets: c0all + L1, c0all + L1 + L2, c0all + asym1 (the antisymmetric part L1 - L1^T, i < j).
            Check: the zero-lag matrix of this pass must equal the stored C0all.

  python diag12.py            -> runs/lag_M20.npz, results/diag12.json, log on stdout
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json
import multiprocessing as mp
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from snnfp import extract as X, variants as V   # noqa: E402
from step0_lags import EXC, VERSION   # noqa: E402
import c0_control as C0   # noqa: E402

CACHE = os.path.join(HERE, "cache_j6x8000_mel20", "zca20")
IN_GAIN = json.load(open(os.path.join(HERE, "results", "in_gain_cache_j6x8000_mel20.json")))["in_gain"]
RUNS = ["M20_s0", "M20_s1", "M20_s2"]
LAG_NPZ = os.path.join(HERE, "runs", "lag_M20.npz")
OUT = os.path.join(HERE, "results", "diag12.json")
IU = np.triu_indices(80, 1)
_W = {}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def _init(cal):
    _W["ex"] = X.Extractor(dict(V.get(VERSION), in_gain=IN_GAIN), cal, EXC, frame_ms=C0.BIN_MS)


def lag_mats(x, lags=(1, 2)):
    """x (80, F) counts -> zero-lag C (80, 80) and L_k (80, 80) with L_k[i, j] = mean_t z_i(t) z_j(t + k)."""
    z = x - x.mean(1, keepdims=True)
    sd = z.std(1, keepdims=True)
    z = np.where(sd > 0, z / np.maximum(sd, 1e-12), 0.0)
    F = z.shape[1]
    out = [(z @ z.T) / max(F, 1)]
    for k in lags:
        out.append((z[:, :-k] @ z[:, k:].T) / max(F - k, 1))
    return out


def _one(e):
    path = os.path.join(CACHE, f"{e['idx']:06d}.npy")
    if not os.path.exists(path):
        return e["idx"], None
    ex = _W["ex"]
    s = X.label_seed(e["label"])
    r = ex.net.run(ex.current(np.load(path), s), s, frame_ms=C0.BIN_MS, plastic=False, n_epochs=1)
    Cz, L1, L2 = lag_mats(r["in_frames"].astype(np.float64))
    return e["idx"], (Cz[IU].astype(np.float32), L1.ravel().astype(np.float16), L2.ravel().astype(np.float16))


def build_lags(entries, cal):
    _init(cal)
    _one(entries[0])
    res, t0 = {}, time.time()
    with mp.get_context("fork").Pool(os.cpu_count() or 2, _init, (cal,)) as pool:
        for n, (i, r) in enumerate(pool.imap_unordered(_one, entries, 8), 1):
            if r is not None:
                res[i] = r
            if n % 1000 == 0 or n == len(entries):
                log(f"[lag] {n}/{len(entries)} clips {time.time() - t0:.0f}s")
    keep = sorted(res)
    np.savez(LAG_NPZ, idx=np.array(keep), C0=np.stack([res[i][0] for i in keep]),
             L1=np.stack([res[i][1] for i in keep]), L2=np.stack([res[i][2] for i in keep]))


def topk(c_triu, k):
    """per clip: full correlation from its upper triangle (diag 1) -> rank-k rebuild -> upper triangle."""
    out = np.empty_like(c_triu)
    M = np.zeros((80, 80))
    for n, v in enumerate(c_triu):
        M[:] = 0.0
        M[IU] = v
        M = M + M.T + np.eye(80)
        w, U = np.linalg.eigh(M)
        U, w = U[:, -k:], w[-k:]
        out[n] = ((U * w) @ U.T)[IU]
    return out


def main():
    import evaluate as EV
    from screen import split, zca_cal
    entries = split()
    if not os.path.exists(LAG_NPZ):
        build_lags(entries, zca_cal(entries, None, os.path.dirname(CACHE)))
    f = np.load(os.path.join(HERE, "runs", "c0_M20.npz"))
    g = np.load(LAG_NPZ)
    assert np.array_equal(f["idx"], g["idx"])
    z0, WJ = C0.trio_weights(RUNS)
    assert np.array_equal(f["idx"], z0["idx"])
    check = dict(c0_max_abs_diff=float(np.abs(g["C0"] - f["C0all"]).max()))
    log(f"[diag] zero-lag check vs stored C0all: {check}")
    L1 = g["L1"].astype(np.float32).reshape(-1, 80, 80)
    asym = (L1 - L1.transpose(0, 2, 1))[:, IU[0], IU[1]]
    d = dict(IA=EV._norm_act(f["in_counts"].astype(np.float32)), C0all=f["C0all"], WJ=WJ,
             L1=g["L1"].astype(np.float32), L2=g["L2"].astype(np.float32), A1=asym,
             pid=z0["person_ids"].astype(str), sid=z0["session_ids"].astype(str),
             split=z0["split"].astype(str), aug=z0["aug"].astype(bool))
    EV.PCA_DIMS.update(WJ=200, C0all=200, L1=200, L2=200, A1=200)
    sets = dict(c0all=("IA", "C0all"), trio=("WJ",), trio_rates=("WJ", "IA"))
    t0 = time.time()
    for k in (1, 2, 4, 8, 16, 32):
        d[f"C0k{k}"] = topk(f["C0all"].astype(np.float64), k).astype(np.float32)
        EV.PCA_DIMS[f"C0k{k}"] = 200
        sets[f"c0top{k}"] = ("IA", f"C0k{k}")
    log(f"[diag] top-k rebuilds {time.time() - t0:.0f}s")
    sets.update(c0_lag1=("IA", "C0all", "L1"), c0_lag12=("IA", "C0all", "L1", "L2"), c0_asym1=("IA", "C0all", "A1"),
                lag1_only=("IA", "L1"))
    tr = (d["split"] == "train") & ~d["aug"]
    te = (d["split"] == "test") & ~d["aug"]
    out = dict(runs=RUNS, check=check, dims={k: int(sum(d[b].shape[1] for b in v)) for k, v in sets.items()},
               lda={}, mlp={})
    for name, blk in sets.items():
        E = EV.LDAReader().fit(d, blk, tr).embed(d, te)
        e, sd = EV.eer_with_floor(E, d["pid"][te], d["sid"][te])
        v = [EV.mlp_eer(d, blk, s) for s in (1, 2, 3)]
        out["lda"][name] = dict(eer=e, sd=sd)
        out["mlp"][name] = dict(eer=float(np.mean(v)), sd=float(np.std(v, ddof=1)), seeds=v)
        log(f"[diag] {name:11s} dims {out['dims'][name]:5d} lda {e:.4f} (±{sd:.4f})  mlp {np.mean(v):.4f} ± "
            f"{np.std(v, ddof=1):.4f} {np.round(v, 4).tolist()}")
        json.dump(out, open(OUT, "w"), indent=1)


if __name__ == "__main__":
    main()

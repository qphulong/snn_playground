"""c0_control.py — lab_07 experiment 1: does the STDP trio beat a no-learning statistic of its own input?

C0 = zero-lag co-activation of the input spikes (lab_02 step0_lags.py, unchanged definition):
  x = input spike counts (80 neurons, 10 ms bins), the exact input the screen networks saw
      (B_hz20_in20 input layer, screen in_gain, same encoder cache, same per-clip noise seed);
  z = x standardised per neuron over the clip;  C0[i, j] = mean_t z_i(t) z_j(t)  (a correlation).
Two pair sets:
  near  pairs at most 5 bands apart, full 80 x 80 mask as in step0 (3,040 numbers; reproduces step0)
  all   every pair once, i < j (3,160 numbers): the fair control for the fully connected network
Trio = the stored lab_06 screen runs of F_sparse24, routing seeds 0/1/2, weights only, joined
(join_heads.py: stored float16, neurons matched to the shared start) = 5,760 numbers.

Feature sets, same readers and split as every screen (evaluate.py: lda, mlp 3 seeds):
  rates          input rates only (80)
  c0near_step0   rates + C0 near, lda with 100 PCA dims for C0 (step0's setting; lda only, reproduction)
  c0near         rates + C0 near, 200 PCA dims (= the trio's)
  c0all          rates + C0 all, 200 PCA dims            <- the control
  c0all_only     C0 all alone
  trio           trio weights (200 PCA dims)              <- the system
  trio_c0all     trio weights + rates + C0 all            (does STDP hold identity C0 does not?)

  python c0_control.py TAG CACHE RUNS [IN_GAIN]      (lab_11: IN_GAIN = the front end's matched in_gain) e.g.  L5 cache/zca20 b0,b1,b2
                                                 J15 cache_j3x8000/zca20 J15_s0,J15_s1,J15_s2
  -> runs/c0_<TAG>.npz (features), results/c0_<TAG>.json
Checks printed: input counts against the stored runs' in_counts (same clips, must match).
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
from step0_lags import EXC, IN_GAIN, VERSION, pair_mask   # noqa: E402

BIN_MS = 10
_W = {}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def c0_matrix(x):
    """x (80, F) spike counts per bin -> C0 (80, 80) float64 (zero-sd neurons give 0 rows)."""
    z = x - x.mean(1, keepdims=True)
    sd = z.std(1, keepdims=True)
    z = np.where(sd > 0, z / np.maximum(sd, 1e-12), 0.0)
    return (z @ z.T) / max(z.shape[1], 1)


def _init(cal, cache, in_gain=IN_GAIN):
    _W["ex"] = X.Extractor(dict(V.get(VERSION), in_gain=in_gain), cal, EXC, frame_ms=BIN_MS)
    _W["cache"] = cache
    _W["near"] = pair_mask()
    _W["iu"] = np.triu_indices(80, 1)


def _one(e):
    path = os.path.join(_W["cache"], f"{e['idx']:06d}.npy")
    if not os.path.exists(path):
        return e["idx"], None
    ex = _W["ex"]
    s = X.label_seed(e["label"])
    r = ex.net.run(ex.current(np.load(path), s), s, frame_ms=BIN_MS, plastic=False, n_epochs=1)
    C = c0_matrix(r["in_frames"].astype(np.float64))
    return e["idx"], (r["in_counts"].astype(np.float32), C[_W["near"]].astype(np.float32),
                      C[_W["iu"]].astype(np.float32))


def build(entries, cal, cache, out_npz, in_gain=IN_GAIN):
    _init(cal, cache, in_gain)
    _one(entries[0])                                  # JIT compile before forking
    res, t0 = {}, time.time()
    with mp.get_context("fork").Pool(os.cpu_count() or 2, _init, (cal, cache, in_gain)) as pool:
        for n, (i, r) in enumerate(pool.imap_unordered(_one, entries, 8), 1):
            if r is not None:
                res[i] = r
            if n % 1000 == 0 or n == len(entries):
                log(f"[c0] {n}/{len(entries)} clips {time.time() - t0:.0f}s")
    keep = sorted(res)
    np.savez(out_npz, idx=np.array(keep), in_counts=np.stack([res[i][0] for i in keep]),
             C0near=np.stack([res[i][1] for i in keep]), C0all=np.stack([res[i][2] for i in keep]))


def trio_weights(runs):
    from join_heads import find
    zs = [np.load(find(r)) for r in runs]
    for z in zs[1:]:
        assert np.array_equal(zs[0]["idx"], z["idx"])
    W = [np.stack([x[:, p] for x, p in zip(z["Wraw"].astype(np.float32), z["perm"])]).reshape(len(z["idx"]), -1)
         for z in zs]
    return zs[0], np.hstack(W)


def main():
    import evaluate as EV
    from screen import split, zca_cal
    tag, cache, runs = sys.argv[1], os.path.join(HERE, sys.argv[2]), sys.argv[3].split(",")
    out_npz = os.path.join(HERE, "runs", f"c0_{tag}.npz")
    entries = split()
    in_gain = float(sys.argv[4]) if len(sys.argv) > 4 else IN_GAIN     # lab_11: the front end's matched in_gain
    if not os.path.exists(out_npz):     # lab_11: the calibration stored next to the cache (its own front end)
        build(entries, zca_cal(entries, None, os.path.dirname(cache)), cache, out_npz, in_gain)
    f = np.load(out_npz)
    z0, WJ = trio_weights(runs)
    assert np.array_equal(f["idx"], z0["idx"]), "feature clips != run clips"
    ic_run = z0["in_counts"].astype(np.float64)
    ic = f["in_counts"].astype(np.float64)
    ratio = ic_run.sum() / max(ic.sum(), 1)
    check = dict(max_abs_diff=float(np.abs(ic_run - ic).max()), identical=bool(np.array_equal(ic_run, ic)),
                 total_ratio_run_over_c0=float(ratio),
                 max_abs_diff_scaled=float(np.abs(ic_run - ic * round(ratio)).max()))
    log(f"[c0] input counts vs stored run {runs[0]}: {check}")
    d = dict(IA=EV._norm_act(f["in_counts"].astype(np.float32)), C0near=f["C0near"], C0all=f["C0all"],
             C0near100=f["C0near"], WJ=WJ,
             pid=z0["person_ids"].astype(str), sid=z0["session_ids"].astype(str),
             split=z0["split"].astype(str), aug=z0["aug"].astype(bool))
    EV.PCA_DIMS.update(WJ=200, C0near=200, C0all=200, C0near100=100)
    sets = dict(rates=("IA",), c0near_step0=("IA", "C0near100"), c0near=("IA", "C0near"), c0all=("IA", "C0all"),
                c0all_only=("C0all",), trio=("WJ",), trio_c0all=("WJ", "IA", "C0all"))
    lda_only = {"c0near_step0"}
    tr = (d["split"] == "train") & ~d["aug"]
    te = (d["split"] == "test") & ~d["aug"]
    out = dict(tag=tag, cache=sys.argv[2], runs=runs, bin_ms=BIN_MS, clips=int(len(f["idx"])),
               dims={k: int(sum(d[b].shape[1] for b in v)) for k, v in sets.items()},
               input_check=check, lda={}, mlp={})
    for name, blk in sets.items():
        E = EV.LDAReader().fit(d, blk, tr).embed(d, te)
        e, sd = EV.eer_with_floor(E, d["pid"][te], d["sid"][te])
        out["lda"][name] = dict(eer=e, sd=sd)
        msg = f"[c0] {tag} {name:13s} dims {out['dims'][name]:5d} lda {e:.4f} (±{sd:.4f})"
        if name not in lda_only:
            v = [EV.mlp_eer(d, blk, s) for s in (1, 2, 3)]
            out["mlp"][name] = dict(eer=float(np.mean(v)), sd=float(np.std(v, ddof=1)), seeds=v)
            msg += f"  mlp {np.mean(v):.4f} ± {np.std(v, ddof=1):.4f} {np.round(v, 4).tolist()}"
        log(msg)
        json.dump(out, open(os.path.join(HERE, "results", f"c0_{tag}.json"), "w"), indent=1)
    g = {r: out[r]["c0all"]["eer"] - out[r]["trio"]["eer"] for r in ("lda", "mlp")}
    h = {r: out[r]["c0all"]["eer"] - out[r]["trio_c0all"]["eer"] for r in ("lda", "mlp")}
    out["trio_vs_c0all"] = g          # > 0: trio better
    out["trio_adds_to_c0all"] = h     # > 0: adding the trio to C0 helps
    json.dump(out, open(os.path.join(HERE, "results", f"c0_{tag}.json"), "w"), indent=1)
    log(f"[c0] {tag} c0all - trio: lda {g['lda']:+.4f} mlp {g['mlp']:+.4f} | "
        f"c0all - (trio+c0all): lda {h['lda']:+.4f} mlp {h['mlp']:+.4f}")


if __name__ == "__main__":
    main()

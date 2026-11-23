"""step0_lags.py — lab_02 experiment 3, step 0: is there speaker identity in the input's timing at
the delay taps' lags, beyond what the input rates and zero-lag co-activation already carry?

No STDP: the B_hz20_in20 input layer only (screen calibration, the exact input spikes the screen
saw: same encoder cache, gains and noise seeds), binned at 10 ms (= the zca20 frame hop).
Per clip, x = spikes (80 input neurons, 10 ms bins); z = x standardised per neuron over time;
  C_d[i, j] = mean_t z_i(t) z_j(t + d)      for input pairs at most R = 5 bands apart
                                             (what one hidden neuron's window can combine)
Feature sets, same readers as evaluate.py (lda + mlp, 3 seeds):
  rates      input rates (= the screen's `input` control, mlp 0.237)
  lag0       rates + C_0                     (co-activation, no time: what L1 can already see)
  lags       rates + C_0 + C_20 + C_40 + C_80 ms
  lagsonly   C_20 + C_40 + C_80 ms alone
Pass (fixed before the run): mlp EER(lags) <= mlp EER(lag0) - 0.01 -> the 20-80 ms timing carries
identity the network cannot see without taps -> build the taps. Otherwise the taps have little to
learn from, and we stop before the screen.

  python step0_lags.py            # writes results/step0_lags.json (+ runs/step0_lags.npz features)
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

VERSION = "B_hz20_in20"
IN_GAIN, EXC = 3.133962171418216, 2.3944493422401965      # results/eval_B_hz20_in20.json meta
BIN_MS, LAGS_MS, R = 10, (0, 20, 40, 80), 5
OUT_NPZ = os.path.join(HERE, "runs", "step0_lags.npz")
OUT_JSON = os.path.join(HERE, "results", "step0_lags.json")
_W = {}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def pair_mask(n_types=4, n_bands=20):
    band = np.arange(n_bands * n_types) // n_types
    return np.abs(band[:, None] - band[None, :]) <= R


def lag_features(x, mask):
    """x (N, F) spike counts per bin -> [C_d[mask] for d in LAGS_MS], float32."""
    z = x - x.mean(1, keepdims=True)
    sd = z.std(1, keepdims=True)
    z = np.where(sd > 0, z / np.maximum(sd, 1e-12), 0.0)
    out = []
    for d_ms in LAGS_MS:
        d = d_ms // BIN_MS
        F = z.shape[1] - d
        C = (z[:, :F] @ z[:, d:d + F].T) / max(F, 1)
        out.append(C[mask].astype(np.float32))
    return out


def _init(cal):
    spec = dict(V.get(VERSION), in_gain=IN_GAIN)
    _W["ex"] = X.Extractor(spec, cal, EXC, frame_ms=BIN_MS)
    _W["mask"] = pair_mask()


def _one(e):
    path = os.path.join(HERE, "cache", "zca20", f"{e['idx']:06d}.npy")
    if not os.path.exists(path):
        return e["idx"], None
    ex = _W["ex"]
    s = X.label_seed(e["label"])                     # replicate 0 = the screen's seed
    r = ex.net.run(ex.current(np.load(path), s), s, frame_ms=BIN_MS, plastic=False, n_epochs=1)
    return e["idx"], (r["in_counts"], lag_features(r["in_frames"].astype(np.float64), _W["mask"]))


def build(entries, cal):
    os.makedirs(os.path.dirname(OUT_NPZ), exist_ok=True)
    _init(cal)
    _one(entries[0])                                  # JIT compile before forking
    res = {}
    t0 = time.time()
    with mp.get_context("fork").Pool(os.cpu_count() or 2, _init, (cal,)) as pool:
        for n, (i, r) in enumerate(pool.imap_unordered(_one, entries, 8), 1):
            if r is not None:
                res[i] = r
            if n % 1000 == 0 or n == len(entries):
                log(f"[step0] {n}/{len(entries)} clips {time.time() - t0:.0f}s")
    keep = sorted(res)
    ent = [entries[i] for i in keep]
    np.savez(OUT_NPZ, in_counts=np.stack([res[i][0] for i in keep]),
             **{f"C{d}": np.stack([res[i][1][k] for i in keep]) for k, d in enumerate(LAGS_MS)},
             person_ids=np.array([e["person_id"] for e in ent]),
             session_ids=np.array([e["session_id"] for e in ent]),
             split=np.array([e["split"] for e in ent]), aug=np.array([bool(e["aug"]) for e in ent]))


def main():
    import evaluate as EV
    from screen import split, zca_cal
    entries = split()
    if not os.path.exists(OUT_NPZ):
        build(entries, zca_cal(entries))
    z = np.load(OUT_NPZ)
    d = dict(IA=EV._norm_act(z["in_counts"].astype(np.float32)), pid=z["person_ids"].astype(str),
             sid=z["session_ids"].astype(str), split=z["split"].astype(str), aug=z["aug"],
             **{f"C{l}": z[f"C{l}"] for l in LAGS_MS})
    lagk = tuple(f"C{l}" for l in LAGS_MS if l > 0)
    sets = dict(rates=("IA",), lag0=("IA", "C0"), lags=("IA", "C0") + lagk, lagsonly=lagk)
    log(f"[step0] {len(d['pid'])} clips, dims " + ", ".join(f"C{l} {d[f'C{l}'].shape[1]}" for l in LAGS_MS))
    tr = (d["split"] == "train") & ~d["aug"]
    te = (d["split"] == "test") & ~d["aug"]
    out = dict(version=VERSION, bin_ms=BIN_MS, lags_ms=LAGS_MS, R=R, lda={}, mlp={})
    for name, blk in sets.items():
        E = EV.LDAReader().fit(d, blk, tr).embed(d, te)
        e, sd = EV.eer_with_floor(E, d["pid"][te], d["sid"][te])
        out["lda"][name] = dict(eer=e, sd=sd)
        v = [EV.mlp_eer(d, blk, s) for s in (1, 2, 3)]
        out["mlp"][name] = dict(eer=float(np.mean(v)), sd=float(np.std(v, ddof=1)), seeds=v)
        log(f"[step0] {name:9s} lda {e:.4f} (±{sd:.4f})  mlp {np.mean(v):.4f} ± {np.std(v, ddof=1):.4f}")
    gain = out["mlp"]["lag0"]["eer"] - out["mlp"]["lags"]["eer"]
    out["pass"] = bool(gain >= 0.01)
    out["gain_lags_vs_lag0"] = gain
    json.dump(out, open(OUT_JSON, "w"), indent=1)
    log(f"[step0] lags vs lag0: {gain:+.4f} EER -> {'PASS' if out['pass'] else 'no pass'} (rule: >= 0.01)")


if __name__ == "__main__":
    main()

"""step0_gaps.py — lab_05 step 0: which input->hidden spike gaps really occur in F_sparse24 (k1)?

Runs k1 (= s0_ref, routing seed 0, exc_scale from s0_ref) on 200 training clips (seed 0 draw, no aug),
reads the spikes of the LAST pass at 1 ms, and counts, for gap d = -200..200 ms, how often an input spike
at t - d goes with a hidden spike at t (d > 0: input first = the LTP side of STDP; d < 0: hidden first =
LTD side). Chance = the same count if the spikes were spread evenly over the clip (rates kept).
excess(d) = observed - chance.  Two pair sets: all 80 x 24 pairs, and each hidden neuron's 8 strong
routing inputs only.

Then, for each tau, the learning signal the real gaps give, weighted by the STDP window exp(-d/tau)
on d = 1..200: the share of it that comes from 10-25, 25-60 and 60-150 ms.

  python step0_gaps.py        -> results/step0_gaps.json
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
from snnfp.fullwta import sparse_start   # noqa: E402
from step0_lags import IN_GAIN, VERSION   # noqa: E402
import wta_probe as WP   # noqa: E402

CACHE = os.path.join(HERE, "cache", "zca20")
REF = json.load(open(os.path.join(HERE, "results", "baseline_lab04", "wta_screen_s0_ref.json")))
D = 200
BANDS = dict(b10_25=(10, 25), b25_60=(25, 60), b60_150=(60, 150))
TAUS = (10, 16, 20, 30, 40, 60, 70, 100, 150)
_W = {}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def _init(cal):
    over = dict(REF["over"])
    w0 = sparse_start(REF["H"], k=REF["k"], weak=REF["weak"], seed=0)
    _W["net"] = WP.FullWTANetwork(WP.make_full_params(n_hidden=REF["H"], inh=REF["inh"], exc_scale=REF["exc_scale"], **over),
                                  w0=w0, fixed=w0, alpha=REF["alpha"])
    _W["ex"] = X.Extractor(dict(V.get(VERSION), in_gain=IN_GAIN), cal)
    _W["strong"] = w0.reshape(80, REF["H"]) >= 1.0          # (80, H)


def xcorr(a, b):
    """c[d + D] = sum_t a(t - d) b(t), d = -D..D (a, b 1-D)."""
    n = len(a) + len(b)
    f = np.fft.irfft(np.conj(np.fft.rfft(a, n)) * np.fft.rfft(b, n), n)
    return np.concatenate([f[-D:], f[:D + 1]])


def _one(e):
    s = X.label_seed(e["label"])
    r = _W["net"].run(_W["ex"].current(np.load(os.path.join(CACHE, f"{e['idx']:06d}.npy")), s), s, frame_ms=1)
    x = r["in_frames"].astype(np.float64)                  # (80, T) last pass
    y = r["hid_frames"].astype(np.float64)                 # (H, T)
    T = x.shape[1]
    lag = np.arange(-D, D + 1)
    ov = (T - np.abs(lag)).astype(np.float64)              # overlapping steps at each gap
    obs_all = xcorr(x.sum(0), y.sum(0))
    chance_all = x.sum() * y.sum() / T ** 2 * ov
    xs = _W["strong"].T.astype(np.float64) @ x             # (H, T): each hidden neuron's strong inputs summed
    obs_s = sum(xcorr(xs[j], y[j]) for j in range(y.shape[0]))
    chance_s = float((xs.sum(1) * y.sum(1)).sum()) / T ** 2 * ov
    return obs_all, chance_all, obs_s, chance_s, T, float(x.sum() / 80 / T * 1000), float(y.sum() / y.shape[0] / T * 1000)


def shares(ex):
    d = np.arange(1, D + 1)
    pos = ex[D + 1:]
    out = {}
    for tau in TAUS:
        sig = pos * np.exp(-d / tau)
        tot = sig.sum()
        out[str(tau)] = {b: float(sig[(d > lo) & (d <= hi)].sum() / tot) for b, (lo, hi) in BANDS.items()}
        out[str(tau)]["total_signal"] = float(tot)
    return out


def main():
    from screen import split, zca_cal
    entries = split()
    cal = zca_cal(entries)
    tr = [e for e in entries if e["split"] == "train" and not e["aug"]]
    pick = [tr[k] for k in np.random.default_rng(0).choice(len(tr), 200, replace=False)]
    _init(cal)
    _one(pick[0])                                          # JIT before forking
    t0 = time.time()
    with mp.get_context("fork").Pool(os.cpu_count() or 2, _init, (cal,)) as pool:
        res = pool.map(_one, pick, 4)
    log(f"200 clips {time.time() - t0:.0f}s")
    oa, ca, os_, cs = (np.sum([r[k] for r in res], 0) for k in range(4))
    T = np.array([r[4] for r in res])
    log(f"last-pass length mean {T.mean():.0f} ms; input {np.mean([r[5] for r in res]):.1f} Hz, "
        f"hidden {np.mean([r[6] for r in res]):.1f} Hz")
    out = dict(n_clips=200, lags=list(range(-D, D + 1)), T_mean=float(T.mean()))
    for name, o, c in (("all_pairs", oa, ca), ("strong_pairs", os_, cs)):
        ex = o - c
        ratio = o / c
        out[name] = dict(obs=o.tolist(), chance=c.tolist(), ratio=ratio.tolist(), shares=shares(ex))
        log(f"== {name}: observed / chance at gap d (input first = d > 0)")
        for d in (-100, -50, -25, -10, -5, 0, 1, 2, 3, 5, 8, 10, 15, 20, 25, 40, 60, 100, 150, 200):
            log(f"   d {d:5d} ms  ratio {ratio[d + D]:.3f}")
        log(f"   share of the real learning signal (d 1-200, weight exp(-d/tau)) per band:")
        for tau, s in out[name]["shares"].items():
            log(f"   tau {tau:>4s}  " + "  ".join(f"{b} {v:6.3f}" for b, v in s.items() if b != "total_signal")
                + f"  signal {s['total_signal']:.3g}")
    json.dump(out, open(os.path.join(HERE, "results", "step0_gaps.json"), "w"))


if __name__ == "__main__":
    main()

"""inpair12.py — lab_12 idea 2 (user): an all-to-all input -> input STDP layer that only learns.

Every ordered pair A -> B of the 80 input neurons (6,320 synapses) gets a weight that never touches any membrane.
The input spikes are the SNN's own (same current, seed and input LIF as the screen; checked against Network.run).

  Linear pair STDP, trace x_A(t) = sum_{t' < t} exp(-(t - t') / tau) s_A(t')  (strictly earlier spikes):
      F_AB = sum_t x_A(t) s_B(t)                         (A fired shortly before B, weighted by the window)
      W_AB = apre F_AB + apost F_BA   (apre 0.004, apost -0.0048, the hidden rule's ratio)
  per 1 s of audio (divided by T). 2 identical passes (reset mode) only scale a linear rule, so F is per pass.
  Soft-bound version (PSB): w in [0, 1], start 0.5, on B's spike  w_AB += a+ x_A (1 - w_AB),
      on A's spike  w_AB += a- x_B w_AB  (a+ 0.01, a- -0.012), 2 passes, readout = mean of the weights every 100 ms
      of pass 2 (the S protocol).
  Matched control (kernel C2): the same window on the z-scored 1 ms spike trains,
      K_AB = mean_t xz_A(t) z_B(t)  -> "lagged C2 with the STDP window".
  Idea 1 data from the same pass: C2 (10 ms bins, z-scored, upper triangle) per 1/6 of the clip (~5 s).

  python inpair12.py check      exactness: input spikes vs Network.run, F (matrix) vs an event loop, on 2 clips
  python inpair12.py build      -> runs/inpair.npz
  python inpair12.py score      -> results/inpair12.json
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json
import multiprocessing as mp
import sys
import time

import numpy as np
from numba import njit

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from snnfp import extract as X, variants as V   # noqa: E402
from step0_lags import EXC, VERSION   # noqa: E402
import c0_control as C0   # noqa: E402

CACHE = os.path.join(HERE, "cache_j6x8000_mel20", "zca20")
IN_GAIN = json.load(open(os.path.join(HERE, "results", "in_gain_cache_j6x8000_mel20.json")))["in_gain"]
NPZ = os.path.join(HERE, "runs", "inpair.npz")
OUT = os.path.join(HERE, "results", "inpair12.json")
TAUS = (10, 20, 40)
APRE, APOST = 0.004, -0.0048
SB_AP, SB_AM, SB_TAU = 0.01, -0.012, 20
N_SEG = 6
IU = np.triu_indices(80, 1)
OFF = ~np.eye(80, dtype=bool)
_W = {}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def _init(cal):
    _W["ex"] = X.Extractor(dict(V.get(VERSION), in_gain=IN_GAIN), cal, EXC, frame_ms=C0.BIN_MS)


@njit(cache=True)
def input_spikes(I, dm, da, kc, beta, vth, refrac):
    """The SNN's input LIF (network._segment, use_rast False), one pass from rest -> S (N, T) uint8."""
    N, T = I.shape
    v = np.zeros(N); a = np.zeros(N); last = np.full(N, -10 ** 9, np.int64)
    S = np.zeros((N, T), np.uint8)
    for t in range(T):
        for i in range(N):
            vi = v[i]
            v[i] = vi + dm * (-vi - a[i]) + kc * I[i, t]
            a[i] -= da * a[i]
        for i in range(N):
            if v[i] > vth and (t - last[i]) >= refrac:
                S[i, t] = 1
        for i in range(N):
            if S[i, t]:
                v[i] = 0.0
                a[i] += beta
                last[i] = t
    return S


@njit(cache=True)
def trace(S, tau):
    """x(t) = sum_{t' < t} exp(-(t - t') / tau) s(t') (decay, read, then add this step's spikes)."""
    N, T = S.shape
    d = np.exp(-1.0 / tau)
    x = np.zeros((N, T), np.float32)
    c = np.zeros(N)
    for t in range(T):
        for i in range(N):
            c[i] *= d
            x[i, t] = c[i]
            c[i] += S[i, t]
    return x


@njit(cache=True)
def f_event(S, tau):
    """event loop reference for F_AB = sum_t x_A(t) s_B(t)."""
    N, T = S.shape
    d = np.exp(-1.0 / tau)
    c = np.zeros(N)
    F = np.zeros((N, N))
    for t in range(T):
        for i in range(N):
            c[i] *= d
        for b in range(N):
            if S[b, t]:
                for a in range(N):
                    F[a, b] += c[a]
        for i in range(N):
            c[i] += S[i, t]
    return F


@njit(cache=True)
def soft_bound(S, tau, ap, am, n_pass, snap_dt):
    """PSB: w_AB (A pre, B post) in [0, 1] from 0.5; pass-2 snapshot mean every snap_dt steps."""
    N, T = S.shape
    d = np.exp(-1.0 / tau)
    w = np.full((N, N), 0.5)
    acc = np.zeros((N, N)); n = 0
    for e in range(n_pass):
        c = np.zeros(N)
        for t in range(T):
            for i in range(N):
                c[i] *= d
            for b in range(N):
                if S[b, t]:
                    for a in range(N):
                        if a != b:
                            w[a, b] += ap * c[a] * (1.0 - w[a, b])      # B (post) fires: A's trace potentiates A->B
                            w[b, a] += am * c[a] * w[b, a]              # B (pre) fires: A's (post) trace depresses B->A
            for i in range(N):
                c[i] += S[i, t]
            if e == n_pass - 1 and t % snap_dt == 0:
                acc += w
                n += 1
    return acc / max(n, 1)


def features(S):
    T = S.shape[1]
    Sf = S.astype(np.float32)
    mu = Sf.mean(1, keepdims=True)
    sd = Sf.std(1, keepdims=True)
    Z = np.where(sd > 0, (Sf - mu) / np.maximum(sd, 1e-12), 0.0).astype(np.float32)
    out = {}
    for tau in TAUS:
        out[f"F{tau}"] = ((trace(S, tau) @ Sf.T) / (T / 1000.0))[OFF].astype(np.float32)
        xz = trace(Z, tau)
        out[f"K{tau}"] = ((xz @ Z.T) / T)[OFF].astype(np.float32)
    out["SB"] = soft_bound(S, SB_TAU, SB_AP, SB_AM, 2, 100)[OFF].astype(np.float32)
    seg, nb = [], T // C0.BIN_MS
    xb = S[:, :nb * C0.BIN_MS].reshape(80, nb, C0.BIN_MS).sum(2).astype(np.float64)
    for k in range(N_SEG):                       # 6 equal segments (clips are 27-30 s)
        seg.append(C0.c0_matrix(xb[:, k * nb // N_SEG:(k + 1) * nb // N_SEG])[IU].astype(np.float16))
    out["SEG"] = np.stack(seg)
    return out


def spikes_for(e):
    ex = _W["ex"]
    P = ex.net.P
    s = X.label_seed(e["label"])
    I = np.ascontiguousarray(ex.current(np.load(os.path.join(CACHE, f"{e['idx']:06d}.npy")), s), np.float32)
    S = input_spikes(I, 1.0 / P.tau_m, 1.0 / P.tau_a, 1.0 / P.tau_current, P.beta, P.v_th_in, int(P.refrac))
    return S, I, s


def _one(e):
    if not os.path.exists(os.path.join(CACHE, f"{e['idx']:06d}.npy")):
        return e["idx"], None
    S, _, _ = spikes_for(e)
    return e["idx"], features(S)


def check(entries, cal):
    _init(cal)
    ex = _W["ex"]
    ok = True
    for e in entries[:2]:
        S, I, s = spikes_for(e)
        r = ex.net.run(I, s, frame_ms=C0.BIN_MS, plastic=False, n_epochs=1)
        a = np.array_equal(S.sum(1), r["in_counts"])
        nb = r["in_frames"].shape[1]
        Sp = np.zeros((80, nb * C0.BIN_MS), np.int64); Sp[:, :S.shape[1]] = S
        b = np.array_equal(Sp.reshape(80, nb, C0.BIN_MS).sum(2), r["in_frames"])
        F = trace(S, 20) @ S.astype(np.float32).T
        Fe = f_event(S, 20)
        rel = float(np.abs(F - Fe).max() / np.abs(Fe).max())
        log(f"[check] clip {e['idx']}: T {S.shape[1]} spikes {int(S.sum())} counts equal {a} frames equal {b} "
            f"F matrix vs event rel diff {rel:.2e}")
        ok &= a and b and rel < 1e-5
    t0 = time.time(); f = features(S); log(f"[check] features one clip {time.time() - t0:.2f}s; "
                                            f"SB mean {f['SB'].mean():.3f} sd {f['SB'].std():.3f} "
                                            f"min {f['SB'].min():.3f} max {f['SB'].max():.3f}; SEG {f['SEG'].shape}")
    log(f"[check] {'PASS' if ok else 'FAIL'}")
    return ok


def build(entries, cal):
    _init(cal)
    _one(entries[0])
    res, t0 = {}, time.time()
    with mp.get_context("fork").Pool(os.cpu_count() or 2, _init, (cal,)) as pool:
        for n, (i, r) in enumerate(pool.imap_unordered(_one, entries, 4), 1):
            if r is not None:
                res[i] = r
            if n % 500 == 0 or n == len(entries):
                log(f"[build] {n}/{len(entries)} clips {time.time() - t0:.0f}s")
    keep = sorted(res)
    np.savez(NPZ, idx=np.array(keep), **{k: np.stack([res[i][k] for i in keep]) for k in res[keep[0]]})


def score():
    import evaluate as EV
    f = np.load(os.path.join(HERE, "runs", "c0_M20.npz"))
    g = np.load(os.path.join(HERE, "runs", "lag_M20.npz"))
    p = np.load(NPZ)
    z0, WJ = C0.trio_weights(["H48_s0", "H48_s1", "H48_s2"])
    assert np.array_equal(f["idx"], p["idx"]) and np.array_equal(f["idx"], z0["idx"]) and np.array_equal(f["idx"], g["idx"])
    d = dict(IA=EV._norm_act(f["in_counts"].astype(np.float32)), C0all=f["C0all"], L1=g["L1"].astype(np.float32), WJ=WJ,
             pid=z0["person_ids"].astype(str), sid=z0["session_ids"].astype(str),
             split=z0["split"].astype(str), aug=z0["aug"].astype(bool))
    M = np.zeros((80, 80), np.float32)

    def full(v):                       # (n, 6320) off-diagonal -> (n, 80, 80)
        out = np.zeros((len(v), 80, 80), np.float32); out[:, OFF] = v; return out
    for tau in TAUS:
        F = full(p[f"F{tau}"])
        W = APRE * F + APOST * F.transpose(0, 2, 1)
        d[f"P{tau}"] = W[:, OFF]
        d[f"PS{tau}"] = (W + W.transpose(0, 2, 1))[:, IU[0], IU[1]]
        d[f"PA{tau}"] = (W - W.transpose(0, 2, 1))[:, IU[0], IU[1]]
        d[f"K{tau}"] = p[f"K{tau}"]
    d["SB"] = p["SB"]
    for k in list(d):
        if k not in ("pid", "sid", "split", "aug", "IA"):
            EV.PCA_DIMS[k] = 200
    sets = dict(c0all=("IA", "C0all"), c0_lag1=("IA", "C0all", "L1"))
    for tau in TAUS:
        sets.update({f"P{tau}": (f"P{tau}",), f"P{tau}_rates": (f"P{tau}", "IA"), f"K{tau}_rates": (f"K{tau}", "IA")})
    sets.update(PS20_rates=("PS20", "IA"), PA20_rates=("PA20", "IA"), SB=("SB",), SB_rates=("SB", "IA"))
    tr = (d["split"] == "train") & ~d["aug"]
    te = (d["split"] == "test") & ~d["aug"]
    out = dict(dims={}, lda={}, mlp={})

    def run(name, blk):
        out["dims"][name] = int(sum(d[b].shape[1] for b in blk))
        E = EV.LDAReader().fit(d, blk, tr).embed(d, te)
        e, sd = EV.eer_with_floor(E, d["pid"][te], d["sid"][te])
        v = [EV.mlp_eer(d, blk, s) for s in (1, 2, 3)]
        out["lda"][name] = dict(eer=e, sd=sd)
        out["mlp"][name] = dict(eer=float(np.mean(v)), sd=float(np.std(v, ddof=1)), seeds=v)
        log(f"[score] {name:14s} dims {out['dims'][name]:6d} lda {e:.4f} (±{sd:.4f})  mlp {np.mean(v):.4f} ± "
            f"{np.std(v, ddof=1):.4f} {np.round(v, 4).tolist()}")
        json.dump(out, open(OUT, "w"), indent=1)
    for name, blk in sets.items():
        run(name, blk)
    cand = [k for k in out["mlp"] if k.startswith(("P", "SB"))]
    best = min(cand, key=lambda k: out["lda"][k]["eer"] + out["mlp"][k]["eer"])
    out["best"] = best
    log(f"[score] best STDP-pair set (lda + mlp): {best}")
    run("best_c0all", sets[best] + ("C0all",) if "IA" in sets[best] else sets[best] + ("IA", "C0all"))
    run("best_trioH48", sets[best] + ("WJ",))


def score_norm():
    """phase H2: the raw weights are rate-dominated (F_AB grows with rate_A x rate_B). Rescale with the two input rates
    only (what a synapse can track locally; counts n_A, n_B per pass, T steps):
      N1  F_AB / sqrt(n_A n_B)                                   (rate-normalised)
      N2  (F_AB - E_AB) / sqrt(n_A n_B),  E_AB = n_B n_A / T * d / (1 - d)   (minus the chance level, d = exp(-1/tau))
    then W = apre N + apost N^T, as the raw rule. Sets with input rates (C2 has them)."""
    import evaluate as EV
    f = np.load(os.path.join(HERE, "runs", "c0_M20.npz"))
    p = np.load(NPZ)
    z0, _ = C0.trio_weights(["H48_s0", "H48_s1", "H48_s2"])
    assert np.array_equal(f["idx"], p["idx"]) and np.array_equal(f["idx"], z0["idx"])
    n = f["in_counts"].astype(np.float64)                      # (clips, 80) spikes in one pass
    d = dict(IA=EV._norm_act(f["in_counts"].astype(np.float32)), C0all=f["C0all"],
             pid=z0["person_ids"].astype(str), sid=z0["session_ids"].astype(str),
             split=z0["split"].astype(str), aug=z0["aug"].astype(bool))
    Tms = np.load(os.path.join(HERE, "runs", "wta_H48_s0.npz"))["T"].astype(np.float64)   # clip length (steps)
    sq = np.sqrt(n[:, :, None] * n[:, None, :]) + 1e-9
    sets = {}
    for tau in TAUS:
        F = np.zeros((len(n), 80, 80)); F[:, OFF] = p[f"F{tau}"] * (Tms[:, None] / 1000.0)   # back to per pass
        dd = np.exp(-1.0 / tau)
        E = n[:, :, None] * n[:, None, :] / Tms[:, None, None] * dd / (1 - dd)
        for nm, N in (("N1", F / sq), ("N2", (F - E) / sq)):
            W = APRE * N + APOST * N.transpose(0, 2, 1)
            d[f"{nm}_{tau}"] = W[:, OFF].astype(np.float32)
            d[f"{nm}S_{tau}"] = (W + W.transpose(0, 2, 1))[:, IU[0], IU[1]].astype(np.float32)
            EV.PCA_DIMS[f"{nm}_{tau}"] = EV.PCA_DIMS[f"{nm}S_{tau}"] = 200
            sets[f"{nm}_{tau}_rates"] = (f"{nm}_{tau}", "IA")
        sets[f"N2S_{tau}_rates"] = (f"N2S_{tau}", "IA")
    EV.PCA_DIMS["C0all"] = 200
    tr = (d["split"] == "train") & ~d["aug"]
    te = (d["split"] == "test") & ~d["aug"]
    out = dict(dims={}, lda={}, mlp={})
    path = os.path.join(HERE, "results", "inpair12_norm.json")
    for name, blk in sets.items():
        out["dims"][name] = int(sum(d[b].shape[1] for b in blk))
        Em = EV.LDAReader().fit(d, blk, tr).embed(d, te)
        e, sd = EV.eer_with_floor(Em, d["pid"][te], d["sid"][te])
        v = [EV.mlp_eer(d, blk, s) for s in (1, 2, 3)]
        out["lda"][name] = dict(eer=e, sd=sd)
        out["mlp"][name] = dict(eer=float(np.mean(v)), sd=float(np.std(v, ddof=1)), seeds=v)
        log(f"[norm] {name:14s} dims {out['dims'][name]:6d} lda {e:.4f} (±{sd:.4f})  mlp {np.mean(v):.4f} ± "
            f"{np.std(v, ddof=1):.4f} {np.round(v, 4).tolist()}")
        json.dump(out, open(path, "w"), indent=1)


def main():
    from screen import split, zca_cal
    cmd = sys.argv[1]
    if cmd == "score":
        return score()
    if cmd == "norm":
        return score_norm()
    entries = split()
    cal = zca_cal(entries, None, os.path.dirname(CACHE))
    if cmd == "check":
        sys.exit(0 if check(entries, cal) else 1)
    build(entries, cal)


if __name__ == "__main__":
    main()

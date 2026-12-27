"""online13.py — lab_13: the lab_12 offline fix as one online, local pair rule.

lab_12 (inpair12.py score_norm) matched C2 with an OFFLINE rescale of the input->input pair STDP counts:
    F_AB = sum_t x_A(t) s_B(t)        (x = trace of strictly earlier spikes, time constant tau)
    E_AB = n_A n_B / T * d / (1 - d)  (the chance level, d = exp(-1/tau))
    N2_AB = (F_AB - E_AB) / sqrt(n_A n_B),   readout N2S = (N2 + N2^T) upper triangle   (+ the 80 input rates)
Here the synapse does it while learning. Each input neuron keeps two local averages: m_A, its own mean trace, and
r_A, its own spike rate. On every spike of B, for every A != B:
    w_AB += (x_A - m_A) / sqrt(max(r_A, rmin) max(r_B, rmin))
"subtract chance" = subtract the neuron's mean trace (sum over B's spikes of m_A = E_AB, in expectation),
"divide by activity" = the rate scale. Readout = symmetric part (w + w^T), upper triangle, per learning step.

Statistics modes (STATS):
  0 oracle  m, r = the clip's exact values (n/T): must reproduce the offline N2S exactly (check)
  1 p1      pass 1 only measures m, r (running means from the clip start); pass 2 learns with them frozen
  2 ema     both passes learn; m, r are running averages with time constant tau_bar (fully online)
Options: scale=0 drops the rate division (centring only); decay = weight forgetting time constant (steps, 0 = none),
snap = readout is the mean of w every 100 ms of pass 2 (the S protocol) instead of the end value.

Inputs are the SNN's own input spikes (inpair12.input_spikes, exact vs Network.run in lab_12), 2 identical passes.
Controls from the same spikes: C2 (10 ms bins, z-scored, upper triangle), lag-1 C2 (L1, 80x80), input counts.

  python online13.py check     2 clips: oracle == offline N2S, p1 ~ offline, timing
  python online13.py build     -> runs/online13.npz
  python online13.py score     -> results/online13.json  (lda + PCA-front mlp, 3 seeds; pass rule vs C2)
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
import inpair12 as IP   # noqa: E402
import c0_control as C0   # noqa: E402

NPZ = os.path.join(HERE, "runs", "online13.npz")
OUT = os.path.join(HERE, "results", "online13.json")
IU = IP.IU
OFF = IP.OFF
RMIN = 0.001          # 1 spike/s floor on the rate estimate (ema start)
SEC = 1000            # steps per second (1 ms)

# arm name -> (tau ms, stats, tau_bar steps, scale, decay steps, snap)
ARMS = {
    "O20":     (20, 0, 0, 1, 0, 0),
    "P1_10":   (10, 1, 0, 1, 0, 0),
    "P1_20":   (20, 1, 0, 1, 0, 0),
    "P1_40":   (40, 1, 0, 1, 0, 0),
    "C1_20":   (20, 1, 0, 0, 0, 0),
    "E1s_20":  (20, 2, 1 * SEC, 1, 0, 0),
    "E5s_20":  (20, 2, 5 * SEC, 1, 0, 0),
    "E30s_20": (20, 2, 30 * SEC, 1, 0, 0),
    "D10s_20": (20, 1, 0, 1, 10 * SEC, 1),
}
REF_TAUS = (10, 20, 40)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


@njit(cache=True)
def online(S, tau, stats, tau_bar, scale, decay, snap, rmin):
    N, T = S.shape
    d = np.exp(-1.0 / tau)
    n = np.zeros(N)
    for i in range(N):
        for t in range(T):
            n[i] += S[i, t]
    m = np.zeros(N); r = np.zeros(N)
    if stats == 0:
        for i in range(N):
            r[i] = n[i] / T
            m[i] = r[i] * d / (1.0 - d)
    msum = np.zeros(N)
    w = np.zeros((N, N)); acc = np.zeros((N, N)); na = 0; nlearn = 0
    keep = 1.0 - 1.0 / decay if decay > 0 else 1.0
    for e in range(2):
        learn = not (stats == 1 and e == 0)
        if stats == 1 and e == 1:
            for i in range(N):
                m[i] = msum[i] / T
                r[i] = n[i] / T
        if learn:
            nlearn += 1
        c = np.zeros(N)
        for t in range(T):
            for i in range(N):
                c[i] *= d
            if stats == 1 and e == 0:
                for i in range(N):
                    msum[i] += c[i]
            elif stats == 2:
                for i in range(N):
                    m[i] += (c[i] - m[i]) / tau_bar
                    r[i] += (S[i, t] - r[i]) / tau_bar
            if learn:
                if decay > 0:
                    for a in range(N):
                        for b in range(N):
                            w[a, b] *= keep
                for b in range(N):
                    if S[b, t]:
                        rb = max(r[b], rmin)
                        for a in range(N):
                            if a != b:
                                if scale:
                                    w[a, b] += (c[a] - m[a]) / np.sqrt(max(r[a], rmin) * rb)
                                else:
                                    w[a, b] += c[a] - m[a]
            for i in range(N):
                c[i] += S[i, t]
            if snap and e == 1 and t % 100 == 0:
                acc += w
                na += 1
    if snap:
        return acc / max(na, 1)
    return w / (T * max(nlearn, 1))


def offline_n2(S, tau):
    """lab_12's N2 (F - E) / sqrt(n_A n_B) for one clip, one pass (80, 80)."""
    T = S.shape[1]
    n = S.sum(1).astype(np.float64)
    F = (IP.trace(S, tau).astype(np.float64) @ S.astype(np.float64).T)
    dd = np.exp(-1.0 / tau)
    E = n[:, None] * n[None, :] / T * dd / (1 - dd)
    return (F - E) / (np.sqrt(n[:, None] * n[None, :]) + 1e-9)


def sym(W):
    return (W + W.T)[IU]


def features(S):
    out = {"in_counts": S.sum(1).astype(np.int32), "T": np.int32(S.shape[1])}
    nb = S.shape[1] // C0.BIN_MS
    xb = S[:, :nb * C0.BIN_MS].reshape(80, nb, C0.BIN_MS).sum(2).astype(np.float64)
    z = xb - xb.mean(1, keepdims=True)
    sd = z.std(1, keepdims=True)
    z = np.where(sd > 0, z / np.maximum(sd, 1e-12), 0.0)
    out["C0all"] = ((z @ z.T) / nb)[IU].astype(np.float32)
    out["L1"] = ((z[:, :-1] @ z[:, 1:].T) / (nb - 1)).ravel().astype(np.float32)
    for tau in REF_TAUS:
        out[f"REF{tau}"] = sym(offline_n2(S, tau)).astype(np.float32)
    for name, (tau, st, tb, sc, dc, sn) in ARMS.items():
        out[name] = sym(online(S, float(tau), st, float(max(tb, 1)), sc, float(dc), sn, RMIN)).astype(np.float32)
    return out


def _one(e):
    if not os.path.exists(os.path.join(IP.CACHE, f"{e['idx']:06d}.npy")):
        return e["idx"], None
    S, _, _ = IP.spikes_for(e)
    return e["idx"], features(S)


def check(entries, cal):
    IP._init(cal)
    ok = True
    for e in entries[:2]:
        S, I, s = IP.spikes_for(e)
        t0 = time.time()
        f = features(S)
        dt = time.time() - t0
        ref = f["REF20"].astype(np.float64)
        ro = float(np.abs(f["O20"] - ref).max() / np.abs(ref).max())
        cp = float(np.corrcoef(f["P1_20"], ref)[0, 1])
        ce = {k: round(float(np.corrcoef(f[k], ref)[0, 1]), 4) for k in ("C1_20", "E1s_20", "E5s_20", "E30s_20", "D10s_20")}
        log(f"[check] clip {e['idx']}: T {S.shape[1]} spikes {int(S.sum())}  oracle vs offline rel diff {ro:.2e}  "
            f"p1 corr {cp:.5f}  others corr {ce}  features {dt:.2f}s")
        ok &= ro < 1e-4 and cp > 0.999
    log(f"[check] {'PASS' if ok else 'FAIL'}")
    return ok


def build(entries, cal):
    IP._init(cal)
    _one(entries[0])
    res, t0 = {}, time.time()
    with mp.get_context("fork").Pool(os.cpu_count() or 2, IP._init, (cal,)) as pool:
        for n, (i, r) in enumerate(pool.imap_unordered(_one, entries, 4), 1):
            if r is not None:
                res[i] = r
            if n % 500 == 0 or n == len(entries):
                log(f"[build] {n}/{len(entries)} clips {time.time() - t0:.0f}s")
    keep = sorted(res)
    np.savez(NPZ, idx=np.array(keep), **{k: np.stack([res[i][k] for i in keep]) for k in res[keep[0]]})


def labels(idx):
    from screen import split
    by = {e["idx"]: e for e in split()}
    es = [by[int(i)] for i in idx]
    return dict(pid=np.array([e["person_id"] for e in es]), sid=np.array([e["session_id"] for e in es]),
                split=np.array([e["split"] for e in es]), aug=np.array([e["aug"] is not None for e in es]))


def score(only=None):
    import evaluate as EV
    p = np.load(NPZ)
    d = dict(IA=EV._norm_act(p["in_counts"].astype(np.float32)), **labels(p["idx"]))
    blocks = ["C0all", "L1"] + [f"REF{t}" for t in REF_TAUS] + list(ARMS)
    for k in blocks:
        d[k] = p[k]
        EV.PCA_DIMS[k] = 200
    sets = {"c2": ("IA", "C0all"), "c2_lag1": ("IA", "C0all", "L1")}
    sets.update({k: (k, "IA") for k in blocks[2:]})
    if only:
        sets = {k: v for k, v in sets.items() if k in only or k in ("c2", "c2_lag1")}
    tr = (d["split"] == "train") & ~d["aug"]
    te = (d["split"] == "test") & ~d["aug"]
    allm = np.ones(len(d["pid"]), bool)
    out = json.load(open(OUT)) if os.path.exists(OUT) else dict(dims={}, lda={}, mlp={})
    for name, blk in sets.items():
        rd = EV.LDAReader().fit(d, blk, tr)
        e, sd = EV.eer_with_floor(rd.embed(d, te), d["pid"][te], d["sid"][te])
        dz = dict(Z=rd._pca(d, allm).astype(np.float32), pid=d["pid"], sid=d["sid"], split=d["split"], aug=d["aug"])
        v = [EV.mlp_eer(dz, ("Z",), s) for s in (1, 2, 3)]
        out["dims"][name] = int(dz["Z"].shape[1])
        out["lda"][name] = dict(eer=e, sd=sd)
        out["mlp"][name] = dict(eer=float(np.mean(v)), sd=float(np.std(v, ddof=1)), seeds=v)
        log(f"[score] {name:10s} reader dims {out['dims'][name]:4d} lda {e:.4f} (±{sd:.4f})  mlp {np.mean(v):.4f} ± "
            f"{np.std(v, ddof=1):.4f} {np.round(v, 4).tolist()}")
        json.dump(out, open(OUT, "w"), indent=1)
    c = (out["lda"]["c2"]["eer"], out["mlp"]["c2"]["eer"])
    for name in out["lda"]:
        if name in ("c2", "c2_lag1"):
            continue
        a = (out["lda"][name]["eer"], out["mlp"][name]["eer"])
        verdict = "WIN" if a[0] < c[0] and a[1] < c[1] else "MATCH" if max(a[0] - c[0], a[1] - c[1]) <= 0.003 else "no"
        out.setdefault("verdict", {})[name] = verdict
        log(f"[rule] {name:10s} lda {a[0]:.4f} mlp {a[1]:.4f}  vs C2 {c[0]:.4f}/{c[1]:.4f}  -> {verdict}")
    json.dump(out, open(OUT, "w"), indent=1)


def main():
    from screen import split, zca_cal
    cmd = sys.argv[1]
    if cmd == "score":
        return score(sys.argv[2:] or None)
    entries = split()
    cal = zca_cal(entries, None, os.path.dirname(IP.CACHE))
    if cmd == "check":
        sys.exit(0 if check(entries, cal) else 1)
    build(entries, cal)


if __name__ == "__main__":
    main()

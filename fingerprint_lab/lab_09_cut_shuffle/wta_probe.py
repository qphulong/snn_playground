"""wta_probe.py — lab_03 experiment 4, design probe for the fully connected soft-WTA layer (fullwta.py).

For each config (n_hidden, inh, hidden-rate target): calibrate exc_scale to the target on the 8
screen calibration clips (as the screen), then run a probe set of clean test clips
(12 speakers x 2 sessions x 2 clips) with the real schedule and measure:
  rate      hidden Hz per neuron: mean / min / max, silent (< 0.5 Hz) fraction
  winners   in 10 ms bins with any hidden spike: mean number of distinct hidden neurons active
  spec      within a clip, mean cosine between different hidden neurons' weight vectors (80 inputs)
            (1 = all neurons learn the same thing, lower = specialised)
  align     clips of DIFFERENT speakers: mean cos(w_k^a, w_k^b) - mean cos(w_k^a, w_j^b), j != k
            (0 = neuron k means nothing shared across clips); match = fraction of k whose best
            match in the other clip is k itself
  start     mean cos(w_k, start_k): how much of the shared start survives

  python wta_probe.py "40,0" "40,0.5,10,tau_vth=2000,vth_jump=0.05" ...
        # n_hidden,inh[,target_hz[,param=value...]] -> results/wta_probe.json (appended)
  Metrics other than rate use active neurons only (>= 1 Hz; silent neurons keep their start).
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json
import math
import multiprocessing as mp
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from snnfp import extract as X, variants as V   # noqa: E402
from snnfp.fullwta import FullWTANetwork, make_full_params   # noqa: E402
from step0_lags import IN_GAIN, VERSION   # noqa: E402

OUT = os.path.join(HERE, "results", "wta_probe.json")
CACHE = os.path.join(HERE, "cache", "zca20")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def probe_sets(entries, n_spk=12, seed=0):
    rng = np.random.default_rng(seed)
    te = [e for e in entries if e["split"] == "test" and not e["aug"]]
    by = {}
    for e in te:
        by.setdefault(e["person_id"], {}).setdefault(e["session_id"], []).append(e)
    spk = [p for p in sorted(by) if len(by[p]) >= 2 and all(len(v) >= 2 for v in by[p].values())]
    out = []
    for p in rng.choice(spk, n_spk, replace=False):
        for s in sorted(by[p])[:2]:
            out += by[p][s][:2]
    cal = [e for e in entries if e["split"] == "train" and not e["aug"]][:8]
    return out, cal


def currents(ex, ents):
    return [(ex.current(np.load(os.path.join(CACHE, f"{e['idx']:06d}.npy")), X.label_seed(e["label"])),
             X.label_seed(e["label"])) for e in ents]


_W0 = {}


def net_for(H, inh, exc, **over):
    over = dict(over)
    init = over.pop("init", "rand")
    alpha = float(over.pop("alpha", 0.0))
    return FullWTANetwork(make_full_params(n_hidden=H, inh=inh, exc_scale=exc, **over), w0=_W0.get(init),
                          fixed=_W0.get("fixed") if alpha > 0 else None, alpha=alpha)


def sparse_start(H, n_in=80, k=8, seed=0):
    """each hidden neuron: k random inputs at 1, the rest at 0.05 (fixed seed: shared by all clips)."""
    rng = np.random.RandomState(seed)
    w = np.full((n_in, H), 0.05)
    for j in range(H):
        w[rng.choice(n_in, k, replace=False), j] = 1.0
    return w.ravel()


def pretrained_start(H, inh, exc, cur, over):
    """the same network's STDP over training clips played back to back (one pass): final weights."""
    net = net_for(H, inh, exc, **{k: v for k, v in over.items() if k != "init"})
    I = np.concatenate([c for c, _ in cur], 1)
    return net.run(I, 4242, n_epochs=1)["w_last"]


def calibrate(H, inh, cur, target, lo=0.05, hi=64.0, iters=9, **over):
    def rate(k):
        net = net_for(H, inh, k, **over)
        return float(np.mean([(lambda r: r["hid_counts"].mean() * 1000.0 / r["T"])(net.run(I, s)) for I, s in cur]))
    r_lo, r_hi = rate(lo), rate(hi)
    if not r_lo < target < r_hi:
        k = lo if target <= r_lo else hi
        return k, (r_lo if k == lo else r_hi)
    for _ in range(iters):
        mid = math.sqrt(lo * hi)
        lo, hi = (mid, hi) if rate(mid) < target else (lo, mid)
    k = math.sqrt(lo * hi)
    return k, rate(k)


def cos_cols(A, B):
    A = A / np.linalg.norm(A, axis=0, keepdims=True).clip(1e-12)
    B = B / np.linalg.norm(B, axis=0, keepdims=True).clip(1e-12)
    return A.T @ B


def metrics(net, runs, ents):
    H = net.P.n_hidden
    W = [net.dense(r["w"]) for r in runs]
    act = [r["hid_counts"] * 1000.0 / r["T"] >= 1.0 for r in runs]
    W0 = net.dense(net.g.w_init)
    hz = np.stack([r["hid_counts"] * 1000.0 / r["T"] for r in runs])
    win = []
    for r in runs:
        f = r["hid_frames"] > 0
        a = f.sum(0)
        win.append(a[a > 0].mean() if (a > 0).any() else 0.0)
    off = ~np.eye(H, dtype=bool)
    spec = float(np.mean([cos_cols(w, w)[off & np.outer(m, m)].mean() for w, m in zip(W, act)]))
    spread = float(np.mean([(np.linalg.norm(w[:, m] - w[:, m].mean(1, keepdims=True), axis=0)
                             / np.linalg.norm(w[:, m].mean(1))).mean() for w, m in zip(W, act)]))
    pid = np.array([e["person_id"] for e in ents])
    same, other, match = [], [], []
    for a in range(len(W)):
        for b in range(a + 1, len(W)):
            if pid[a] == pid[b]:
                continue
            m = act[a] & act[b]
            if m.sum() < 2:
                continue
            C = cos_cols(W[a][:, m], W[b][:, m])
            o = ~np.eye(int(m.sum()), dtype=bool)
            same.append(np.diag(C).mean())
            other.append(C[o].mean())
            match.append((C.argmax(1) == np.arange(int(m.sum()))).mean())
    # set readout: each clip's neurons matched one-to-one to the shared start (Hungarian on cosine)
    from scipy.optimize import linear_sum_assignment
    Wm = [w[:, linear_sum_assignment(-cos_cols(W0, w))[1]] for w in W]
    sm, om = [], []
    for a in range(len(Wm)):
        for b in range(a + 1, len(Wm)):
            if pid[a] != pid[b]:
                C = cos_cols(Wm[a], Wm[b])
                sm.append(np.diag(C).mean())
                om.append(C[off].mean())
    return dict(align_matched=float(np.mean(sm) - np.mean(om)), hz_mean=float(hz.mean()), hz_min=float(hz.min(1).mean()), hz_max=float(hz.max(1).mean()),
                silent=float((hz < 0.5).mean()), winners_per_10ms=float(np.mean(win)), spec=spec, spread=spread,
                align=float(np.mean(same) - np.mean(other)), align_same=float(np.mean(same)),
                match=float(np.mean(match)),
                start=float(np.mean([np.diag(cos_cols(w, W0)).mean() for w in W])))


def one(cfg):
    H, inh, target, over = cfg
    from screen import split, zca_cal
    entries = split()
    ents, cal_ents = probe_sets(entries)
    ex = X.Extractor(dict(V.get(VERSION), in_gain=IN_GAIN), zca_cal(entries))
    t0 = time.time()
    init = over.get("init", "rand")
    if init == "sparse":
        _W0["sparse"] = sparse_start(H)
    if init.startswith("pre"):        # pre<N>: STDP-learned start from N training clips
        n = int(init[3:])
        tr = [e for e in entries if e["split"] == "train" and not e["aug"]]
        tr = [tr[k] for k in np.random.default_rng(5).choice(len(tr), n, replace=False)]
        exc0, _ = calibrate(H, inh, currents(ex, cal_ents), target,
                            **{k: v for k, v in over.items() if k != "init"})
        _W0[init] = pretrained_start(H, inh, exc0, currents(ex, tr), over)
    exc, hz = calibrate(H, inh, currents(ex, cal_ents), target, **over)
    net = net_for(H, inh, exc, **over)
    cur = currents(ex, ents)
    runs = [net.run(I, s, frame_ms=10) for I, s in cur]
    m = dict(H=H, inh=inh, target=target, over=over, exc_scale=exc, cal_hz=hz, **metrics(net, runs, ents),
             sec=time.time() - t0)
    log(f"[probe] H={H} inh={inh} target={target}: " + " ".join(
        f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}" for k, v in m.items()))
    return m


def main():
    cfgs = []
    for a in sys.argv[1:]:
        p = a.split(",")
        over = {k: (v if k == "init" else float(v)) for k, v in (kv.split("=") for kv in p[3:])}
        cfgs.append((int(p[0]), float(p[1]), float(p[2]) if len(p) > 2 else 20.0, over))
    with mp.get_context("fork").Pool(min(len(cfgs), os.cpu_count() or 2)) as pool:
        res = pool.map(one, cfgs, 1)
    old = json.load(open(OUT)) if os.path.exists(OUT) else []
    json.dump(old + res, open(OUT, "w"), indent=1)


if __name__ == "__main__":
    main()

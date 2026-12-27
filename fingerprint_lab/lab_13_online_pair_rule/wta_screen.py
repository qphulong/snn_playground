"""wta_screen.py — lab_03 experiment 4: the fully connected soft-WTA layer (snnfp/fullwta.py) on the
screen (6000 clips, same split / cache / input layer / readers as lab_02's screen).

Config from the design probe (wta_probe.py): n_hidden, inh, hidden-rate target, extra network
params, shared start. Start "pre<N>": the same network's STDP over N training clips played back to
back (one pass), used as the start of every clip. Per clip: the real schedule (converge + snapmean).

Readout. With full connectivity and all-to-all inhibition the hidden neurons are interchangeable,
so the fingerprint is a SET of 80-input weight vectors. It is put in a fixed order by matching each
clip's neurons one-to-one to the shared start (Hungarian on cosine); hidden counts get the same order.

Feature sets (lab_02 screen names): weights = W (matched), weights_raw = W unmatched,
input = input rates, rates = input + hidden rates, full = W + input + hidden rates.
Yardstick (agreed 2026-10-30): weights must beat input by a clear margin (>= 0.01 mlp EER).
B_hz20_in20 screen (lab_02 results/eval_B_hz20_in20.json): mlp weights 0.2343, input 0.2366,
full 0.2342; lda weights 0.3316, input 0.2952. Also the distance table on clean test clips
(experiment 2: weights sess 0.518 / spk 0.851).

  python wta_screen.py NAME H INH TARGET [param=value ...] [init=preN] [alpha=a] [lr=x]
      alpha: share of the excitatory budget in fixed synapses = the start (fullwta.py);
      init: preN (STDP over N training clips) | rand | randfix | sparse | bump | diag<sigma> | pdiag<sigma> | mix<k1>_<k2> (data-free starts);
      lr: scales every excitatory STDP amplitude;
      k, weak: with init=sparse, strong inputs per neuron (8) and weak level (0.05)
      -> runs/wta_<NAME>.npz, results/wta_screen_<NAME>.json

lab_06 options:
      ms=<n>       clip length: every clip (and the calibration clips) cut to its first n ms
      cache=<dir>  feature cache other than cache/zca20 (e.g. cache_8s/zca20, clips up to 8 s)
      init=routes<TAG>  fixed routing from results/routes_<TAG>.npy (80 x H, 1 = strong, weak elsewhere;
                   made by make_routes.py from one held-out speaker)
      apre_inh / apost_inh / w_inh_center: hidden->hidden STDP on (start inh, upper bound w_inh_center);
                   then the snapmean of the hidden->hidden weights is read out as well: feature sets
                   lateral (L) and weights_lateral (W + L), stored as Winh in the npz
      norm_fixed=1 every excitatory column scaled to the cap at each tick (network.py)
lab_07 options:
      mode=continuous  state (membranes, thresholds, traces, clock) persists across the passes (default reset)
      dev=<f> [dev_mean=1]  anchor mode (needs alpha=1): fixed part = anchor a, plastic w = deviation in [-f a, +f a]
                   (dev_mean=1: +-f * the neuron's mean anchor); fingerprint = w; extra feature set rel = w / a
      norm_fixed=2 zero-sum around the anchor; norm_fixed=3 no normalisation (network.py)
      mu=<m>       soft-bound exponent; mu_bal=1 rescales the depression amplitudes (apost, a3post) by
                   mean(w) / mean(w^mu) over the champion's (b0) plastic weights, to keep the drift balance
      ashape=1 [dev=<f>] [dev_cap=<c>]  anchor with the champion's update shape: bounds [-f a, wmax], down-only cap c * total
                   budget on each column's deviation sum (norm_fixed=2: zero-sum instead)
      pass_order=perm3|rot|crop [crop_frac=f]  what each pass after the first plays (network.py)
      ratio=<r>    pair-term balance: apost = -r * apre (champion 1.2)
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
from content_vs_speaker import levels, show   # noqa: E402

CACHE = os.path.join(HERE, "cache", "zca20")
_W = {"cache": CACHE, "ms": 0}


def feat_of(e):
    """cached features of one clip, cut to the first _W['ms'] ms (0 = whole clip); None if missing."""
    path = os.path.join(_W["cache"], f"{e['idx']:06d}.npy")
    if not os.path.exists(path):
        return None
    f = np.load(path)
    return f[:, :_W["ms"]] if _W["ms"] else f


def currents(ex, ents):
    return [(ex.current(feat_of(e), X.label_seed(e["label"])), X.label_seed(e["label"])) for e in ents]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def _init(H, inh, exc, over, w0, cal, alpha=0.0, cache=CACHE, ms=0, in_gain=IN_GAIN):
    _W["cache"], _W["ms"] = cache, ms
    _W["net"] = WP.FullWTANetwork(WP.make_full_params(n_hidden=H, inh=inh, exc_scale=exc, **over), w0=w0,
                                  fixed=w0 if alpha > 0 else None, alpha=alpha)
    _W["ex"] = X.Extractor(dict(V.get(VERSION), in_gain=in_gain), cal)


def _one(e):
    f = feat_of(e)
    if f is None:
        return e["idx"], None
    s = X.label_seed(e["label"])
    r = _W["net"].run(_W["ex"].current(f, s), s)
    if "w_pass" in r:       # lab_08_pass_protocol: per-pass weights go straight to the memmap (row = clip idx)
        _W["wpass"][e["idx"]] = np.stack([_W["net"].dense(wp) for wp in r["w_pass"]])
    if "w_seg" in r:        # lab_12 idea 1: weights over time within the last pass (row = clip idx, raw neuron order)
        _W["wseg"][e["idx"]] = np.stack([_W["net"].dense(wp) for wp in r["w_seg"]])
    return e["idx"], (r["w"].astype(np.float32), r["in_counts"].astype(np.float32),
                      r["hid_counts"].astype(np.float32), r["T"], r["w_inh_mean"].astype(np.float32))


def main():
    import evaluate as EV
    from screen import split, zca_cal
    from scipy.optimize import linear_sum_assignment
    name, H, inh, target = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4])
    over = {k: (v if k in ("init", "cache", "mode", "pass_order") else float(v)) for k, v in (a.split("=") for a in sys.argv[5:])}
    init = over.pop("init", "rand")
    exc_fixed = over.pop("exc", None)
    cal_hi = float(over.pop("cal_hi", 64.0))   # lab_12: upper end of the exc_scale search (big H needs more than 64)     # lab_08_pass_protocol: a given exc_scale (no calibration)
    cache = os.path.join(HERE, over.pop("cache")) if "cache" in over else CACHE
    ms = int(over.pop("ms", 0))
    in_gain = float(over.pop("in_gain", IN_GAIN))     # lab_11: input-rate knob per front end (default = the cochlea's)
    _W["cache"], _W["ms"] = cache, ms
    lateral = float(over.get("apre_inh", 0.0)) != 0.0 or float(over.get("apost_inh", 0.0)) != 0.0
    alpha = over.pop("alpha", 0.0)
    lr = over.pop("lr", 1.0)
    n_strong, weak = int(over.pop("k", 8)), over.pop("weak", 0.05)
    from snnfp.network import DEFAULTS
    for k in ("apre", "apost", "a3pre", "a3post"):
        over[k] = DEFAULTS[k] * lr
    if "ratio" in over:
        over["apost"] = -over.pop("ratio") * over["apre"]
    if over.pop("mu_bal", 0) and over.get("mu", 1.0) != 1.0:
        wb = np.load(os.path.join(HERE, "runs", "wta_b0.npz"))["Wraw"].astype(np.float64).mean(0).ravel()
        fac = wb.mean() / (wb ** over["mu"]).mean()
        over["apost"] *= fac
        over["a3post"] *= fac
        log(f"[{name}] mu {over['mu']}: depression amplitudes x{fac:.4f} (balance kept)")
    for k in ("n_epochs", "snap_from", "norm_fixed", "dev_mean", "ashape", "snap_pass", "snap_seg"):
        if k in over:
            over[k] = int(over[k])
    entries = split()
    cal = zca_cal(entries, None, os.path.dirname(cache))   # lab_11: the calibration stored next to the cache
    ex = X.Extractor(dict(V.get(VERSION), in_gain=in_gain), cal)
    _, cal_ents = WP.probe_sets(entries)
    cal_cur = currents(ex, cal_ents)
    t0 = time.time()
    w0 = None
    if init.startswith("sparse"):     # sparse<seed>: k random strong inputs per neuron (seed 0 = "sparse")
        w0 = sparse_start(H, k=n_strong, weak=weak, seed=int(init[6:] or 0))
    elif init.startswith("mix"):      # mix<k1>_<k2>: half the neurons k1 strong inputs (seed 0), half k2 (seed 1), all inhibit all
        k1, k2 = (int(v) for v in init[3:].split("_"))
        w0 = np.hstack([sparse_start(H // 2, k=k1, weak=weak, seed=0).reshape(80, -1),
                        sparse_start(H - H // 2, k=k2, weak=weak, seed=1).reshape(80, -1)]).ravel()
    elif init.startswith("diag"):     # diag<sigma>: input a -> hidden b falls with index distance (Gaussian, no floor, no wrap)
        idx = np.arange(80)
        w0 = np.exp(-0.5 * ((idx[:, None] - np.arange(H)[None, :]) / float(init[4:])) ** 2).ravel()
    elif init.startswith("pdiag"):    # pdiag<sigma>[s<seed>]: the same pattern with the input order shuffled (same overlaps, inputs scattered); shuffle seed 0 by default
        sig, _, pseed = init[5:].partition("s")
        idx = np.arange(80)
        w0 = np.exp(-0.5 * ((idx[:, None] - np.arange(H)[None, :]) / float(sig)) ** 2)
        w0 = w0[np.random.RandomState(int(pseed or 0)).permutation(80), :].ravel()
    elif init.startswith("routes"):   # routes<TAG>: routing learned from one held-out speaker (make_routes.py)
        m = np.load(os.path.join(HERE, "results", f"routes_{init[6:]}.npy"))
        assert m.shape == (80, H), m.shape
        w0 = np.where(m > 0, 1.0, weak).ravel()
    elif init == "randfix":           # data-free: the uniform random start (seed 0), also the fixed part
        w0 = np.random.RandomState(0).uniform(0.0, 1.0, 80 * H)
    elif init == "bump":              # data-free: neuron k prefers a band region (Gaussian, 2 bands wide)
        band = np.arange(80) // 4
        ctr = (np.arange(H) + 0.5) * 20 / H - 0.5
        w0 = (0.05 + np.exp(-0.5 * ((band[:, None] - ctr[None, :]) / 2.0) ** 2)).ravel()
    elif init.startswith("pre"):
        n = int(init[3:])
        tr = [e for e in entries if e["split"] == "train" and not e["aug"]]
        tr = [tr[k] for k in np.random.default_rng(5).choice(len(tr), n, replace=False)]
        exc0, _ = WP.calibrate(H, inh, cal_cur, target, **over)
        w0 = WP.pretrained_start(H, inh, exc0, currents(ex, tr), over)
        log(f"[{name}] start: STDP over {n} training clips")
    WP._W0["x"] = w0
    WP._W0["fixed"] = w0
    if exc_fixed is None:
        exc, hz = WP.calibrate(H, inh, cal_cur, target, hi=cal_hi, **over, init="x", alpha=alpha)
    else:
        exc, hz = float(exc_fixed), float("nan")
    log(f"[{name}] exc_scale {exc:.3f} -> hidden {hz:.2f} Hz (target {target})")
    log(f"[{name}] front {cal.get('front', 'coch')} in_gain {in_gain:.4f} gains {cal['gains']}")
    log(f"[{name}] cache {os.path.relpath(cache, HERE)} ms {ms or 'whole clip'} lateral {lateral} "
        f"norm_fixed {int(over.get('norm_fixed', 0))} passes {int(over.get('n_epochs', 0))}")
    _init(H, inh, exc, over, w0, cal, alpha, cache, ms, in_gain)
    if over.get("snap_pass"):
        _W["wpass"] = np.lib.format.open_memmap(os.path.join(HERE, "runs", f"wpass_{name}.npy"), mode="w+",
                                                dtype=np.float32, shape=(len(entries), int(over["n_epochs"]), 80, H))
    if over.get("snap_seg"):
        _W["wseg"] = np.lib.format.open_memmap(os.path.join(HERE, "runs", f"wseg_{name}.npy"), mode="w+",
                                               dtype=np.float16, shape=(len(entries), int(over["snap_seg"]), 80, H))
    _one(entries[0])                                  # JIT before forking
    res, t1 = {}, time.time()
    with mp.get_context("fork").Pool(os.cpu_count() or 2, _init, (H, inh, exc, over, w0, cal, alpha, cache, ms, in_gain)) as pool:
        for n, (i, r) in enumerate(pool.imap_unordered(_one, entries, 8), 1):
            if r is not None:
                res[i] = r
            if n % 500 == 0 or n == len(entries):
                log(f"[{name}] {n}/{len(entries)} clips {time.time() - t1:.0f}s")
    if "wpass" in _W:
        _W["wpass"].flush()
    if "wseg" in _W:
        _W["wseg"].flush()
    keep = sorted(res)
    ent = [entries[i] for i in keep]
    net = _W["net"]
    anchor = float(over.get("dev", 0.0)) > 0 or bool(over.get("ashape", 0))
    W0 = net.dense(net.g.w_fixed if anchor else net.g.w_init)    # anchor mode: w starts at 0, match on the anchor
    Wraw = np.stack([net.dense(res[i][0]) for i in keep])               # (n, 80, H)
    # anchor mode: match the totals a + w on the anchor (the deviation alone can be negative and does not look like it)
    perm = np.stack([linear_sum_assignment(-WP.cos_cols(W0, (W0 + w) if anchor else w))[1] for w in Wraw])
    Wm = np.stack([w[:, p] for w, p in zip(Wraw, perm)])
    hc = np.stack([res[i][2] for i in keep])
    hcm = np.stack([h[p] for h, p in zip(hc, perm)])
    ic = np.stack([res[i][1] for i in keep])
    T = np.array([res[i][3] for i in keep], np.float64)
    hz_n = hc * 1000.0 / T[:, None]
    extra = {}
    if lateral:     # (n, H, H) hidden->hidden, rows = from, cols = to, diagonal 0; reordered like W
        Li = np.zeros((len(keep), H, H), np.float32)
        hp, hq = net.g.hpre, net.g.hpost
        for n_, i in enumerate(keep):
            Li[n_, hp, hq] = res[i][4]
        Lm = np.stack([l[np.ix_(p, p)] for l, p in zip(Li, perm)])
        offd = ~np.eye(H, dtype=bool)
        extra = dict(Winh=Li.astype(np.float16))
        log(f"[{name}] lateral weights: mean {Li[:, offd].mean():.4f} (start {inh}) "
            f"sd over pairs {Li[:, offd].std(1).mean():.4f}")
    np.savez(os.path.join(HERE, "runs", f"wta_{name}.npz"), Wraw=Wraw.astype(np.float16), perm=perm, **extra,
             in_counts=ic, hid_counts=hc, T=T, W0=W0, idx=np.array(keep),
             person_ids=np.array([e["person_id"] for e in ent]),
             session_ids=np.array([e["session_id"] for e in ent]),
             split=np.array([e["split"] for e in ent]), aug=np.array([bool(e["aug"]) for e in ent]))
    health = dict(hz_mean=float(hz_n.mean()), hz_min=float(hz_n.min(1).mean()),
                  hz_max=float(hz_n.max(1).mean()), silent=float((hz_n < 0.5).mean()))
    log(f"[{name}] health " + " ".join(f"{k} {v:.3f}" for k, v in health.items()))

    d = dict(W=Wm.reshape(len(keep), -1), Wraw=Wraw.reshape(len(keep), -1),
             IA=EV._norm_act(ic), HA=EV._norm_act(hcm),
             pid=np.array([e["person_id"] for e in ent]).astype(str),
             sid=np.array([e["session_id"] for e in ent]).astype(str),
             split=np.array([e["split"] for e in ent]).astype(str), aug=np.array([bool(e["aug"]) for e in ent]))
    EV.PCA_DIMS.update(Wraw=200)
    sets = dict(weights=("W",), weights_raw=("Wraw",), input=("IA",), rates=("IA", "HA"), full=("W", "IA", "HA"))
    if anchor:      # deviation relative to the anchor, d = w / a
        A = net.dense(net.g.w_fixed)
        d["rel"] = np.stack([(w / A)[:, p] for w, p in zip(Wraw, perm)]).reshape(len(keep), -1)
        EV.PCA_DIMS.update(rel=200)
        sets.update(rel=("rel",))
        dd = Wraw / A[None]
        strong = A > A.mean(0, keepdims=True)
        log(f"[{name}] deviation d = w/a: strong mean {dd[:, strong].mean():+.4f} weak mean {dd[:, ~strong].mean():+.4f} "
            f"sd {dd.std(axis=(1, 2)).mean():.4f} min {dd.min():+.3f} max {dd.max():+.3f}")
    if lateral:
        d["L"] = Lm[:, offd]
        EV.PCA_DIMS.update(L=200)
        sets.update(lateral=("L",), weights_lateral=("W", "L"))
    tr = (d["split"] == "train") & ~d["aug"]
    te = (d["split"] == "test") & ~d["aug"]
    out = dict(name=name, H=H, inh=inh, target=target, over=over, init=init, alpha=alpha, lr=lr, k=n_strong, weak=weak, exc_scale=exc, cal_hz=hz,
               cache=os.path.relpath(cache, HERE), ms=ms, front=cal.get("front", "coch"), in_gain=in_gain, lateral=lateral, T_ms_mean=float(T.mean()),
               health=health, lda={}, mlp={}, sec=time.time() - t0)
    for sname, blk in sets.items():
        E = EV.LDAReader().fit(d, blk, tr).embed(d, te)
        e, sd = EV.eer_with_floor(E, d["pid"][te], d["sid"][te])
        out["lda"][sname] = dict(eer=e, sd=sd)
        v = [EV.mlp_eer(d, blk, s) for s in (1, 2, 3)]
        out["mlp"][sname] = dict(eer=float(np.mean(v)), sd=float(np.std(v, ddof=1)), seeds=v)
        log(f"[{name}] {sname:11s} lda {e:.4f} (±{sd:.4f})  mlp {np.mean(v):.4f} ± {np.std(v, ddof=1):.4f}")
    out["gap_weights_vs_input_mlp"] = out["mlp"]["input"]["eer"] - out["mlp"]["weights"]["eer"]
    out["distances"] = levels(d["W"][te], d["pid"][te], d["sid"][te], None, np.random.default_rng(0))
    show(f"{name} distances (matched W, clean test)", out["distances"])
    json.dump(out, open(os.path.join(HERE, "results", f"wta_screen_{name}.json"), "w"), indent=1)
    log(f"[{name}] weights vs input (mlp): {out['gap_weights_vs_input_mlp']:+.4f}  "
        f"(B_hz20_in20: +0.0023; yardstick >= +0.01)")


if __name__ == "__main__":
    main()

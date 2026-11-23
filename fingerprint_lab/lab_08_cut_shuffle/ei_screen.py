"""ei_screen.py — lab_07 experiments B and C on the screen (same split, cache, input layer, readers as wta_screen.py).

  python ei_screen.py NAME kind=B|C [key=value ...] [probe=1]
    common : target=20 (mean hidden E rate, Hz, calibrated on the 8 screen calibration clips), cache=cache/zca20, ms=0,
             n_epochs=16 snap_from=8 tau_vth=2000 vth_jump=0.05 lr=0.25 (= F_sparse24)
    B      : F_sparse24 (H 24, inh 1, alpha 0.75, k 8, weak 0.05) with routing seed=<0|1|2>, plus per-neuron values from
             het_seed + seed (default 100 + routing seed: each network its own draw): tau_h=lo:hi (log-uniform ms), vth_rest=lo:hi (uniform)
    C      : einet.build_ei keys: n_e n_i in_frac in_to_i k weak alpha p_ee p_ei p_ie p_ii r_ee r_ei j_ie j_ii
             plastic_rec seed; lr_inh (inhibitory STDP amplitudes = DEFAULTS apre_inh/apost_inh x lr_inh, default 0.25);
             lr_rec (excitatory recurrent STDP amplitudes = DEFAULTS x lr_rec, default = lr)
    probe=1: 48 probe clips (wta_probe.probe_sets) + a rerun with another noise seed -> rates per population,
             clip-to-clip spread per block, distances noise / session / speaker / different speaker per block
             -> results/ei_probe_<NAME>.json
    else   : the 6000 screen clips -> runs/wta_<NAME>.npz (join_heads.py format: Wraw (n,80,H), perm = identity,
             Winh (n,H,H) = recurrent PLASTIC weights) and results/wta_screen_<NAME>.json
Feature sets: weights (input plastic W), rec (recurrent plastic R, C only), weights_rec (W + R), input, rates, full.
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
from snnfp.einet import EINetwork, build_ei, het_params   # noqa: E402
from snnfp.fullwta import FullWTANetwork, make_full_params, sparse_start   # noqa: E402
from snnfp.network import DEFAULTS   # noqa: E402
from step0_lags import IN_GAIN, VERSION   # noqa: E402
from content_vs_speaker import levels, show   # noqa: E402
import wta_probe as WP   # noqa: E402

_W = {}
C_KEYS = dict(n_e=int, n_i=int, in_frac=float, in_to_i=int, k=int, weak=float, alpha=float, p_ee=float, p_ei=float,
              p_ie=float, p_ii=float, r_ee=float, r_ei=float, j_ie=float, j_ii=float, plastic_rec=int, seed=int)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def parse(argv):
    cfg = dict(kind="B", target=20.0, cache="cache/zca20", ms=0, n_epochs=16, snap_from=8, tau_vth=2000.0,
               vth_jump=0.05, lr=0.25, lr_inh=0.25, seed=0, het_seed=100, probe=0)
    for a in argv:
        k, v = a.split("=")
        cfg[k] = v
    for k in ("target", "tau_vth", "vth_jump", "lr", "lr_inh", "lr_rec"):
        if k not in cfg:
            continue
        cfg[k] = float(cfg[k])
    for k in ("ms", "n_epochs", "snap_from", "seed", "het_seed", "probe"):
        cfg[k] = int(cfg[k])
    return cfg


def make_net(cfg, exc):
    over = dict(tau_vth=cfg["tau_vth"], vth_jump=cfg["vth_jump"], n_epochs=cfg["n_epochs"], snap_from=cfg["snap_from"],
                **{k: DEFAULTS[k] * cfg["lr"] for k in ("apre", "apost", "a3pre", "a3post")})
    if cfg["kind"] == "B":
        w0 = sparse_start(24, k=8, weak=0.05, seed=cfg["seed"])
        f = FullWTANetwork(make_full_params(n_hidden=24, inh=1.0, exc_scale=exc, **over), w0=w0, fixed=w0, alpha=0.75)
        rng = lambda s: tuple(float(x) for x in cfg[s].split(":")) if s in cfg else None
        th, vr = het_params(24, tau_h=rng("tau_h"), vth_rest=rng("vth_rest"), seed=cfg["het_seed"] + cfg["seed"])
        return EINetwork.from_fullwta(f, tau_h=th, vth_rest=vr)
    over.update(apre_inh=DEFAULTS["apre_inh"] * cfg["lr_inh"], apost_inh=DEFAULTS["apost_inh"] * cfg["lr_inh"])
    kw = {k: t(cfg[k]) for k, t in C_KEYS.items() if k in cfg}
    kw["in_to_i"] = bool(kw.get("in_to_i", 0))
    kw["plastic_rec"] = bool(kw.get("plastic_rec", 1))
    P = make_full_params(n_hidden=kw.get("n_e", 96) + kw.get("n_i", 24), inh=0.0, exc_scale=exc, **over)
    for k in ("apre", "apost", "a3pre", "a3post"):      # excitatory recurrent STDP amplitudes = DEFAULTS x lr_rec
        setattr(P, "rec_" + k, DEFAULTS[k] * cfg.get("lr_rec", cfg["lr"]))
    return build_ei(P, **kw)


def e_mask(net):
    return ~net.g.is_inh


def feat_of(e):
    f = np.load(os.path.join(HERE, _W["cfg"]["cache"], f"{e['idx']:06d}.npy"))
    return f[:, :_W["cfg"]["ms"]] if _W["cfg"]["ms"] else f


def calibrate(cfg, cur, lo=0.05, hi=64.0, iters=9):
    def rate(k):
        net = make_net(cfg, k)
        m = e_mask(net)
        return float(np.mean([net.run(I, s)["hid_counts"][m].mean() * 1000.0 / I.shape[1] for I, s in cur]))
    r_lo, r_hi = rate(lo), rate(hi)
    if not r_lo < cfg["target"] < r_hi:
        k = lo if cfg["target"] <= r_lo else hi
        log(f"[cal] target {cfg['target']} outside [{r_lo:.2f}, {r_hi:.2f}] -> {k}")
        return k, (r_lo if k == lo else r_hi)
    for _ in range(iters):
        mid = math.sqrt(lo * hi)
        lo, hi = (mid, hi) if rate(mid) < cfg["target"] else (lo, mid)
    k = math.sqrt(lo * hi)
    return k, rate(k)


def _init(cfg, exc, cal):
    _W["cfg"] = cfg
    _W["net"] = make_net(cfg, exc)
    _W["ex"] = X.Extractor(dict(V.get(VERSION), in_gain=IN_GAIN), cal)


def _one(job):
    e, extra = job
    s = X.label_seed(e["label"]) + extra
    r = _W["net"].run(_W["ex"].current(feat_of(e), X.label_seed(e["label"])), s)
    return e["idx"], extra, (r["w"].astype(np.float32), r["wr"].astype(np.float32), r["in_counts"].astype(np.float32),
                             r["hid_counts"].astype(np.float32), r["T"])


def run_all(cfg, exc, cal, jobs):
    _init(cfg, exc, cal)
    _one(jobs[0])
    res, t0 = {}, time.time()
    with mp.get_context("fork").Pool(os.cpu_count() or 2, _init, (cfg, exc, cal)) as pool:
        for n, (i, x, r) in enumerate(pool.imap_unordered(_one, jobs, 4), 1):
            res[(i, x)] = r
            if n % 500 == 0 or n == len(jobs):
                log(f"[run] {n}/{len(jobs)} clips {time.time() - t0:.0f}s")
    return res


def pops(net, hz):
    g = net.g
    rx = getattr(g, "receives", np.ones(len(g.is_inh), bool))
    out = {}
    for name, m in (("E_input", rx & ~g.is_inh), ("E_noinput", ~rx & ~g.is_inh), ("I", g.is_inh)):
        if m.any():
            h = hz[:, m]
            out[name] = dict(n=int(m.sum()), hz_mean=float(h.mean()), hz_min=float(h.min(1).mean()),
                             hz_max=float(h.max(1).mean()), silent=float((h < 0.5).mean()))
    return out


def blocks(net, W, R):
    """feature blocks (n, D) of the plastic weights: input weights of receiving neurons, recurrent per class."""
    g = net.g
    out = dict(W=W.reshape(len(W), -1))
    if R is not None and (g.rcls > 0).any():
        out["R"] = R[:, g.rcls > 0]
        for c, nm in ((1, "R_exc"), (2, "R_inh")):
            if (g.rcls == c).any():
                out[nm] = R[:, g.rcls == c]
        rx = getattr(g, "receives", None)
        if rx is not None and (~rx & ~g.is_inh).any():
            m = (g.rcls > 0) & ~rx[g.r_post] & ~g.is_inh[g.r_post]
            out["R_to_noinput_E"] = R[:, m]
    return out


def probe(cfg, entries, cal, ex, exc):
    ents, _ = WP.probe_sets(entries)
    res = run_all(cfg, exc, cal, [(e, 0) for e in ents] + [(e, 7919) for e in ents])
    net = make_net(cfg, exc)
    W0 = np.stack([res[(e["idx"], 0)][0] for e in ents]); W1 = np.stack([res[(e["idx"], 7919)][0] for e in ents])
    R0 = np.stack([res[(e["idx"], 0)][1] for e in ents]); R1 = np.stack([res[(e["idx"], 7919)][1] for e in ents])
    hz = np.stack([res[(e["idx"], 0)][3] * 1000.0 / res[(e["idx"], 0)][4] for e in ents])
    pid = np.array([e["person_id"] for e in ents]); sid = np.array([e["session_id"] for e in ents])
    b0, b1 = blocks(net, W0, R0), blocks(net, W1, R1)
    out = dict(name=cfg["name"], cfg={k: v for k, v in cfg.items()}, exc_scale=exc, pops=pops(net, hz), blocks={})
    for k in b0:
        F0, F1 = b0[k], b1[k]
        keep = F0.std(0) > 0
        mu = np.abs(F0[:, keep]).mean(0).clip(1e-12)
        lv = levels(F0[:, keep], pid, sid, (F0[:, keep], F1[:, keep]), np.random.default_rng(0))
        out["blocks"][k] = dict(dims=int(keep.sum()), clip_spread=float((F0[:, keep].std(0) / mu).mean()), levels=lv)
        show(f"{cfg['name']} {k} dims {int(keep.sum())} spread {out['blocks'][k]['clip_spread']:.3f}", lv)
    log(f"[{cfg['name']}] pops " + json.dumps(out["pops"]))
    json.dump(out, open(os.path.join(HERE, "results", f"ei_probe_{cfg['name']}.json"), "w"), indent=1)


def main():
    import evaluate as EV
    from screen import split, zca_cal
    name = sys.argv[1]
    cfg = parse(sys.argv[2:])
    cfg["name"] = name
    _W["cfg"] = cfg
    entries = split()
    cal = zca_cal(entries)
    ex = X.Extractor(dict(V.get(VERSION), in_gain=IN_GAIN), cal)
    _, cal_ents = WP.probe_sets(entries)
    cur = [(ex.current(feat_of(e), X.label_seed(e["label"])), X.label_seed(e["label"])) for e in cal_ents]
    t0 = time.time()
    exc, hz = calibrate(cfg, cur)
    net = make_net(cfg, exc)
    log(f"[{name}] {cfg} exc_scale {exc:.4f} -> E {hz:.2f} Hz; K {len(net.g.pre)} M {len(net.g.r_pre)} "
        f"plastic rec {(net.g.rcls > 0).sum()}")
    if cfg["probe"]:
        return probe(cfg, entries, cal, ex, exc)
    res = run_all(cfg, exc, cal, [(e, 0) for e in entries])
    keep = sorted(i for i, _ in res)
    ent = [entries[i] for i in keep]
    H = net.P.n_hidden
    Wraw = np.stack([net.dense(res[(i, 0)][0]) for i in keep])
    Rv = np.stack([res[(i, 0)][1] for i in keep])
    ic = np.stack([res[(i, 0)][2] for i in keep]); hc = np.stack([res[(i, 0)][3] for i in keep])
    T = np.array([res[(i, 0)][4] for i in keep], np.float64)
    rec = bool((net.g.rcls > 0).any())
    extra = dict(Winh=np.stack([net.dense_r(r) for r in Rv]).astype(np.float16)) if rec else {}
    np.savez(os.path.join(HERE, "runs", f"wta_{name}.npz"), Wraw=Wraw.astype(np.float16),
             perm=np.tile(np.arange(H), (len(keep), 1)), **extra, in_counts=ic, hid_counts=hc, T=T,
             W0=net.dense(net.g.w_init), idx=np.array(keep), is_inh=net.g.is_inh,
             person_ids=np.array([e["person_id"] for e in ent]), session_ids=np.array([e["session_id"] for e in ent]),
             split=np.array([e["split"] for e in ent]), aug=np.array([bool(e["aug"]) for e in ent]))
    hz_n = hc * 1000.0 / T[:, None]
    po = pops(net, hz_n)
    log(f"[{name}] health " + json.dumps(po))
    bl = blocks(net, Wraw, Rv if rec else None)
    d = dict(IA=EV._norm_act(ic), HA=EV._norm_act(hc), pid=np.array([e["person_id"] for e in ent]).astype(str),
             sid=np.array([e["session_id"] for e in ent]).astype(str), split=np.array([e["split"] for e in ent]).astype(str),
             aug=np.array([bool(e["aug"]) for e in ent]))
    d["W"] = bl["W"]
    sets = dict(weights=("W",), input=("IA",), rates=("IA", "HA"), full=("W", "IA", "HA"))
    if rec:
        d["Wr"] = bl["R"]
        EV.PCA_DIMS.update(Wr=200)
        sets.update(rec=("Wr",), weights_rec=("W", "Wr"), full=("W", "Wr", "IA", "HA"))
    tr = (d["split"] == "train") & ~d["aug"]
    te = (d["split"] == "test") & ~d["aug"]
    out = dict(name=name, cfg=cfg, exc_scale=exc, cal_hz=hz, T_ms_mean=float(T.mean()), health=po,
               dims={k: int(sum(d[b].shape[1] for b in v)) for k, v in sets.items()}, lda={}, mlp={})
    for sname, blk in sets.items():
        E = EV.LDAReader().fit(d, blk, tr).embed(d, te)
        e, sd = EV.eer_with_floor(E, d["pid"][te], d["sid"][te])
        out["lda"][sname] = dict(eer=e, sd=sd)
        v = [EV.mlp_eer(d, blk, s) for s in (1, 2, 3)]
        out["mlp"][sname] = dict(eer=float(np.mean(v)), sd=float(np.std(v, ddof=1)), seeds=v)
        log(f"[{name}] {sname:11s} dims {out['dims'][sname]:6d} lda {e:.4f} (±{sd:.4f})  mlp {np.mean(v):.4f} ± {np.std(v, ddof=1):.4f}")
        json.dump(out, open(os.path.join(HERE, "results", f"wta_screen_{name}.json"), "w"), indent=1)
    out["distances"] = levels(d["W"][te], d["pid"][te], d["sid"][te], None, np.random.default_rng(0))
    show(f"{name} distances (W, clean test)", out["distances"])
    out["sec"] = time.time() - t0
    json.dump(out, open(os.path.join(HERE, "results", f"wta_screen_{name}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()

"""wta_seed_noise.py — lab_03 experiment 4, design diagnostic: how much of a fully connected soft-WTA
fingerprint is luck? Same clip, two seeds (network noise AND the input layer's current noise, i.e. different input
spikes from the same audio), vs different speakers (matched readout, as
wta_screen.py). Tonotopic B_hz20_in20: 0.08 (experiment 2). WTA w1 (40, inh 1, 5 Hz): 0.61.

  python wta_seed_noise.py NAME H INH TARGET [param=value ...] [lr=x] [init=preN]
      lr scales every excitatory STDP amplitude (apre, apost, a3pre, a3post).
      alpha = share of the excitatory budget in FIXED synapses set to the preN start (fullwta.py).
      -> appends to results/wta_seed_noise.json
"""
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import json   # noqa: E402
import time   # noqa: E402

import numpy as np   # noqa: E402
from scipy.optimize import linear_sum_assignment   # noqa: E402

import wta_probe as WP   # noqa: E402
from snnfp import extract as X, variants as V   # noqa: E402
from snnfp.network import DEFAULTS   # noqa: E402
from step0_lags import IN_GAIN, VERSION   # noqa: E402

OUT = os.path.join(HERE, "results", "wta_seed_noise.json")


def main():
    from screen import split, zca_cal
    name = sys.argv[1]
    if name == "tono":                   # reference: the tonotopic B_hz20_in20, same measure
        return tono(split, zca_cal)
    H, inh, target = int(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4])
    over = {k: (v if k == "init" else float(v)) for k, v in (a.split("=") for a in sys.argv[5:])}
    init = over.pop("init", "rand")
    lr = over.pop("lr", 1.0)
    alpha = over.pop("alpha", 0.0)
    for k in ("apre", "apost", "a3pre", "a3post"):
        over[k] = DEFAULTS[k] * lr
    for k in ("n_epochs", "snap_from"):
        if k in over:
            over[k] = int(over[k])
    t0 = time.time()
    entries = split()
    ex = X.Extractor(dict(V.get(VERSION), in_gain=IN_GAIN), zca_cal(entries))
    ents, cal_ents = WP.probe_sets(entries)
    ents = ents[:24]
    cal_cur = WP.currents(ex, cal_ents)
    w0 = None
    if init.startswith("pre"):
        n = int(init[3:])
        tr = [e for e in entries if e["split"] == "train" and not e["aug"]]
        tr = [tr[k] for k in np.random.default_rng(5).choice(len(tr), n, replace=False)]
        exc0, _ = WP.calibrate(H, inh, cal_cur, target, **over)
        w0 = WP.pretrained_start(H, inh, exc0, WP.currents(ex, tr), over)
    WP._W0["x"] = w0
    WP._W0["fixed"] = w0
    exc, hz = WP.calibrate(H, inh, cal_cur, target, **over, init="x", alpha=alpha)
    net = WP.FullWTANetwork(WP.make_full_params(n_hidden=H, inh=inh, exc_scale=exc, **over), w0=w0,
                            fixed=w0 if alpha > 0 else None, alpha=alpha)
    W0 = net.dense(net.g.w_init)
    match = lambda w: w[:, linear_sum_assignment(-WP.cos_cols(W0, w))[1]]   # noqa: E731
    A, B, rates = [], [], []
    for e in ents:
        s = X.label_seed(e["label"])
        feat = np.load(os.path.join(HERE, "cache", "zca20", f"{e['idx']:06d}.npy"))
        ra, rb = net.run(ex.current(feat, s), s), net.run(ex.current(feat, s + 12345), s + 12345)
        A.append(match(net.dense(ra["w"])).ravel())
        B.append(match(net.dense(rb["w"])).ravel())
        rates.append(ra["hid_counts"] * 1000.0 / ra["T"])
    A, B, rates = np.array(A), np.array(B), np.array(rates)
    pid = np.array([e["person_id"] for e in ents])
    dd = np.mean([np.linalg.norm(A[i] - A[j]) for i in range(len(A)) for j in range(i + 1, len(A)) if pid[i] != pid[j]])
    same = [np.linalg.norm(A[i] - A[j]) for i in range(len(A)) for j in range(i + 1, len(A))
            if pid[i] == pid[j]]
    out = dict(name=name, H=H, inh=inh, target=target, init=init, lr=lr, alpha=alpha, over=over, exc_scale=exc, cal_hz=hz,
               seed_noise=float(np.linalg.norm(A - B, axis=1).mean() / dd),
               same_speaker=float(np.mean(same) / dd),
               hz_mean=float(rates.mean()), hz_min=float(rates.min(1).mean()), silent=float((rates < 0.5).mean()),
               sec=time.time() - t0)
    print(time.strftime("%H:%M:%S"), "[seed]", json.dumps(out), flush=True)
    old = json.load(open(OUT)) if os.path.exists(OUT) else []
    json.dump(old + [out], open(OUT, "w"), indent=1)


def tono(split, zca_cal):
    from step0_lags import EXC
    entries = split()
    ex = X.Extractor(dict(V.get(VERSION), in_gain=IN_GAIN), zca_cal(entries), EXC)
    ents = WP.probe_sets(entries)[0][:24]
    A, B = [], []
    for e in ents:
        s = X.label_seed(e["label"])
        feat = np.load(os.path.join(HERE, "cache", "zca20", f"{e['idx']:06d}.npy"))
        A.append(ex.net.run(ex.current(feat, s), s)["w"])
        B.append(ex.net.run(ex.current(feat, s + 12345), s + 12345)["w"])
    A, B = np.array(A), np.array(B)
    pid = np.array([e["person_id"] for e in ents])
    dd = np.mean([np.linalg.norm(A[i] - A[j]) for i in range(len(A)) for j in range(i + 1, len(A)) if pid[i] != pid[j]])
    same = [np.linalg.norm(A[i] - A[j]) for i in range(len(A)) for j in range(i + 1, len(A)) if pid[i] == pid[j]]
    out = dict(name="tono", seed_noise=float(np.linalg.norm(A - B, axis=1).mean() / dd),
               same_speaker=float(np.mean(same) / dd))
    print(time.strftime("%H:%M:%S"), "[seed]", json.dumps(out), flush=True)
    old = json.load(open(OUT)) if os.path.exists(OUT) else []
    json.dump(old + [out], open(OUT, "w"), indent=1)


if __name__ == "__main__":
    main()

"""start_forgetting.py — lab_03 experiment 4 check: does the shared start of w6 (one STDP pass over 200
training clips played back to back) remember the whole 200, or only the last few clips?

w6 config (24 hidden, inh 1, 20 Hz, tau_vth 2 s, jump 0.05, lr x0.25), start built exactly as in
wta_screen.py (same 200 clips, same seed, same calibration), plus variants:
  A        the w6 start: clips in the original order
  A_seed   same order, other network seed                   (noise level of the procedure)
  B        same 200 clips, reversed order
  C        same 200 clips, shuffled order
  last10   only the last 10 clips of A's order
  first10  only the first 10 clips of A's order
  other    200 different training clips
  rand     two uniform random starts                         (chance level)
Similarity = mean cosine between neuron k of one start and its match in the other (Hungarian on
cosine; neurons are interchangeable), and unmatched (neuron k vs neuron k).
Reading: if A ~ last10 and A !~ first10, and A vs B/C is far below A vs A_seed, the start forgot.

  python start_forgetting.py        # -> results/start_forgetting.json
"""
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import json   # noqa: E402

import numpy as np   # noqa: E402
from scipy.optimize import linear_sum_assignment   # noqa: E402

import wta_probe as WP   # noqa: E402
from snnfp import extract as X, variants as V   # noqa: E402
from snnfp.network import DEFAULTS   # noqa: E402
from step0_lags import IN_GAIN, VERSION   # noqa: E402

H, INH, TARGET = 24, 1.0, 20.0
OVER = dict(tau_vth=2000.0, vth_jump=0.05, n_epochs=16, snap_from=8,
            **{k: DEFAULTS[k] * 0.25 for k in ("apre", "apost", "a3pre", "a3post")})


def start(exc, cur, seed=4242):
    net = WP.net_for(H, INH, exc, **OVER)
    return net.dense(net.run(np.concatenate([c for c, _ in cur], 1), seed, n_epochs=1)["w_last"])


def sim(a, b):
    C = WP.cos_cols(a, b)
    r, c = linear_sum_assignment(-C)
    return dict(matched=float(C[r, c].mean()), unmatched=float(np.diag(C).mean()))


def main():
    from screen import split, zca_cal
    entries = split()
    ex = X.Extractor(dict(V.get(VERSION), in_gain=IN_GAIN), zca_cal(entries))
    _, cal_ents = WP.probe_sets(entries)
    exc0, hz = WP.calibrate(H, INH, WP.currents(ex, cal_ents), TARGET, **OVER)
    tr = [e for e in entries if e["split"] == "train" and not e["aug"]]
    pick = np.random.default_rng(5).choice(len(tr), 200, replace=False)      # = wta_screen.py pre200
    ents = [tr[k] for k in pick]
    rest = [tr[k] for k in np.random.default_rng(9).permutation(np.setdiff1d(np.arange(len(tr)), pick))[:200]]
    cur = WP.currents(ex, ents)
    rng = np.random.default_rng(3)
    S = dict(A=start(exc0, cur), A_seed=start(exc0, cur, seed=777), B=start(exc0, cur[::-1]),
             C=start(exc0, [cur[k] for k in rng.permutation(len(cur))]),
             last10=start(exc0, cur[-10:]), first10=start(exc0, cur[:10]),
             other=start(exc0, WP.currents(ex, rest)))
    r1, r2 = (np.random.RandomState(s).uniform(0, 1, (80, H)) for s in (1, 2))
    out = dict(exc_scale=exc0, cal_hz=hz, vs_A={k: sim(S["A"], v) for k, v in S.items() if k != "A"},
               rand_vs_rand=sim(r1, r2),
               last10_vs_first10=sim(S["last10"], S["first10"]))
    print(json.dumps(out, indent=1))
    json.dump(out, open(os.path.join(HERE, "results", "start_forgetting.json"), "w"), indent=1)


if __name__ == "__main__":
    main()

"""test_einet.py — einet.EINetwork.from_fullwta must reproduce fullwta.FullWTANetwork (F_sparse24, screen settings)
bit for bit on real screen clips: snapmean weights, last weights, input and hidden counts, frames.
Also: build_ei runs and stays finite (smoke only).

  python test_einet.py [n_clips]
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from snnfp import extract as X, variants as V   # noqa: E402
from snnfp.einet import EINetwork, build_ei   # noqa: E402
from snnfp.fullwta import FullWTANetwork, make_full_params, sparse_start   # noqa: E402
from snnfp.network import DEFAULTS   # noqa: E402
from step0_lags import IN_GAIN, VERSION   # noqa: E402

OVER = dict(tau_vth=2000.0, vth_jump=0.05, n_epochs=16, snap_from=8,
            **{k: DEFAULTS[k] * 0.25 for k in ("apre", "apost", "a3pre", "a3post")})
EXC = 22.597   # b0's exc_scale (lab_05 / lab_06)


def f_sparse(seed=0, exc=EXC):
    w0 = sparse_start(24, k=8, weak=0.05, seed=seed)
    return FullWTANetwork(make_full_params(n_hidden=24, inh=1.0, exc_scale=exc, **OVER), w0=w0, fixed=w0, alpha=0.75)


def main():
    from screen import split, zca_cal
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    entries = split()
    ex = X.Extractor(dict(V.get(VERSION), in_gain=IN_GAIN), zca_cal(entries))
    ents = [e for e in entries if e["split"] == "test" and not e["aug"]][:n]
    old = f_sparse()
    new = EINetwork.from_fullwta(f_sparse())
    ok = True
    for e in ents:
        s = X.label_seed(e["label"])
        I = ex.current(np.load(os.path.join(HERE, "cache", "zca20", f"{e['idx']:06d}.npy")), s)
        a, b = old.run(I, s, frame_ms=10), new.run(I, s, frame_ms=10)
        same = {k: bool(np.array_equal(a[k], b[k])) for k in ("w", "w_last", "in_counts", "hid_counts", "in_frames", "hid_frames")}
        ok &= all(same.values())
        print(e["idx"], I.shape, same, "max|dw|", float(np.abs(a["w"] - b["w"]).max()),
              "hidden Hz", round(float(a["hid_counts"].mean() * 1000 / I.shape[1]), 2), flush=True)
    print("REPRODUCES F_sparse24 EXACTLY" if ok else "MISMATCH")
    # smoke: an E/I network on one clip
    P = make_full_params(n_hidden=120, inh=0.0, exc_scale=EXC, **OVER)
    net = build_ei(P)
    r = net.run(I, s, frame_ms=10, n_epochs=2)
    hz = r["hid_counts"] * 1000.0 / I.shape[1]
    g = net.g
    print("EI smoke: K", len(g.pre), "M", len(g.r_pre), "finite", bool(np.isfinite(r["w"]).all() and np.isfinite(r["wr"]).all()),
          "E Hz %.2f (input %.2f, no input %.2f) I Hz %.2f" % (hz[~g.is_inh].mean(), hz[g.receives & ~g.is_inh].mean(),
                                                               hz[~g.receives & ~g.is_inh].mean(), hz[g.is_inh].mean()))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

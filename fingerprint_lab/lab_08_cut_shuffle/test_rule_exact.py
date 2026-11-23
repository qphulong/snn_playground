"""test_rule_exact.py — lab_07: the champion network (F_sparse24 settings) must give bit-identical results with today's
kernel (every lab_07 option at its default) and with the kernel before the lab_07 STDP-rule options (git a23ff70).
2 training clips, 16 passes: w (snapmean), w_last, hidden and input counts.

  python test_rule_exact.py
"""
import importlib.util
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
REF = "a23ff70"


def old_package():
    d = tempfile.mkdtemp(prefix="snnfp_ref_")
    pkg = os.path.join(d, "snnfp_ref")
    os.makedirs(pkg)
    for f in ("__init__.py", "network.py", "fullwta.py"):
        src = subprocess.run(["git", "show", f"{REF}:./snnfp/{f}"], cwd=HERE, capture_output=True, text=True, check=True).stdout
        open(os.path.join(pkg, f), "w").write(src.replace("@njit(cache=True", "@njit(cache=False"))
    sys.path.insert(0, d)
    import snnfp_ref.fullwta as F
    return F


def run(F, ex, clips, over):
    w0 = F.sparse_start(24)
    P = F.make_full_params(n_hidden=24, inh=1.0, exc_scale=22.597, **over)
    net = F.FullWTANetwork(P, w0=w0, fixed=w0, alpha=0.75)
    out = []
    for f, s in clips:
        r = net.run(ex.current(f, s), s)
        out.append([r[k] for k in ("w", "w_last", "hid_counts", "in_counts")])
    return out


def main():
    from screen import split, zca_cal
    from snnfp import extract as X, variants as V, fullwta as Fnew
    from snnfp.network import DEFAULTS
    from step0_lags import IN_GAIN, VERSION
    import wta_screen as S
    ents = split()
    ex = X.Extractor(dict(V.get(VERSION), in_gain=IN_GAIN), zca_cal(ents))
    clips = [(S.feat_of(e), X.label_seed(e["label"])) for e in [x for x in ents if x["split"] == "train" and not x["aug"]][:2]]
    over = dict(tau_vth=2000.0, vth_jump=0.05, n_epochs=16, snap_from=8,
                **{k: DEFAULTS[k] * 0.25 for k in ("apre", "apost", "a3pre", "a3post")})
    new = run(Fnew, ex, clips, over)
    old = run(old_package(), ex, clips, over)
    ok = all(np.array_equal(a, b) for ra, rb in zip(new, old) for a, b in zip(ra, rb))
    print("bit-exact vs", REF, ":", ok, "| w sums", [float(r[0].sum()) for r in new])
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

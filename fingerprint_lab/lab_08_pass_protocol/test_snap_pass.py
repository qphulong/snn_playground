"""test_snap_pass.py — lab_08_pass_protocol checks (champion F_sparse24 settings, 2 training clips of the 30 s cache):
  1. default kernel = lab_08_cut_shuffle's (git 542c520) bit for bit (w, w_last, hidden and input counts);
  2. snap_pass=1, 16 passes: w_last, counts bit for bit = default; "w" equal to the default snapmean up to float rounding;
     mean of w_pass over passes 9-16 (index 8-15) = the default snapmean (float32);
  3. snap_pass=1, 32 passes: its first 16 per-pass means = the 16-pass run's (a pass never depends on later passes).

  python test_snap_pass.py
"""
import os, subprocess, sys, tempfile
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
REF = "542c520"


def old_package():
    d = tempfile.mkdtemp(prefix="snnfp_ref_"); pkg = os.path.join(d, "snnfp_ref"); os.makedirs(pkg)
    for f in ("__init__.py", "network.py", "fullwta.py"):
        src = subprocess.run(["git", "show", f"{REF}:fingerprint_lab/lab_08_cut_shuffle/snnfp/{f}"], cwd=HERE,
                             capture_output=True, text=True, check=True).stdout
        open(os.path.join(pkg, f), "w").write(src.replace("@njit(cache=True", "@njit(cache=False"))
    sys.path.insert(0, d)
    import snnfp_ref.fullwta as F
    return F


def run(F, ex, clips, over, keys=("w", "w_last", "hid_counts", "in_counts")):
    w0 = F.sparse_start(24)
    P = F.make_full_params(n_hidden=24, inh=1.0, exc_scale=23.89635856356416, **over)
    net = F.FullWTANetwork(P, w0=w0, fixed=w0, alpha=0.75)
    return [{k: r[k] for k in keys if k in r} for r in (net.run(ex.current(f, s), s) for f, s in clips)]


def main():
    from screen import split, zca_cal
    from snnfp import extract as X, variants as V, fullwta as Fnew
    from snnfp.network import DEFAULTS
    from step0_lags import IN_GAIN, VERSION
    import wta_screen as S
    S._W["cache"] = os.path.join(HERE, "cache_j6x8000", "zca20")
    ents = split(); ex = X.Extractor(dict(V.get(VERSION), in_gain=IN_GAIN), zca_cal(ents))
    clips = [(S.feat_of(e), X.label_seed(e["label"])) for e in [x for x in ents if x["split"] == "train" and not x["aug"]][:2]]
    over = dict(tau_vth=2000.0, vth_jump=0.05, n_epochs=16, snap_from=8,
                **{k: DEFAULTS[k] * 0.25 for k in ("apre", "apost", "a3pre", "a3post")})
    new = run(Fnew, ex, clips, over)
    old = run(old_package(), ex, clips, over)
    ok1 = all(np.array_equal(a[k], b[k]) for a, b in zip(new, old) for k in a)
    print("1. default = lab_08_cut_shuffle kernel", REF, ":", ok1)
    keys = ("w", "w_last", "hid_counts", "in_counts", "w_pass")
    p16 = run(Fnew, ex, clips, dict(over, snap_pass=1), keys)
    ex2 = all(np.array_equal(a[k], b[k]) for a, b in zip(new, p16) for k in ("w_last", "hid_counts", "in_counts"))
    dw = max(float(np.abs(a["w"] - b["w"]).max()) for a, b in zip(new, p16))
    dwin = max(float(np.abs(b["w_pass"][8:16].astype(np.float64).mean(0) - a["w"]).max()) for a, b in zip(new, p16))
    ok2 = ex2 and dw < 1e-12 and dwin < 1e-6
    print(f"2. snap_pass 16: w_last/counts exact {ex2}, |w - default| {dw:.1e}, |mean w_pass 9-16 - default| {dwin:.1e} : {ok2}")
    p32 = run(Fnew, ex, clips, dict(over, snap_pass=1, n_epochs=32), keys)
    ok3 = all(np.array_equal(a["w_pass"], b["w_pass"][:16]) for a, b in zip(p16, p32))
    print("3. 32 passes: first 16 per-pass means = the 16-pass run's :", ok3, "| w_pass", p32[0]["w_pass"].shape)
    ok = ok1 and ok2 and ok3
    print("ALL OK" if ok else "FAILED"); sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

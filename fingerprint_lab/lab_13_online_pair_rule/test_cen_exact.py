"""test_cen_exact.py — lab_12: with cen=0 (default) today's kernel must be bit-identical to the kernel at REF (before the
centred-STDP option); cen=1 must run and keep the hidden rate. 2 training clips (first 8 s), the S-mel screen settings.

  python test_cen_exact.py
"""
import os, subprocess, sys, tempfile, numpy as np
LAB = os.path.dirname(os.path.abspath(__file__))
REF = "2ec34ea"
d = tempfile.mkdtemp(prefix="snnfp_ref_"); os.makedirs(os.path.join(d, "snnfp_ref"))
for fn in ("__init__.py", "network.py", "fullwta.py"):
    src = subprocess.run(["git", "show", f"{REF}:./snnfp/{fn}"], cwd=LAB, capture_output=True, text=True, check=True).stdout
    open(os.path.join(d, "snnfp_ref", fn), "w").write(src.replace("@njit(cache=True", "@njit(cache=False"))
sys.path.insert(0, LAB); sys.path.insert(0, d)
import snnfp_ref.fullwta as F0, snnfp.fullwta as F1, wta_probe as WP
from snnfp import extract as X, variants as V
from step0_lags import VERSION
from screen import split, zca_cal
import json
ig = json.load(open(f"{LAB}/results/in_gain_cache_j6x8000_mel20.json"))["in_gain"]
e = split(); cal = zca_cal(e, None, f"{LAB}/cache_j6x8000_mel20")
ex = X.Extractor(dict(V.get(VERSION), in_gain=ig), cal)
over = dict(tau_vth=2000.0, vth_jump=0.05, n_epochs=2, snap_from=1)
from snnfp.network import DEFAULTS
for k in ("apre", "apost", "a3pre", "a3post"): over[k] = DEFAULTS[k] * 0.25
w0 = F0.sparse_start(24, k=8, weak=0.05, seed=0)
mk = lambda F, **o: F.FullWTANetwork(F.make_full_params(n_hidden=24, inh=1.0, exc_scale=23.896, **{**over, **o}), w0=w0, fixed=w0, alpha=0.75)
a, b, c = mk(F0), mk(F1), mk(F1, cen=1)
for ent in [x for x in e if x["split"] == "train"][:2]:
    f = np.load(f"{LAB}/cache_j6x8000_mel20/zca20/{ent['idx']:06d}.npy")[:, :8000]
    s = X.label_seed(ent["label"]); I = ex.current(f, s)
    ra, rb, rc = a.run(I, s), b.run(I, s), c.run(I, s)
    same = all(np.array_equal(ra[k], rb[k]) for k in ("w", "w_last", "hid_counts", "in_counts"))
    print(ent["idx"], "cen=0 identical:", same, "| cen=1 w mean %.4f vs %.4f, w sd %.4f vs %.4f, hid Hz %.1f vs %.1f" % (
        rc["w"].mean(), ra["w"].mean(), rc["w"].std(), ra["w"].std(), rc["hid_counts"].mean()*1000/rc["T"], ra["hid_counts"].mean()*1000/ra["T"]))

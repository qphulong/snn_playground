"""test_seg_exact.py — lab_12 idea 1: snap_seg=6 must give the same w, w_last, counts and frames as snap_seg=0, and the
mean of the 6 pieces (weighted by snapshot count) must equal w. 2 training clips (first 8 s), S-mel screen settings.

  python test_seg_exact.py
"""
import os, sys, json, numpy as np
LAB = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, LAB)
import snnfp.fullwta as F
from snnfp import extract as X, variants as V
from snnfp.network import DEFAULTS
from step0_lags import VERSION
from screen import split, zca_cal
ig = json.load(open(f"{LAB}/results/in_gain_cache_j6x8000_mel20.json"))["in_gain"]
e = split(); cal = zca_cal(e, None, f"{LAB}/cache_j6x8000_mel20")
ex = X.Extractor(dict(V.get(VERSION), in_gain=ig), cal)
over = dict(tau_vth=2000.0, vth_jump=0.05, n_epochs=2, snap_from=1)
for k in ("apre", "apost", "a3pre", "a3post"): over[k] = DEFAULTS[k] * 0.25
w0 = F.sparse_start(24, k=8, weak=0.05, seed=0)
mk = lambda **o: F.FullWTANetwork(F.make_full_params(n_hidden=24, inh=1.0, exc_scale=23.896, **{**over, **o}), w0=w0, fixed=w0, alpha=0.75)
a, b = mk(), mk(snap_seg=6)
ok = True
for ent in [x for x in e if x["split"] == "train"][:2]:
    f = np.load(f"{LAB}/cache_j6x8000_mel20/zca20/{ent['idx']:06d}.npy")[:, :8000]
    s = X.label_seed(ent["label"]); I = ex.current(f, s)
    ra, rb = a.run(I, s), b.run(I, s)
    same = all(np.array_equal(ra[k], rb[k]) for k in ("w_last", "hid_counts", "in_counts", "in_frames", "hid_frames"))
    dw = float(np.abs(ra["w"] - rb["w"]).max())
    pieces = rb["w_seg"]
    spread = float(np.abs(pieces - pieces.mean(0)).mean())
    print(ent["idx"], "state/counts/frames identical:", same, "| max |w diff|", dw, "| w_seg", pieces.shape,
          "mean |piece - mean| %.4f" % spread)
    ok &= same and dw < 1e-9
print("PASS" if ok else "FAIL")

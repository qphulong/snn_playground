"""check_cache30.py — lab_08_cut_shuffle: the rebuilt cache_j6x8000 must reproduce lab_07 L30 input: input spike counts of the champion
network on a few clips equal the stored run runs/wta_L30_s0.npz (in_counts, final pass)."""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import wta_screen as S, wta_probe as WP
from screen import split, zca_cal
from snnfp import extract as X, variants as V
from snnfp.network import DEFAULTS
from snnfp.fullwta import sparse_start
from step0_lags import IN_GAIN, VERSION
S._W["cache"] = os.path.join(HERE, "cache_j6x8000", "zca20")
ents = split(); ex = X.Extractor(dict(V.get(VERSION), in_gain=IN_GAIN), zca_cal(ents))
z = np.load(os.path.join(HERE, "runs", "wta_L30_s0.npz"))
idx = list(z["idx"]); w0 = sparse_start(24)
net = WP.FullWTANetwork(WP.make_full_params(n_hidden=24, inh=1.0, exc_scale=23.89635856356416, tau_vth=2000.0, vth_jump=0.05,
      n_epochs=16, snap_from=8, **{k: DEFAULTS[k] * 0.25 for k in ("apre", "apost", "a3pre", "a3post")}), w0=w0, fixed=w0, alpha=0.75)
done = 0
for e in ents:
    f = S.feat_of(e)
    if f is None or e["idx"] not in idx:
        continue
    s = X.label_seed(e["label"]); r = net.run(ex.current(f, s), s); k = idx.index(e["idx"])
    print(e["idx"], f.shape[1], "T", z["T"][k], "in_counts equal", np.array_equal(r["in_counts"], z["in_counts"][k]),
          "| w max diff vs stored (float16)", float(np.abs(r["w"].reshape(80, 24) - z["Wraw"][k].astype(np.float64)).max()))
    done += 1
    if done == 4:
        break

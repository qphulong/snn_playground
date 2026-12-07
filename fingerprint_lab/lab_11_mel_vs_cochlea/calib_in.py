"""calib_in.py — lab_11: input-rate match. For a front-end cache, find the in_gain (multiplier on both encoder gains)
that gives the SAME mean input-layer rate as the cochlea cache at the screen's IN_GAIN, on the same 8 training clips
(screen.calibrate_in_gain: first 8 clean training clips, geometric bisection, Round 1 input LIF + noise).

  python calib_in.py FRONT_CACHE [COCH_CACHE]      e.g. cache_j6x8000_mel20  (default reference cache_j6x8000)
      -> results/in_gain_<FRONT_CACHE>.json  {in_gain, rate, target_rate, ...}
"""
import json
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import screen   # noqa: E402
from snnfp import extract as X, variants as V   # noqa: E402
from step0_lags import IN_GAIN, VERSION   # noqa: E402


def rate_fn(root, entries):
    cal = screen.zca_cal(entries, None, os.path.join(HERE, root))
    tr = [e for e in entries if e["split"] == "train" and not e["aug"]][:8]
    feats = [(np.load(os.path.join(HERE, root, "zca20", f"{e['idx']:06d}.npy")), X.label_seed(e["label"])) for e in tr]

    def rate(k):
        ex = X.Extractor({**V.get(VERSION), "in_gain": k}, cal)
        return float(np.mean([ex.net.run(ex.current(f, s), s)["in_counts"].mean() * 1000.0 / f.shape[1]
                              for f, s in feats]))
    return rate, cal


def main():
    front_root = sys.argv[1].rstrip("/")
    ref_root = sys.argv[2] if len(sys.argv) > 2 else "cache_j6x8000"
    entries = screen.split()
    ref_rate, _ = rate_fn(ref_root, entries)
    target = ref_rate(IN_GAIN)
    screen.log(f"[in] reference {ref_root} in_gain {IN_GAIN:.4f} -> input {target:.3f} Hz")
    rate, cal = rate_fn(front_root, entries)
    lo, hi = IN_GAIN / 4, IN_GAIN * 4
    r_lo, r_hi = rate(lo), rate(hi)
    assert r_lo < target < r_hi, (r_lo, target, r_hi)
    for _ in range(12):
        mid = (lo * hi) ** 0.5
        lo, hi = (mid, hi) if rate(mid) < target else (lo, mid)
    k = (lo * hi) ** 0.5
    r = rate(k)
    screen.log(f"[in] {front_root} ({cal.get('front', 'coch')}): in_gain {k:.4f} -> input {r:.3f} Hz "
               f"(target {target:.3f}; at the cochlea's {IN_GAIN:.4f}: {rate(IN_GAIN):.3f} Hz)")
    json.dump(dict(cache=front_root, front=cal.get("front", "coch"), in_gain=k, rate=r, target_rate=target,
                   ref_cache=ref_root, ref_in_gain=IN_GAIN, rate_at_ref_gain=rate(IN_GAIN)),
              open(os.path.join(HERE, "results", f"in_gain_{front_root}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()

"""test_delays.py — checks of the delay-tap network (lab_02 experiment 3), on cached screen clips.

  python test_delays.py [--ref <git rev>]     # default ref = HEAD

1. No taps = the network before taps, bit for bit: snnfp/network.py at <ref> (git show) vs the
   working copy with delays=(0,), every output array, on
     a. B_hz20_in20 (reset mode, 8 passes, zca20 input current)
     b. A_champ geometry on the same current (continuous mode, wrap, n_types 2)
     c. a stacked layer replaying a recorded raster (B2_hz20's l2x4 head)
2. A delay is a delay: one tap at d ms on raster R == no taps on R shifted d ms later (spikes
   past the end dropped), bit for bit (reset mode: the ring buffer starts empty every pass).
3. Taps run: B_hz20_in20 with delays (0, 20, 40, 80): weight image (16, 11, 40), finite, taps
   differ from each other.
"""
import argparse
import importlib.util
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from snnfp import extract as X, network as NW, variants as V   # noqa: E402

CACHE = os.path.join(HERE, "cache", "zca20")
# screen calibration of B_hz20_in20 (results/eval_B_hz20_in20.json meta)
IN_GAIN, EXC = 3.133962171418216, 2.3944493422401965


def ref_network(rev):
    src = subprocess.run(["git", "show", f"{rev}:./snnfp/network.py"], cwd=HERE, check=True,
                         capture_output=True, text=True).stdout
    d = tempfile.mkdtemp(prefix="netref_")
    path = os.path.join(d, "network_ref.py")
    open(path, "w").write(src)
    spec = importlib.util.spec_from_file_location("network_ref", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def same(a, b, what):
    for k in a:
        if k == "raster":
            ok = all(np.array_equal(x, y) for x, y in zip(a[k][:2], b[k][:2])) and a[k][2] == b[k][2]
        elif isinstance(a[k], np.ndarray):
            ok = a[k].shape == b[k].shape and np.array_equal(a[k], b[k])
        else:
            ok = a[k] == b[k]
        assert ok, f"{what}: '{k}' differs"
    print(f"  OK  {what}: {len(a)} outputs identical")


def currents(n=3):
    spec = dict(V.get("B_hz20_in20"), in_gain=IN_GAIN)
    from screen import zca_cal, split
    cal = zca_cal(split())
    ex = X.Extractor(spec, cal, EXC)
    files = sorted(os.listdir(CACHE))[:n]
    return spec, cal, [ex.current(np.load(os.path.join(CACHE, f)), 1000 + k) for k, f in enumerate(files)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default="HEAD")
    a = ap.parse_args()
    ref = ref_network(a.ref)
    spec, cal, Is = currents()
    net_b = dict(spec["net"], exc_scale=EXC)
    champ = dict(V.get("A_champ")["net"], n_bands=20, n_types=4, exc_scale=EXC)

    print("1. no taps == the network at", a.ref)
    for tag, kw in (("a. B_hz20_in20, reset", net_b), ("b. A_champ geometry, continuous", champ)):
        new, old = NW.Network(NW.make_params(**kw)), ref.Network(ref.make_params(**kw))
        for k, I in enumerate(Is):
            same(new.run(I, 7 + k, record=True), old.run(I, 7 + k, record=True), f"{tag}, clip {k}")
    l1 = NW.Network(NW.make_params(**net_b))
    head = [h for h in V.get("B2_hz20")["l2"] if h["name"] == "l2x4"][0]
    sp2 = dict(spec, l2=[head])
    kw2 = {k: v for k, v in vars(X.l2_params(sp2, head, 2.28)).items()
           if k not in ("n_in", "n_hidden", "cap_exc", "n_taps", "n_pre")}
    kw2_ref = {k: v for k, v in kw2.items() if k != "delays"}
    rasters = []
    for k, I in enumerate(Is):
        r = l1.run(I, 7 + k)
        rasters.append(X.record_l1(l1, I, r, 7 + k)["raster"])
        same(NW.Network(NW.make_params(**kw2)).run(None, 11 + k, raster=rasters[-1]),
             ref.Network(ref.make_params(**kw2_ref)).run(None, 11 + k, raster=rasters[-1]),
             f"c. stacked l2x4 on a raster, clip {k}")

    print("2. one tap at d ms == the raster shifted d ms")
    for d in (1, 7, 40):
        for k, (ptr, ids, T) in enumerate(rasters[:2]):
            per = np.diff(ptr)
            t_of = np.repeat(np.arange(T), per)
            keep = t_of + d < T
            ptr_s = np.zeros(T + 1, np.int64)
            np.add.at(ptr_s, t_of[keep] + d + 1, 1)
            shifted = (np.cumsum(ptr_s), ids[keep].astype(np.int32), T)
            tap = NW.Network(NW.make_params(**{**kw2, "delays": (d,)})).run(None, 3, raster=(ptr, ids, T))
            ref_s = NW.Network(NW.make_params(**kw2)).run(None, 3, raster=shifted)
            for key in ("w", "w_last", "w_inh", "hid_counts", "hid_frames"):
                assert np.array_equal(tap[key], ref_s[key]), f"delay {d}, clip {k}: '{key}' differs"
            print(f"  OK  delay {d:2d} ms, clip {k}: weights, inhibition, hidden spikes identical")

    print("3. four taps (0, 20, 40, 80 ms)")
    exd = X.Extractor(dict(spec, net=dict(spec["net"], delays=(0, 20, 40, 80))), cal, EXC)
    fp = exd.fingerprint(Is[0], 5)
    W = fp["weights"].astype(np.float32)
    assert W.shape == (16, 11, 40) and np.isfinite(W).all(), W.shape
    taps = W.reshape(4, 4, 11, 40)
    diff = [float(np.abs(taps[k] - taps[0]).mean()) for k in range(1, 4)]
    assert min(diff) > 0, diff
    hz = fp["hid_counts"].mean() * 1000 / fp["T"]
    print(f"  OK  weights {W.shape}, mean |tap k - tap 0| {np.round(diff, 5).tolist()}, "
          f"hidden {hz:.1f} Hz at the no-tap exc_scale (not recalibrated)")
    print("ALL OK")


if __name__ == "__main__":
    main()

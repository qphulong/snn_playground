"""Tests for spike_encodings.py (run: venv/bin/python test_encodings.py)."""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import json                                               # noqa: E402
import subprocess                                         # noqa: E402
import tempfile                                           # noqa: E402
from pathlib import Path                                  # noqa: E402

from spike_encodings import (ENCODINGS, drives, fit_zca40, lif_counts, mel80, pack4,  # noqa: E402
                             spikes, unpack4)
from snnfp import audio                                   # noqa: E402
from snnfp.network import Network, make_params           # noqa: E402

LAB02 = os.path.join(HERE, "..", "lab_02")
VOX1 = os.path.join(HERE, "..", "..", "datasets", "vox1", "dev_01")
PY = sys.executable


def vox1_clips(n, max_ms=8000):
    """First n decodable vox1 dev_01 clips (test data only; never used for calibration)."""
    out = []
    for f in sorted(Path(VOX1).rglob("*.m4a")):
        s = audio.load(str(f), max_ms)
        if s is not None:
            out.append(s)
        if len(out) == n:
            return out
    return out


def make_test_cal():
    """Test-only calibration: the shipped zca20, a zca40 fit on 16 vox1 clips, unit gains."""
    j = json.load(open(os.path.join(HERE, "calibration", "calibration_B_hz20_in20.json")))["zca"]
    z20 = dict(mu=np.array(j["mu"]), W=np.array(j["W"]), gains=j["gains"])
    g = dict(zca40_sust=dict(sust=1.0), zca40_on=dict(sust=1.0, onset=10.0), gamma40=dict(sust=1.0, onset=10.0),
             mel80_rate=dict(sust=1.0), delta40=dict(step=0.05))
    return dict(zca20=z20, zca40=fit_zca40(vox1_clips(16)), gains=g)


_CAL = {}


def CAL():
    if not _CAL:
        _CAL.update(make_test_cal())
    return _CAL


def test_lif_matches_network():
    """Bit-exact against the lab_02 network's input layer for the same current."""
    rng = np.random.default_rng(0)
    I = (rng.random((80, 3000)) * 0.08).astype(np.float32)
    net = Network(make_params(n_bands=20, n_types=4, hpb=2, R=5, wrap=False, n_epochs=1))
    r = net.run(I, 0, frame_ms=10)
    c = lif_counts(I, 10)
    assert c.sum() > 0
    assert (c.sum(1) == r["in_counts"]).all() and (c == r["in_frames"]).all()


def test_pack4_roundtrip_and_clips():
    c = np.random.default_rng(1).integers(0, 20, (7, 80))
    assert pack4(c).shape == (7, 40) and pack4(c).dtype == np.uint8
    assert (unpack4(pack4(c)) == np.minimum(c, 15)).all()


def test_zca20_4t_equals_lab02_extractor():
    """Candidate 1 = the SNN's own input: lab_02 Extractor(B_hz20_in20, shipped json).current."""
    sig = vox1_clips(1)[0]
    with tempfile.TemporaryDirectory() as td:
        np.save(f"{td}/sig.npy", sig)
        code = ("import json, numpy as np\nfrom snnfp import extract as X, variants as V\n"
                "c = json.load(open('calibration/calibration_B_hz20_in20.json'))['zca']\n"
                "z = dict(mu=np.array(c['mu']), W=np.array(c['W']), gains=c['gains'])\n"
                "ex = X.Extractor(V.get('B_hz20_in20'), z)\n"
                f"s = np.load('{td}/sig.npy')\n"
                f"np.save('{td}/I.npy', ex.current(ex.features(s), 5))\n")
        subprocess.run([PY, "-c", code], cwd=LAB02, check=True)
        I = np.load(f"{td}/I.npy")
    assert np.array_equal(spikes(sig, CAL(), 5)["zca20_4t"], lif_counts(I, 10))


def test_shapes_and_layout():
    sig = vox1_clips(1)[0]
    out = spikes(sig, CAL(), 0)
    F = len(sig) / 160
    assert set(out) == set(ENCODINGS)
    assert all(v.shape == (80, out["zca20_4t"].shape[1]) and v.dtype == np.uint16 for v in out.values())
    assert abs(out["zca20_4t"].shape[1] - F) <= 1
    m = mel80(sig)
    assert m.shape[1] == 80 and m.dtype == np.uint8 and abs(m.shape[0] - F) <= 1


def test_drives_nonnegative_and_deterministic():
    sig = vox1_clips(1)[0]
    d1, d2 = drives(sig, CAL()), drives(sig, CAL())
    assert set(d1) == set(ENCODINGS)
    for k in d1:
        assert np.array_equal(d1[k], d2[k]), k
        if k != "delta40":                       # delta40 returns the log-energy signal itself
            assert d1[k].shape[0] == 80 and (d1[k] >= 0).all(), k
    assert d1["delta40"].shape[0] == 40


def test_spikes_seeded():
    sig = vox1_clips(1)[0]
    a, b, c = spikes(sig, CAL(), 3), spikes(sig, CAL(), 3), spikes(sig, CAL(), 4)
    assert all(np.array_equal(a[k], b[k]) for k in a)
    assert not np.array_equal(a["zca20_4t"], c["zca20_4t"])      # the 1 ms noise follows the seed
    assert np.array_equal(a["delta40"], c["delta40"])            # delta has no noise


def _lif_reference(I, bin_ms):
    """The original numpy loop (kept as the reference for the compiled one)."""
    N, T = I.shape
    v, a, last = np.zeros(N), np.zeros(N), np.full(N, -10 ** 9, np.int64)
    out = np.zeros((N, -(-T // bin_ms)), np.uint16)
    for t in range(T):
        v = v + (1 / 40.0) * (-v - a) + 1.0 * I[:, t]
        a -= (1 / 100.0) * a
        s = (v > 1.0) & ((t - last) >= 2)
        v[s] = 0.0; a[s] += 1.0; last[s] = t; out[s, t // bin_ms] += 1
    return out


def _delta_reference(x, step, bin_ms):
    C, T = x.shape
    ref = x[:, 0].astype(np.float64).copy()
    out = np.zeros((2 * C, -(-T // bin_ms)), np.uint16)
    for t in range(T):
        d = x[:, t] - ref
        up = np.floor(np.maximum(d, 0) / step).astype(np.int64)
        dn = np.floor(np.maximum(-d, 0) / step).astype(np.int64)
        ref += (up - dn) * step
        out[0::2, t // bin_ms] += up.astype(np.uint16)
        out[1::2, t // bin_ms] += dn.astype(np.uint16)
    return out


def test_compiled_generators_equal_reference_and_fast():
    import time
    from spike_encodings import delta_counts
    rng = np.random.default_rng(2)
    I = (rng.random((400, 8000)) * 0.08).astype(np.float32)
    x = np.cumsum(rng.standard_normal((40, 8000)).astype(np.float32) * 0.05, axis=1)
    lif_counts(I[:, :20], 10); delta_counts(x[:, :20], 0.1, 10)          # compile
    t0 = time.time(); c = lif_counts(I, 10); t_lif = time.time() - t0
    t0 = time.time(); d = delta_counts(x, 0.1, 10); t_dl = time.time() - t0
    assert np.array_equal(c, _lif_reference(I, 10))
    assert np.array_equal(d, _delta_reference(x, 0.1, 10))
    assert t_lif < 0.1 and t_dl < 0.05, (t_lif, t_dl)


if __name__ == "__main__":
    names = sys.argv[1:] or sorted(k for k in dict(globals()) if k.startswith("test_"))
    for k in names:
        globals()[k]()
        print("PASS", k, flush=True)
    print(f"{len(names)} passed")

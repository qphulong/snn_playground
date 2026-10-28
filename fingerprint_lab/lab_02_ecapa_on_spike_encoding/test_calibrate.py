"""Tests for calibrate.py (run: venv/bin/python test_calibrate.py [test_name])."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from calibrate import _calibrate_clips, calibrate          # noqa: E402
from spike_encodings import ENCODINGS                    # noqa: E402
from test_encodings import vox1_clips                    # noqa: E402


def test_calibrate_refuses_vox1():
    try:
        calibrate("/kaggle/input/vox1-voices/dev_01")
    except ValueError as e:
        assert "vox1" in str(e)
    else:
        raise AssertionError("calibrate accepted a vox1 root")


def test_calibrate_hits_target():
    sigs = vox1_clips(4)                                 # test data only
    c = _calibrate_clips(sigs, n_rate=4, target_hz=20.0)
    assert set(c["achieved_hz"]) == set(ENCODINGS)
    for name, rates in c["achieved_hz"].items():
        if name == "zca20_4t":                           # the SNN's gains, reported only
            continue
        for t, hz in rates.items():
            assert 19.0 <= hz <= 21.0, (name, t, hz)
    assert c["zca20"]["gains"] == c["gains"]["zca20_4t"]


if __name__ == "__main__":
    names = sys.argv[1:] or sorted(k for k in dict(globals()) if k.startswith("test_"))
    for k in names:
        globals()[k]()
        print("PASS", k, flush=True)
    print(f"{len(names)} passed")

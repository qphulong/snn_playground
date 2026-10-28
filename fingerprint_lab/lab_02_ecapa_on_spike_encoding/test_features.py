"""Tests for features.py (run: venv/bin/python test_features.py [test_name])."""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from spike_encodings import ENCODINGS, unpack4            # noqa: E402
from test_encodings import VOX1, vox1_clips              # noqa: E402

PY = sys.executable
ROOT_NAME = "vox2-voices-200person-shard09"              # -> prefix vox2_s09__


def make_root(td):
    """A tiny shard: 2 speakers x 2 sessions of real vox1 clips (symlinks), plus a 0.6 s and a
    0.3 s wav in a third speaker's session."""
    root = Path(td) / ROOT_NAME
    files = sorted(Path(VOX1).rglob("*.m4a"))
    for k, f in enumerate(files[:8]):
        d = root / f"idT{k // 4}" / f"sess{(k // 2) % 2}"
        d.mkdir(parents=True, exist_ok=True)
        (d / f.name).symlink_to(f)
    sig = vox1_clips(1)[0]
    d = root / "idS" / "short"
    d.mkdir(parents=True)
    sf.write(d / "a.wav", sig[:int(0.6 * 16000)], 16000)
    sf.write(d / "b.wav", sig[:int(0.3 * 16000)], 16000)
    return root


def run(root, out, *extra):
    r = subprocess.run([PY, os.path.join(HERE, "features.py"), "--corpus", "vox2", "--root", str(root),
                        "--out", str(out), "--aug-copies", "1", "--workers", "2", *extra],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    return r.stdout


def load(out, k):
    return np.load(os.path.join(out, f"vox2_s09__{k}.npy"))


_OUT = {}


def output():
    """Run features.py once on the tiny shard; reused by the tests."""
    if not _OUT:
        td = tempfile.mkdtemp()
        root = make_root(td)
        out = Path(td) / "out"
        _OUT.update(root=root, out=out, log=run(root, out))
    return _OUT


def test_rows_consistent():
    o = output()["out"]
    m = json.load(open(o / "vox2_s09__meta.json"))
    lab = load(o, "label")
    assert m["rows"] == len(lab) == m["jobs"] - 2                 # the 0.3 s clip x 2 copies has no row
    moff = load(o, "mel_off")
    assert len(moff) == m["rows"] + 1
    for e in ENCODINGS:
        off, x = load(o, f"{e}_off"), load(o, e)
        assert len(off) == m["rows"] + 1 and x.shape == (off[-1], 40) and x.dtype == np.uint8, e
        assert np.abs(np.diff(off) - np.diff(moff)).max() <= 1, e   # same rows, frame counts within a bin
    assert sorted(m["hz"]) == sorted(ENCODINGS) and all(v > 0 for v in m["hz"].values())
    aug = load(o, "aug_kind")
    assert (aug == "").sum() == (aug != "").sum()                  # each clean row has its copy


def test_short_clip_row():
    o = output()["out"]
    lab = list(load(o, "label"))
    assert "idS/short/a.wav" in lab and "idS/short/a.wav#aug1" in lab
    assert not any("b.wav" in x for x in lab)
    k = lab.index("idS/short/a.wav")
    off = load(o, "zca20_4t_off")
    assert off[k + 1] - off[k] >= 50                              # 0.6 s -> ~60 bins of 10 ms
    assert unpack4(load(o, "zca20_4t")[off[k]:off[k + 1]]).max() <= 15


def test_skip_finished():
    o = output()
    t0 = os.path.getmtime(o["out"] / "vox2_s09__meta.json")
    log = run(o["root"], o["out"])
    assert "done, skip" in log and os.path.getmtime(o["out"] / "vox2_s09__meta.json") == t0


def test_verify_ok_and_catches_damage():
    o = output()["out"]
    r = subprocess.run([PY, os.path.join(HERE, "verify_features.py"), str(o), "--no-totals", "--max-missing", "0.2", "--hz-range", "10", "40"],
                       capture_output=True, text=True)
    assert r.returncode == 0 and "ALL OK" in r.stdout, r.stdout + r.stderr
    off = load(o, "gamma40_off")
    bad = Path(tempfile.mkdtemp())
    for f in o.iterdir():
        (bad / f.name).symlink_to(f)
    (bad / "vox2_s09__gamma40_off.npy").unlink()
    np.save(bad / "vox2_s09__gamma40_off.npy", off[:-1])                # one row short
    r = subprocess.run([PY, os.path.join(HERE, "verify_features.py"), str(bad), "--no-totals", "--max-missing", "0.2", "--hz-range", "10", "40"],
                       capture_output=True, text=True)
    assert r.returncode == 1 and "gamma40" in r.stdout, r.stdout + r.stderr


if __name__ == "__main__":
    names = sys.argv[1:] or sorted(k for k in dict(globals()) if k.startswith("test_"))
    for k in names:
        globals()[k]()
        print("PASS", k, flush=True)
    print(f"{len(names)} passed")

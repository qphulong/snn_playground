"""Tests for the spike input kind of ceiling.py (run: venv/bin/python test_reader.py [test_name])."""
import json
import os
import subprocess
import sys
import tempfile

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ceiling as R                                        # noqa: E402
from spike_encodings import pack4, unpack4                 # noqa: E402

PY = sys.executable


def test_unpack_on_gpu_matches_unpack4():
    c = np.random.default_rng(0).integers(0, 16, (3 * 50, 80)).astype(np.uint8)
    q = pack4(c).reshape(3, 50, 40)
    x = R.Transform("spk").raw(torch.from_numpy(q))           # (B, 80, T)
    want = unpack4(pack4(c)).reshape(3, 50, 80).astype(np.float32).transpose(0, 2, 1)
    assert x.shape == (3, 80, 50) and np.array_equal(x.numpy(), want)


def fake_shards(td, enc="gamma40"):
    """Flat fake shards with a packed spike key, mel and the per-row files (2 train, 1 eval)."""
    rng = np.random.default_rng(1)
    for name, nspk, c in (("vox2_s01", 10, "a"), ("vox2_s02", 10, "b"), ("vox1_s01", 6, "e")):
        n = nspk * 12
        lens = rng.integers(80, 500, size=n)
        off = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
        np.save(f"{td}/{name}__{enc}.npy", pack4(rng.poisson(0.2, (off[-1], 80))))
        np.save(f"{td}/{name}__{enc}_off.npy", off)
        np.save(f"{td}/{name}__mel.npy", rng.integers(0, 256, (off[-1], 80)).astype(np.uint8))
        np.save(f"{td}/{name}__mel_off.npy", off)
        np.save(f"{td}/{name}__person.npy", np.array([f"id{c}{i // 12}" for i in range(n)]))
        np.save(f"{td}/{name}__session.npy", np.array([f"s{(i // 3) % 4}" for i in range(n)]))
        json.dump({}, open(f"{td}/{name}__meta.json", "w"))


def train(td, out, epochs, resume=None, inp="spk:gamma40"):
    cmd = [PY, os.path.join(HERE, "ceiling.py"), "--input", inp, "--train", f"{td}/vox2_s*__meta.json",
           "--eval", f"{td}/vox1_s*__meta.json", "--out", out, "--cpu", "--batch", "16", "--C", "32",
           "--steps", "3", "--epochs", str(epochs)] + (["--resume", resume] if resume else [])
    r = subprocess.run(cmd, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-1500:] + r.stderr[-1500:]
    return r.stdout


def test_spikes_train_resume():
    td = tempfile.mkdtemp()
    fake_shards(td)
    train(td, f"{td}/o1", 1)
    log = train(td, f"{td}/o2", 2, resume=f"{td}/o1")
    assert "resume from" in log and "ep 1:" in log and "ep 0:" not in log
    h = json.load(open(f"{td}/o2/history_spk_gamma40.json"))
    assert [r["epoch"] for r in h["history"]] == [0, 1] and h["input"] == "spk:gamma40"
    ck = torch.load(f"{td}/o2/ckpt_spk_gamma40.pt", weights_only=False)
    assert ck["tf_std"].shape == (80,) and (ck["tf_std"] > 0).all()          # fixed standardisation saved


if __name__ == "__main__":
    names = sys.argv[1:] or sorted(k for k in dict(globals()) if k.startswith("test_"))
    for k in names:
        globals()[k]()
        print("PASS", k, flush=True)
    print(f"{len(names)} passed")

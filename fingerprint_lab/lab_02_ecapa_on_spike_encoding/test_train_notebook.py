"""Test the GPU notebook's shard search on fake mounted datasets (run: venv/bin/python test_train_notebook.py)."""
import glob
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_train_notebook as B                          # noqa: E402


def fake_input(root):
    """Spike dataset (spikes + mel, all 12 shards) and the ceiling dataset (zca + k=2 mel, 31 + 7)."""
    sp, ce = f"{root}/datasets/qphulong/spike-enc", f"{root}/datasets/qphulong/vox1and2-fingerprints-tripletstdp"
    for d, keys, n2 in ((sp, ("gamma40", "mel"), 5), (ce, ("zca", "mel"), 31)):
        os.makedirs(d)
        for c, n in (("vox2", n2), ("vox1", 7)):
            for s in range(1, n + 1):
                for k in keys + ("meta",):
                    open(f"{d}/{c}_s{s:02d}__{k}.{'json' if k == 'meta' else 'npy'}", "w").close()
    return sp, ce


def config_cell(inputs):
    kd = B.build(inputs, ["qphulong/spike-enc"], True, 10, "phlongquan")
    nb = json.load(open(os.path.join(kd, "ann-backend-triplet-fingerprints.ipynb")))
    return "".join(nb["cells"][3]["source"])


def test_each_input_finds_its_dataset():
    root = tempfile.mkdtemp()
    sp, ce = fake_input(root)
    g = dict(os=os, glob=glob, T_START=0.0)
    exec(config_cell(["spk:gamma40", "mel80", "zca80"]).replace("INPUT_ROOT = '/kaggle/input'", f"INPUT_ROOT = {root!r}"), g)
    S = g["SHARDS"]
    assert S["spk:gamma40"][0].startswith(sp) and S["mel80"][0].startswith(sp)   # mel: all 8 picks
    assert S["zca80"][0].startswith(ce) and S["zca80"][0].endswith("vox2_s0[1-5]__meta.json")
    assert len(glob.glob(S["zca80"][0])) == 5                                    # only s01-05 of 31


if __name__ == "__main__":
    test_each_input_finds_its_dataset()
    print("PASS test_each_input_finds_its_dataset\n1 passed")

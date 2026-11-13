"""fix_exc.py — after the Kaggle smoke: write the exc_scale it computed into shipped calibration files.

lab_03 lesson: the calibration bisection's last step can flip between Kaggle CPUs, so every session of a launch must use
one value. Reads calibration_<version>.json from the smoke output, keeps the shipped input constants, writes exc_scale.

  python fix_exc.py <smoke output dir> F_sparse24_s1 F_sparse24_s2   -> calibration/exc_fixed/calibration_<version>.json
  python fix_exc.py <dir> --to exc_w3 F_sparse24 ...                  -> calibration/exc_w3/ (lab_06: 15 s windows)
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
args = sys.argv[2:]
to = "exc_fixed"
if "--to" in args:
    k = args.index("--to")
    to = args[k + 1]
    del args[k:k + 2]
os.makedirs(os.path.join(HERE, "calibration", to), exist_ok=True)
for v in args:
    got = json.load(open(os.path.join(sys.argv[1], f"calibration_{v}.json")))
    c = json.load(open(os.path.join(HERE, "calibration", f"calibration_{v}.json")))
    assert got["zca"] == c["zca"] and got["in_gain"] == c["in_gain"], f"{v}: input constants differ from the shipped ones"
    assert got["exc_scale"], f"{v}: no exc_scale in the smoke output"
    c.update(exc_scale=got["exc_scale"], drive_hz=got["drive_hz"], exc_note="fixed from the Kaggle smoke")
    p = os.path.join(HERE, "calibration", to, f"calibration_{v}.json")
    json.dump(c, open(p, "w"))
    print(v, "exc_scale", c["exc_scale"], "->", p)

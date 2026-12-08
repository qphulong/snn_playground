"""test_waves11.py — lab_11 5-wave split check: the waves (snn / zca / mel0 / mel1 / mel2) of one shard together hold
exactly what the one-pass run (--wave all) writes: same fingerprints, same rows, same frames byte for byte.

  for w in all snn zca mel0 mel1 mel2: fullscale.py ... --ecapa --thirds --wave $w --out <dir>/$w
  python test_waves11.py <dir>
"""
import glob
import json
import os
import sys

import numpy as np


def ec(d, tag):
    f = glob.glob(os.path.join(d, tag, f"{'ecapa' if tag == 'all' else 'ecapa-' + tag}__*"))
    assert len(f) == 1, (d, tag, f)
    return f[0]


def frames(e, key):
    a, o = np.load(f"{e}/{key}.npy"), np.load(f"{e}/{key}_off.npy")
    return [a[o[i]:o[i + 1]] for i in range(len(o) - 1)]


def main(d):
    bad = []
    for f in sorted(glob.glob(os.path.join(d, "all", "fp_*.npz"))):
        a, b = np.load(f), np.load(os.path.join(d, "snn", os.path.basename(f)))
        for k in a.files:
            if k != "meta_json" and not np.array_equal(a[k], b[k]):
                bad.append(f"snn {os.path.basename(f)} {k}")
    A = ec(d, "all")
    lab = np.load(f"{A}/label.npy")
    Z = ec(d, "zca")
    for k in ("label", "person", "session", "aug_kind", "third", "zca", "zca_off"):
        if not np.array_equal(np.load(f"{A}/{k}.npy"), np.load(f"{Z}/{k}.npy")):
            bad.append(f"zca {k}")
    mel = dict(zip(lab, frames(A, "mel")))
    th = dict(zip(lab, np.load(f"{A}/third.npy")))
    n = 0
    copies = sorted({int(x.split('#aug')[1]) if '#aug' in x else 0 for x in lab})      # vox1: clean only
    for c in copies:
        M = ec(d, f"mel{c}")
        lc = np.load(f"{M}/label.npy")
        want = [x for x in lab if (int(x.split("#aug")[1]) if "#aug" in x else 0) == c]
        if lc.tolist() != want:
            bad.append(f"mel{c} rows")
            continue
        for x, m, t in zip(lc, frames(M, "mel"), np.load(f"{M}/third.npy")):
            n += 1
            if not np.array_equal(m, mel[x]) or t != th[x]:
                bad.append(f"mel{c} {x}")
        if os.path.exists(f"{M}/zca.npy") or os.path.exists(f"{Z}/mel.npy"):
            bad.append("a wave wrote frames it should not")
        meta = json.load(open(f"{M}/meta.json"))
        if meta["rows"] != len(want) or meta["wave"] != f"mel{c}":
            bad.append(f"mel{c} meta")
    if n != len(lab):
        bad.append(f"mel waves hold {n} rows, one-pass {len(lab)}")
    print(f"{len(lab)} rows: " + ("ALL EQUAL" if not bad else f"DIFFER {bad}"))
    return not bad


if __name__ == "__main__":
    sys.exit(0 if main(sys.argv[1]) else 1)

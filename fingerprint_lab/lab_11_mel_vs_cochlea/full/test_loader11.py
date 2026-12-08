"""test_loader11.py — lab_11: ecapa10.py's loader sees the same training data from the 5-wave upload layout
(<part>-mel0/1/2__ and <part>-zca__ prefixes, one window's rows in 3 prefixes) as from the one-pass layout
(ecapa__<corpus>__<part>/ with every row and both frame kinds): same rows, same frames per label, same speakers, and
the same rows per epoch for every epoch draw (per-session sampling = ann_backend.epoch_rows, matched by label).

  python test_loader11.py <flat upload dir> <one-pass ecapa folder glob>
"""
import glob
import sys

import numpy as np

import ecapa10 as E


def bank(pattern, key):
    return E.Bank([m[:-len("meta.json")] for m in glob.glob(pattern)], key)


def same(a, b, key, seeds=range(5)):
    bad = []
    ia, ib = {x: i for i, x in enumerate(a.lbl)}, {x: i for i, x in enumerate(b.lbl)}
    if set(ia) != set(ib) or a.n != b.n:
        return [f"{key}: rows differ ({a.n} vs {b.n})"]
    for x in ia:
        i, j = ia[x], ib[x]
        if not np.array_equal(a.whole(i, 10**9), b.whole(j, 10**9)) or a.pid[i] != b.pid[j] or a.ses[i] != b.ses[j]:
            bad.append(f"{key}: row {x}")
    ya, yb = E.codes(a.pid)[0], E.codes(b.pid)[0]
    if any(ya[ia[x]] != yb[ib[x]] for x in ia):
        bad.append(f"{key}: speaker codes")
    ta, tb = E.window_table(a.lbl), E.window_table(b.lbl)
    for s in seeds:
        ra = E.epoch_rows(ta, 2, np.random.default_rng(s))
        rb = E.epoch_rows(tb, 2, np.random.default_rng(s))
        if a.lbl[ra].tolist() != b.lbl[rb].tolist():
            bad.append(f"{key}: epoch draw {s}")
    return bad


def main(flat, onepass):
    bad = []
    for key, pat in (("mel", f"{flat}/vox2_*-mel?__meta.json"), ("zca", f"{flat}/vox2_*-zca__meta.json")):
        a, b = bank(pat, key), bank(f"{onepass}/meta.json", key)
        bad += same(a, b, key)
        print(key, a.n, "rows from", len(glob.glob(pat)), "prefixes vs", b.n, "one-pass")
    print("SAME TRAINING DATA" if not bad else f"DIFFER {bad[:10]}")
    return not bad


if __name__ == "__main__":
    sys.exit(0 if main(sys.argv[1], sys.argv[2]) else 1)

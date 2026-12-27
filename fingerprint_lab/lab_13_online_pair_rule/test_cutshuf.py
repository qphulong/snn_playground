"""test_cutshuf.py — lab_08_cut_shuffle checks before the screen (champion F_sparse24 settings, 2 training clips, 16 passes):
  1. today's kernel with every option at its default = lab_07's kernel (git e1b556a), bit for bit
     (w snapmean, w_last, hidden and input counts);
  2. pass_order=cutshuf n_cut=1 = the default, bit for bit;
  3. cutshuf n_cut 4 / 64: each pass plays a reordering of the clip's own frames (same multiset of columns, same
     length), different between passes, and the network result differs from the default.

  python test_cutshuf.py
"""
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
REF = "e1b556a"


def old_package():
    d = tempfile.mkdtemp(prefix="snnfp_ref_")
    pkg = os.path.join(d, "snnfp_ref")
    os.makedirs(pkg)
    for f in ("__init__.py", "network.py", "fullwta.py"):
        src = subprocess.run(["git", "show", f"{REF}:fingerprint_lab/lab_07/snnfp/{f}"], cwd=HERE,
                             capture_output=True, text=True, check=True).stdout
        open(os.path.join(pkg, f), "w").write(src.replace("@njit(cache=True", "@njit(cache=False"))
    sys.path.insert(0, d)
    import snnfp_ref.fullwta as F
    return F


def run(F, ex, clips, over):
    w0 = F.sparse_start(24)
    P = F.make_full_params(n_hidden=24, inh=1.0, exc_scale=22.597, **over)
    net = F.FullWTANetwork(P, w0=w0, fixed=w0, alpha=0.75)
    out = []
    for f, s in clips:
        r = net.run(ex.current(f, s), s)
        out.append([r[k] for k in ("w", "w_last", "hid_counts", "in_counts")])
    return out


def same(a, b):
    return all(np.array_equal(x, y) for ra, rb in zip(a, b) for x, y in zip(ra, rb))


def main():
    from screen import split, zca_cal
    from snnfp import extract as X, variants as V, fullwta as Fnew
    from snnfp.network import DEFAULTS
    from step0_lags import IN_GAIN, VERSION
    import wta_screen as S
    ents = split()
    ex = X.Extractor(dict(V.get(VERSION), in_gain=IN_GAIN), zca_cal(ents))
    clips = [(S.feat_of(e), X.label_seed(e["label"])) for e in [x for x in ents if x["split"] == "train" and not x["aug"]][:2]]
    over = dict(tau_vth=2000.0, vth_jump=0.05, n_epochs=16, snap_from=8,
                **{k: DEFAULTS[k] * 0.25 for k in ("apre", "apost", "a3pre", "a3post")})
    new = run(Fnew, ex, clips, over)
    ok1 = same(new, run(old_package(), ex, clips, over))
    print("1. default = lab_07 kernel", REF, ":", ok1)
    ok2 = same(new, run(Fnew, ex, clips, dict(over, pass_order="cutshuf", n_cut=1)))
    print("2. cutshuf n_cut 1 = default :", ok2)

    # 3. the reordering itself, through the kernel's own play(): capture what each pass plays
    import snnfp.network as N
    ok3 = True
    I, s = ex.current(*clips[0]), clips[0][1]
    T = I.shape[1]
    key = np.lexsort(I)                                       # canonical column order of the clip
    for n in (4, 64):
        played = []
        orig = N._segment
        def spy(I_e, T_e, *a, **k):
            played.append(np.array(I_e))
            return orig(I_e, T_e, *a, **k)
        N._segment = spy
        try:
            r = run(Fnew, ex, clips[:1], dict(over, pass_order="cutshuf", n_cut=n))
        finally:
            N._segment = orig
        perm_ok = all(p.shape == I.shape and np.array_equal(p[:, np.lexsort(p)], I[:, key]) for p in played)
        differ = len({p.tobytes() for p in played}) == len(played)
        changed = not np.array_equal(r[0][0], new[0][0])
        print(f"3. n_cut {n}: {len(played)} passes, each a reordering of the clip {perm_ok}, all passes different "
              f"{differ}, weights differ from default {changed}")
        ok3 = ok3 and perm_ok and differ and changed and len(played) == over["n_epochs"]
    ok = ok1 and ok2 and ok3
    print("ALL OK" if ok else "FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

"""test_fronts.py — lab_11 smoke checks of the new front ends (small, local, a few minutes).

  1. cochlea path unchanged: zca_features with the stored cochlea calibration = lab_01's cache/zca20 (3 clips, bit for bit)
  2. gtfft20 weights = |FFT|^2 of the cochlea filterbank's own impulse response (max rel error)
  3. per front end, on the 8 input-rate calibration clips (5 s, scratch cache): calibration stored with its front,
     drive shape = cochlea's, in_gain matching (calib_in.rate_fn) reaches the cochlea's input rate,
     one F_sparse24 2-pass run on a clip gives a finite fingerprint and a hidden rate
  python test_fronts.py SCRATCH_DIR
"""
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import screen   # noqa: E402
import calib_in   # noqa: E402
from snnfp import audio, encoders as E, extract as X, variants as V   # noqa: E402
from step0_lags import IN_GAIN, VERSION   # noqa: E402


def main():
    scratch = sys.argv[1]
    entries = screen.split()
    # 1
    cal0 = screen.zca_cal(entries)
    for e in [x for x in entries if not x["aug"]][:3]:     # augmented copies need the babble pool (build_cache checks those)
        sig = audio.load(e["wav_path"], 5000)          # lab_01 cache = clips cut at 5 s
        a = E.zca_features(sig, cal0).astype(np.float16)
        b = np.load(os.path.join(HERE, "cache", "zca20", f"{e['idx']:06d}.npy"))
        print(f"[1] clip {e['idx']} cochlea drive = lab_01 cache: {a.shape == b.shape and np.array_equal(a, b)}")
    # 2
    imp = np.zeros(32000); imp[0] = 1.0
    Hfb = np.abs(np.fft.rfft(E.filterbank(imp), axis=1)) ** 2
    fi, f = np.fft.rfftfreq(32000, 1 / 16000), np.fft.rfftfreq(512, 1 / 16000)
    Hi = np.stack([np.interp(f, fi, h) for h in Hfb])
    print(f"[2] gtfft20 weights vs impulse response: max rel err {np.max(np.abs(E._gt_weights() - Hi)) / Hi.max():.2e}")
    # 3
    tr = [e for e in entries if e["split"] == "train" and not e["aug"]][:8]
    for front in ("coch", "mel20", "mel80p", "gtfft20"):
        root = os.path.join(scratch, f"c_{front}")
        os.makedirs(os.path.join(root, "zca20"), exist_ok=True)
        if front == "coch" and not os.path.exists(os.path.join(root, "zca20_cal.npz")):
            os.symlink(os.path.join(HERE, "cache", "zca20_cal.npz"), os.path.join(root, "zca20_cal.npz"))
        screen.CACHE = root
        screen.MAX_MS = 5000
        cal = screen.zca_cal(entries, front)
        screen.build_cache(tr, encs=("zca20",), front=front)
        cal2 = screen.zca_cal(entries, None, root)
        f0 = np.load(os.path.join(root, "zca20", f"{tr[0]['idx']:06d}.npy"))
        print(f"[3] {front}: stored front {cal2.get('front', 'coch')}, gains {cal['gains']}, drive {f0.shape} "
              f"mean {f0.astype(float).mean():.4f}")
        rate, _ = calib_in.rate_fn(root, entries)
        print(f"[3] {front}: input rate at the cochlea's in_gain {IN_GAIN:.3f}: {rate(IN_GAIN):.3f} Hz")
    # in_gain match for one front against the coch scratch cache (calib_in's bisection, fewer steps)
    ref, _ = calib_in.rate_fn(os.path.join(scratch, "c_coch"), entries)
    target = ref(IN_GAIN)
    rate, cal = calib_in.rate_fn(os.path.join(scratch, "c_mel20"), entries)
    lo, hi = IN_GAIN / 4, IN_GAIN * 4
    for _ in range(8):
        mid = (lo * hi) ** 0.5
        lo, hi = (mid, hi) if rate(mid) < target else (lo, mid)
    k = (lo * hi) ** 0.5
    print(f"[3] mel20 in_gain match: {k:.4f} -> {rate(k):.3f} Hz (cochlea {target:.3f} Hz)")
    # one 2-pass F_sparse24 run on one clip with the mel20 drive (wta_screen's network, exc = lab_08's seed 0)
    import wta_probe as WP
    from snnfp.fullwta import sparse_start
    from snnfp.network import DEFAULTS
    over = dict(tau_vth=2000.0, vth_jump=0.05, n_epochs=2, snap_from=1)
    for kk in ("apre", "apost", "a3pre", "a3post"):
        over[kk] = DEFAULTS[kk] * 0.25
    w0 = sparse_start(24, k=8, weak=0.05, seed=0)
    net = WP.FullWTANetwork(WP.make_full_params(n_hidden=24, inh=1.0, exc_scale=23.89635856356416, **over), w0=w0,
                            fixed=w0, alpha=0.75)
    ex = X.Extractor(dict(V.get(VERSION), in_gain=k), cal)
    feat = np.load(os.path.join(scratch, "c_mel20", "zca20", f"{tr[0]['idx']:06d}.npy"))
    s = X.label_seed(tr[0]["label"])
    r = net.run(ex.current(feat, s), s)
    print(f"[3] mel20 F_sparse24 2-pass: w finite {np.isfinite(r['w']).all()}, hidden {r['hid_counts'].mean() * 1000 / r['T']:.2f} Hz, "
          f"input {r['in_counts'].mean() * 1000 / r['T']:.2f} Hz")


if __name__ == "__main__":
    main()

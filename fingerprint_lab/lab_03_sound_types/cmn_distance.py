"""cmn_distance.py — lab_03 experiment 3: does per-clip, per-band mean normalisation of the zca20 input
(CMN) take the recording session out of the STDP weights?

Experiment 2: same speaker / other session = 0.85 of the different-speaker distance, for the weights
AND the plain input rates. The zca20 encoder removes only one number per clip (dB minus the clip's
99th percentile), so a channel's per-band colouring (a constant offset per band in dB) shifts each
band's ON / OFF rates for the whole clip, and STDP copies it.

Change (only this): coch20_dbn subtracts each band's mean over the clip (cepstral-mean-style), then
the usual global mean + ZCA. Everything downstream is re-calibrated the same way as the screen:
ZCA + sust / onset gains (calibrate_zca, same 64 training clips), in_gain -> input 20 Hz and
exc_scale -> hidden 20 Hz (same 8 training clips). Same B_hz20_in20 network and schedule.

Same 1600 clean screen test clips + 800 noise reruns and the same pair levels as experiment 2 step 1
(content_vs_speaker.py), features recomputed from the audio. Compare with
results/content_vs_speaker_step1.json (no CMN): weights noise 0.082 / sess 0.518 / spk 0.851.
Success: spk clearly below 0.851 (cross-session closer) while noise stays small.

  python cmn_distance.py          # -> results/cmn_distance.json
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json
import math
import multiprocessing as mp
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from snnfp import audio, encoders as E, extract as X, variants as V   # noqa: E402
from snnfp.network import calibrate_exc_scale   # noqa: E402
from content_vs_speaker import NOISE_OFF, levels, show, log   # noqa: E402
from step0_lags import VERSION   # noqa: E402

MAX_MS, CAL_CLIPS = 8000, 64
_orig_dbn = E.coch20_dbn


def coch20_dbn_cmn(fb):
    db = _orig_dbn(fb)
    return db - db.mean(axis=1, keepdims=True)


E.coch20_dbn = coch20_dbn_cmn            # zca_features and calibrate_zca look it up at call time
_W = {}


def _feat_init(cal):
    _W["cal"] = cal


def _feat(job):
    i, path = job
    sig = audio.load(path, MAX_MS)
    return i, None if sig is None else E.zca_features(sig, _W["cal"]).astype(np.float16)


def _run_init(spec, cal, exc):
    _W["ex"] = X.Extractor(spec, cal, exc)


def _run(job):
    i, feat, seed = job
    ex = _W["ex"]
    return i, seed, ex.net.run(ex.current(feat.astype(np.float32), seed), seed)["w"].astype(np.float32), \
        None


def calibrate_in_gain(spec, cal, feats, target_hz, lo=0.1, hi=10.0, iters=8):
    """as screen.calibrate_in_gain, on in-memory features."""
    def rate(k):
        ex = X.Extractor({**spec, "in_gain": k}, cal)
        return float(np.mean([ex.net.run(ex.current(f, s), s)["in_counts"].mean() * 1000.0 / f.shape[1]
                              for f, s in feats]))
    r_lo, r_hi = rate(lo), rate(hi)
    assert r_lo < target_hz < r_hi, (r_lo, r_hi)
    for _ in range(iters):
        mid = math.sqrt(lo * hi)
        lo, hi = (mid, hi) if rate(mid) < target_hz else (lo, mid)
    k = math.sqrt(lo * hi)
    return k, rate(k)


def main():
    from screen import split, train_paths
    entries = split()
    t0 = time.time()
    sigs = [s for s in (audio.load(p, MAX_MS) for p in train_paths(entries, CAL_CLIPS, 1)) if s is not None]
    cal = E.calibrate_zca(sigs, seed=1234, log=log)          # same clips / seed as screen.zca_cal

    te = [e for e in entries if e["split"] == "test" and not e["aug"]]
    tr8 = [e for e in entries if e["split"] == "train" and not e["aug"]][:8]
    jobs = [(e["idx"], e["wav_path"]) for e in te + tr8]
    feats = {}
    with mp.get_context("fork").Pool(os.cpu_count() or 2, _feat_init, (cal,)) as pool:
        for n, (i, f) in enumerate(pool.imap_unordered(_feat, jobs, 8), 1):
            if f is not None:
                feats[i] = f
            if n % 400 == 0 or n == len(jobs):
                log(f"[cmn] features {n}/{len(jobs)} {time.time() - t0:.0f}s")

    spec = dict(V.get(VERSION))
    cf = [(feats[e["idx"]].astype(np.float32), X.label_seed(e["label"])) for e in tr8 if e["idx"] in feats]
    spec["in_gain"], in_hz = calibrate_in_gain(spec, cal, cf, spec["in_hz"])
    log(f"[cmn] in_gain {spec['in_gain']:.3f} -> input {in_hz:.2f} Hz")
    ex = X.Extractor(spec, cal)
    drive = [ex.current(f, s) for f, s in cf]
    exc, hid_hz = calibrate_exc_scale(spec["net"], drive, spec["rate_match"], log=log)
    log(f"[cmn] exc_scale {exc:.3f} -> hidden {hid_hz:.2f} Hz")

    te = [e for e in te if e["idx"] in feats]
    first = {}
    for e in te:
        first.setdefault((e["person_id"], e["session_id"]), e["idx"])
    noisy = set(first.values())
    runs = []
    for e in te:
        s = X.label_seed(e["label"])
        runs.append((e["idx"], feats[e["idx"]], s))
        if e["idx"] in noisy:
            runs.append((e["idx"], feats[e["idx"]], s + NOISE_OFF))
    _run_init(spec, cal, exc)
    _run(runs[0])                                     # JIT before forking
    res, t1 = {}, time.time()
    with mp.get_context("fork").Pool(os.cpu_count() or 2, _run_init, (spec, cal, exc)) as pool:
        for n, (i, s, w, _) in enumerate(pool.imap_unordered(_run, runs, 4), 1):
            res[i, s] = w
            if n % 400 == 0 or n == len(runs):
                log(f"[cmn] STDP {n}/{len(runs)} {time.time() - t1:.0f}s")

    seed = {e["idx"]: X.label_seed(e["label"]) for e in te}
    W = np.stack([res[e["idx"], seed[e["idx"]]] for e in te])
    pid, sid = np.array([e["person_id"] for e in te]), np.array([e["session_id"] for e in te])
    pos = {e["idx"]: k for k, e in enumerate(te)}
    nz = sorted(noisy)
    noise = (W[[pos[i] for i in nz]], np.stack([res[i, seed[i] + NOISE_OFF] for i in nz]))
    out = dict(version=VERSION, change="per-clip per-band mean subtracted in coch20_dbn (CMN)",
               in_gain=spec["in_gain"], in_hz=in_hz, exc_scale=exc, hid_hz=hid_hz, n_clips=len(te),
               weights=levels(W, pid, sid, noise, np.random.default_rng(0)))
    show("cmn weights", out["weights"])
    # input rates of the same runs' input layer (no STDP needed: one plastic=False pass)
    ex = X.Extractor(spec, cal, exc)
    R = np.stack([ex.net.run(ex.current(feats[e["idx"]].astype(np.float32), seed[e["idx"]]), seed[e["idx"]],
                             plastic=False, n_epochs=1)["in_counts"] for e in te]).astype(np.float32)
    R /= R.sum(1, keepdims=True).clip(1)
    out["input_rates"] = levels(R, pid, sid, None, np.random.default_rng(0))
    show("cmn input_rates", out["input_rates"])
    json.dump(out, open(os.path.join(HERE, "results", "cmn_distance.json"), "w"), indent=1)
    log(f"[cmn] done {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()

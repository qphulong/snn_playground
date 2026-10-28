"""calibrate.py — per-encoding gains for a 20 Hz mean input rate, on TRAINING clips only.

  python calibrate.py --root /kaggle/input/vox2-voices-200person-shard01 --out calibration_spikes.json

Picks = lab_02 fullscale.calibration's: one clip per session (enumerate_shard per_session=1),
default_rng(0).choice of n_cal = 64 clips, each up to 8 s. The 40-band ZCA is fitted on all 64
(2 s crops, as encoders.calibrate_zca); the gains on the first n_rate = 8, per encoding and per
neuron type (input LIF neurons are uncoupled, so each type is set on its own): geometric grid +
refine, as encoders._calibrate_gain, until that type's mean rate is target_hz. zca20_4t keeps the
shipped B_hz20_in20 gains (it is the SNN's input) and only reports its rate. delta40: geometric
bisection of the step size. achieved_hz = spike rates of spike_encodings.spikes() with the result.
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import spike_encodings as S                               # noqa: E402
from picks import enumerate_shard                         # noqa: E402
from snnfp import audio, encoders as E                    # noqa: E402

SHIPPED = os.path.join(HERE, "calibration", "calibration_B_hz20_in20.json")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def _rates_for_gains(rows, gains, seed):
    """Mean rate (Hz) of LIF neurons driven by gain x rows (+ the 1 ms noise), for each gain.
    rows: list over clips of (n, T) float32 drives."""
    spk, dur = np.zeros(len(gains)), 0.0
    g = np.asarray(gains, np.float32)[:, None, None]
    for k, D in enumerate(rows):
        rng = np.random.default_rng(seed + k)
        I = (g * D[None]).reshape(-1, D.shape[1])
        I += E.NOISE_1MS * rng.standard_normal(I.shape, dtype=np.float32)
        spk += S.lif_counts(I, D.shape[1]).reshape(len(gains), -1).sum(axis=1)
        dur += D.shape[0] * D.shape[1] / 1000.0
    return spk / dur


def _gain_for_rate(rows, target_hz, seed):
    g1 = np.geomspace(1e-3, 1e3, 19)
    r1 = np.maximum.accumulate(_rates_for_gains(rows, g1, seed))
    k = int(np.searchsorted(r1, target_hz))
    if k == 0 or k >= len(g1):
        return float(g1[min(k, len(g1) - 1)])
    g2 = np.geomspace(g1[k - 1], g1[k], 17)
    r2 = np.maximum.accumulate(_rates_for_gains(rows, g2, seed))
    return float(np.exp(np.interp(target_hz, r2, np.log(g2))))


def _delta_rate(xs, step):
    return sum(S.delta_counts(x, step, x.shape[1]).sum() for x in xs) / sum(2 * x.shape[0] * x.shape[1] / 1000.0
                                                                            for x in xs)


def _step_for_rate(xs, target_hz, lo=1e-4, hi=1.0, iters=30):
    for _ in range(iters):                     # rate falls as the step grows
        mid = math.sqrt(lo * hi)
        if _delta_rate(xs, mid) > target_hz:
            lo = mid
        else:
            hi = mid
    return math.sqrt(lo * hi)


def _calibrate_clips(sigs, n_rate=8, target_hz=20.0, seed=0):
    j = json.load(open(SHIPPED))["zca"]
    cal = dict(zca20=dict(mu=np.array(j["mu"]), W=np.array(j["W"]), gains=j["gains"]),
               zca40=S.fit_zca40(sigs), gains={})
    cal["gains"]["zca20_4t"] = j["gains"]
    ds = [S.drives(s, cal) for s in sigs[:n_rate]]
    for name in S.ENCODINGS:
        if name == "zca20_4t":
            continue
        if name == "delta40":
            cal["gains"][name] = dict(step=_step_for_rate([d[name] for d in ds], target_hz))
        else:
            types = np.array(S.ROW_TYPES[name])
            cal["gains"][name] = {t: _gain_for_rate([d[name][types == t] for d in ds], target_hz, seed)
                                  for t in sorted(set(S.ROW_TYPES[name]))}
        log(f"[cal] {name}: {cal['gains'][name]}")
    cal["achieved_hz"] = achieved_hz(sigs[:n_rate], cal, seed)
    cal["target_hz"] = target_hz
    return cal


def achieved_hz(sigs, cal, seed=0):
    """{name: {type: Hz}} of spikes() with cal on sigs (seeds seed + k)."""
    spk, dur = {}, 0.0
    for k, s in enumerate(sigs):
        out = S.spikes(s, cal, seed + k)
        dur += len(s) / E.SR
        for name, c in out.items():
            spk.setdefault(name, []).append(c.sum(axis=1))
    res = {}
    for name, per in spk.items():
        tot = np.sum(per, axis=0) / dur
        types = np.array(S.ROW_TYPES.get(name, ("updown",) * 80))
        res[name] = {str(t): float(tot[types == t].mean()) for t in sorted(set(types))}
    return res


def calibrate(root, n_cal=64, n_rate=8, target_hz=20.0, seed=0, max_ms=8000):
    if "vox1" in root:
        raise ValueError(f"calibration must use training clips, not vox1: {root}")
    ents = enumerate_shard(root, 1)
    pick = np.random.default_rng(0).choice(len(ents), min(n_cal, len(ents)), replace=False)
    picked = [ents[k] for k in sorted(pick)]
    sigs, labels = [], []
    for e in picked:
        s = audio.load(e["path"], max_ms)
        if s is not None:
            sigs.append(s)
            labels.append(e["label"])
    log(f"[cal] {root}: {len(sigs)} clips")
    cal = _calibrate_clips(sigs, n_rate, target_hz, seed)
    cal.update(root=root, picks=labels, n_rate=n_rate)
    return cal


def to_json(cal):
    out = dict(cal)
    out["zca20"] = dict(mu=cal["zca20"]["mu"].tolist(), W=cal["zca20"]["W"].tolist(), gains=cal["zca20"]["gains"])
    out["zca40"] = dict(mu=cal["zca40"]["mu"].tolist(), W=cal["zca40"]["W"].tolist())
    return out


def load(path):
    c = json.load(open(path))
    c["zca20"] = dict(mu=np.array(c["zca20"]["mu"]), W=np.array(c["zca20"]["W"]), gains=c["zca20"]["gains"])
    c["zca40"] = dict(mu=np.array(c["zca40"]["mu"]), W=np.array(c["zca40"]["W"]))
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="a vox2 TRAINING shard")
    ap.add_argument("--out", required=True)
    ap.add_argument("--target-hz", type=float, default=20.0)
    a = ap.parse_args()
    cal = calibrate(a.root, target_hz=a.target_hz)
    for name, r in cal["achieved_hz"].items():
        log(f"[cal] achieved {name}: " + ", ".join(f"{t} {hz:.2f} Hz" for t, hz in r.items()))
    json.dump(to_json(cal), open(a.out, "w"), indent=1)
    log(f"wrote {a.out}")


if __name__ == "__main__":
    main()

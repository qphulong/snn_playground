"""calib_full.py — lab_11 phase 2: full-scale calibration of the mel front end (runs once, on Kaggle: vox2 shard01).

Same rules and clips as the cochlea's full-scale constants:
  encoder  (= lab_01 B_hz20_in20, fullscale.calibration): 64 clips of --cal-root picked by rng(0), 8 s each;
           ZCA + sust / onset gains (snnfp.encoders.calibrate_zca, Round 1 target rates) from the FRONT's 20 bands;
           in_gain so the input layer fires 20 Hz on the first 8 (extract.calibrate_in_gain, gains folded in)
  hidden   (= fullscale.full_exc_calibration, lab_06 windows): exc_scale per routing so the hidden layer fires 20 Hz,
           on 8 windows of 6 pieces (30 s), at the version's own pass count (P2M: 2 passes)
The cochlea check (--check-coch) runs the SAME code with front "coch": the encoder must give calibration_B_hz20_in20's
zca + in_gain, and the 2-pass exc rule is reported next to the shipped P2 exc (lab_08's 30 s values; on the screen the
2-pass rule gave the same exc).

  python calib_full.py --cal-root .../vox2-voices-200person-shard01 --out OUT [--check-coch] [--n-cal 64]
  -> OUT/calibration_P2M_s{0,1,2}.json (fullscale.py format, zca.front = "mel20"), OUT/calib_full.json (log + check)
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import multiprocessing as mp
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from snnfp import audio, encoders as E, extract as X, variants as V   # noqa: E402
import fullscale as FS   # noqa: E402

IN_SPEC = "B_hz20_in20"          # the input layer every F / P2 version uses (in_hz 20)
MAX_MS = 8000


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def encoder(front, cal_root, n_cal=64, n_drive=8):
    """-> calibration json "zca" + in_gain fields, = fullscale.calibration -> extract.calibrate_version for in_hz."""
    ents = FS.enumerate_shard(cal_root)
    pick = np.random.default_rng(0).choice(len(ents), min(n_cal, len(ents)), replace=False)
    sigs = [s for s in (audio.load(ents[k]["path"], MAX_MS) for k in sorted(pick)) if s is not None]
    spec = V.get(IN_SPEC)
    cal = E.calibrate_zca(sigs, seed=0, log=log, **({} if front == "coch" else dict(front=front)))
    ex = X.Extractor(spec, cal)
    feats = [ex.features(s) for s in sigs[:n_drive]]
    k, hz = X.calibrate_in_gain(spec, cal, feats, spec["in_hz"], seed=0, log=log)
    zca = dict(mu=cal["mu"].tolist(), W=cal["W"].tolist(), gains={t: g * k for t, g in cal["gains"].items()},
               target_hz=cal["target_hz"])
    if front != "coch":
        zca["front"] = front
    return dict(zca=zca, in_gain=k, in_hz=hz, n_clips=len(sigs))


def _exc(job):
    version, c, cal_root, n_cal, n_drive = job
    t0 = time.time()
    k, hz = FS.full_exc_calibration(V.get(version), c, cal_root, MAX_MS, n_cal, n_drive, window=6)
    log(f"[exc] {version} ({c['zca'].get('front', 'coch')}): exc_scale {k:.4f} -> hidden {hz:.2f} Hz "
        f"({time.time() - t0:.0f} s)")
    return version, k, hz


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cal-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--front", default="mel20")
    ap.add_argument("--check-coch", action="store_true")
    ap.add_argument("--n-cal", type=int, default=64)
    ap.add_argument("--n-drive", type=int, default=8)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    rep = dict(cal_root=a.cal_root, front=a.front, n_cal=a.n_cal, n_drive=a.n_drive)
    enc = {a.front: encoder(a.front, a.cal_root, a.n_cal, a.n_drive)}
    log(f"[enc] {a.front}: in_gain {enc[a.front]['in_gain']:.4f} -> {enc[a.front]['in_hz']:.2f} Hz, "
        f"gains {enc[a.front]['zca']['gains']}")
    jobs = [(f"P2M_s{s}", enc[a.front], a.cal_root, a.n_cal, a.n_drive) for s in range(3)]
    if a.check_coch:
        enc["coch"] = encoder("coch", a.cal_root, a.n_cal, a.n_drive)
        ref = json.load(open(os.path.join(HERE, "calibration", "calibration_B_hz20_in20.json")))
        rep["coch_encoder"] = dict(
            in_gain=enc["coch"]["in_gain"], ref_in_gain=ref["in_gain"], in_hz=enc["coch"]["in_hz"],
            zca_equal=enc["coch"]["zca"] == ref["zca"], in_gain_equal=enc["coch"]["in_gain"] == ref["in_gain"],
            mu_maxdiff=float(np.abs(np.array(enc["coch"]["zca"]["mu"]) - np.array(ref["zca"]["mu"])).max()),
            W_maxdiff=float(np.abs(np.array(enc["coch"]["zca"]["W"]) - np.array(ref["zca"]["W"])).max()))
        log(f"[check] cochlea encoder vs calibration_B_hz20_in20.json: {rep['coch_encoder']}")
        # the 2-pass exc rule on the SHIPPED cochlea input constants (= what P2 runs on)
        shipped = {s: json.load(open(os.path.join(HERE, "calibration", "exc_p2", f"calibration_P2_s{s}.json")))
                   for s in range(3)}
        jobs += [(f"P2_s{s}", shipped[s], a.cal_root, a.n_cal, a.n_drive) for s in range(3)]
    with mp.get_context("fork").Pool(min(a.workers, len(jobs))) as pool:
        res = {v: (k, hz) for v, k, hz in pool.imap_unordered(_exc, jobs)}
    for s in range(3):
        v = f"P2M_s{s}"
        k, hz = res[v]
        c = dict(version=v, cal_root=a.cal_root, exc_scale=k, drive_hz=hz, zca=enc[a.front]["zca"],
                 in_gain=enc[a.front]["in_gain"], in_hz=enc[a.front]["in_hz"],
                 input_from=f"lab_11 calib_full.py: {a.front} front end, {IN_SPEC} rule (input 20 Hz) on {a.cal_root}",
                 exc_note="lab_11: hidden 20 Hz at 2 passes on 30 s windows (fullscale.full_exc_calibration, window 6)")
        json.dump(c, open(os.path.join(a.out, f"calibration_{v}.json"), "w"))
        log(f"[cal] {v}: exc {k:.4f} -> {hz:.2f} Hz -> calibration_{v}.json")
    rep["exc"] = {v: dict(exc_scale=k, hidden_hz=hz) for v, (k, hz) in res.items()}
    if a.check_coch:
        rep["exc_shipped_P2"] = {f"P2_s{s}": shipped[s]["exc_scale"] for s in range(3)}
    rep["encoders"] = {f: dict(in_gain=e["in_gain"], in_hz=e["in_hz"], gains=e["zca"]["gains"],
                               target_hz=e["zca"]["target_hz"], n_clips=e["n_clips"]) for f, e in enc.items()}
    rep["minutes"] = (time.time() - t0) / 60
    json.dump(rep, open(os.path.join(a.out, "calib_full.json"), "w"), indent=1)
    log(f"done in {rep['minutes']:.1f} min")


if __name__ == "__main__":
    main()

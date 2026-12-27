"""screen.py — run network versions over the local screening split.

  python screen.py cache                 # decode + encode every clip once per encoder family
  python screen.py run A_champ B_r5 ...  # one npz per version in runs/
  python screen.py run A_champ --replicate 1   # same version, different noise seed (noise floor)

Everything is idempotent: an existing cache file / run npz is reused.
Paths are relative to this file; the corpus is ../../datasets/vox1 (VoxCeleb1 dev).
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
from snnfp import audio, data, encoders as E, extract as X, variants as V   # noqa: E402

CORPUS = os.path.join(HERE, "..", "..", "datasets", "vox1")
CACHE = os.path.join(HERE, "cache")
RUNS = os.path.join(HERE, "runs")
RESULTS = os.path.join(HERE, "results")
MAX_MS = 8000
WORKERS = os.cpu_count() or 2
CAL_CLIPS = 64
BABBLE_CLIPS = 64


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def split():
    path = os.path.join(RESULTS, "split.json")
    if not os.path.exists(path):
        os.makedirs(RESULTS, exist_ok=True)
        json.dump(data.build_split(CORPUS), open(path, "w"))
    return json.load(open(path))


def train_paths(entries, n, seed):
    tr = [e for e in entries if e["split"] == "train" and not e["aug"]]
    pick = np.random.default_rng(seed).choice(len(tr), min(n, len(tr)), replace=False)
    return [tr[k]["wav_path"] for k in pick]

# ═══════════════════════════════════════════════════════════════════════════════
# Stage 1: feature cache
# ═══════════════════════════════════════════════════════════════════════════════

_W = {}


def _cache_init(enc, cal, babble_paths):
    _W["enc"], _W["cal"] = enc, cal
    pool = [s for s in (audio.load(p, MAX_MS) for p in babble_paths) if s is not None]
    _W["aug"] = audio.Augmenter(babble_pool=pool)


def _cache_one(e):
    out = os.path.join(CACHE, _W["enc"], f"{e['idx']:06d}.npy")
    if os.path.exists(out):
        return e["idx"], True, None
    sig = audio.load(e["wav_path"], MAX_MS)
    if sig is None:
        return e["idx"], False, None
    kind = None
    if e["aug"]:
        sig, kind = _W["aug"](sig, np.random.default_rng(X.label_seed(e["label"])))
    feat = E.gamma_features(sig) if _W["enc"] == "gamma" else E.zca_features(sig, _W["cal"])
    np.save(out, feat.astype(np.float16))
    return e["idx"], True, kind


def zca_cal(entries, front="coch", root=None):
    """lab_11: front = the 20-band front end (encoders.FRONTS); root = the cache folder holding zca20_cal.npz
    (default CACHE). A stored calibration keeps its own front ("coch" if the key is absent, as every older file)."""
    path = os.path.join(root or CACHE, "zca20_cal.npz")
    if not os.path.exists(path):
        assert front is not None, f"no calibration at {path}"
        sigs = [s for s in (audio.load(p, MAX_MS) for p in train_paths(entries, CAL_CLIPS, 1))
                if s is not None]
        cal = E.calibrate_zca(sigs, seed=1234, log=log, front=front)
        np.savez(path, mu=cal["mu"], W=cal["W"], gains=json.dumps(cal["gains"]),
                 target_hz=json.dumps(cal["target_hz"]), **({"front": front} if front != "coch" else {}))
    z = np.load(path)
    out = dict(mu=z["mu"], W=z["W"], gains=json.loads(str(z["gains"])),
               target_hz=json.loads(str(z["target_hz"])))
    if "front" in z.files:
        out["front"] = str(z["front"])
    assert front is None or out.get("front", "coch") == front, (path, out.get("front", "coch"), front)
    return out


def build_cache(entries, encs=("gamma", "zca20"), front="coch"):
    babble = train_paths(entries, BABBLE_CLIPS, 2)
    status = {}
    for enc in encs:
        os.makedirs(os.path.join(CACHE, enc), exist_ok=True)
        cal = zca_cal(entries, front) if enc == "zca20" else None
        t0 = time.time()
        ok, kinds = {}, {}
        with mp.get_context("fork").Pool(WORKERS, _cache_init, (enc, cal, babble)) as pool:
            for n, (i, good, kind) in enumerate(pool.imap_unordered(_cache_one, entries, 8), 1):
                ok[i] = good
                if kind:
                    kinds[i] = kind
                if n % 500 == 0 or n == len(entries):
                    log(f"[cache {enc}] {n}/{len(entries)} {time.time() - t0:.0f}s")
        status[enc] = dict(ok=ok, kinds=kinds)
    json.dump({enc: dict(bad=[i for i, g in s["ok"].items() if not g], kinds=s["kinds"])
               for enc, s in status.items()},
              open(os.path.join(CACHE, "status.json"), "w"))

# ═══════════════════════════════════════════════════════════════════════════════
# Stage 2: run a version
# ═══════════════════════════════════════════════════════════════════════════════

def _run_init(spec, cal, exc_scale, replicate):
    _W["ex"] = X.Extractor(spec, cal, exc_scale)
    _W["rep"] = replicate
    _W["enc"] = spec["encoder"]


def _run_one(e):
    path = os.path.join(CACHE, _W["enc"], f"{e['idx']:06d}.npy")
    if not os.path.exists(path):
        return e["idx"], None
    feat = np.load(path)
    return e["idx"], _W["ex"](feat, e["label"], _W["rep"], is_feat=True)


def calibrate_in_gain(spec, cal, entries, target_hz, lo=0.1, hi=10.0, iters=8, log=print):
    """Multiplier on both zca20 encoder gains so the mean input-layer rate over 8 training clips
    hits target_hz (geometric bisection; the input layer does not depend on the hidden drive)."""
    import math
    tr = [e for e in entries if e["split"] == "train" and not e["aug"]][:8]
    feats = [(np.load(os.path.join(CACHE, spec["encoder"], f"{e['idx']:06d}.npy")),
              X.label_seed(e["label"])) for e in tr]

    def rate(k):
        ex = X.Extractor({**spec, "in_gain": k}, cal)
        hz = [ex.net.run(ex.current(f, s), s)["in_counts"].mean() * 1000.0 / f.shape[1]
              for f, s in feats]
        return float(np.mean(hz))

    r_lo, r_hi = rate(lo), rate(hi)
    if not r_lo < target_hz < r_hi:
        k = lo if target_hz <= r_lo else hi
        log(f"[in] target {target_hz} Hz outside [{r_lo:.2f}, {r_hi:.2f}] -> in_gain {k}")
        return k, (r_lo if k == lo else r_hi)
    for _ in range(iters):
        mid = math.sqrt(lo * hi)
        if rate(mid) < target_hz:
            lo = mid
        else:
            hi = mid
    k = math.sqrt(lo * hi)
    r = rate(k)
    log(f"[in] in_gain {k:.3f} -> input {r:.2f} Hz (target {target_hz})")
    return k, r


def calibrate_vth(spec, cal, entries, exc_scale, target_hz, lo=0.02, hi=2.0, iters=10, log=print):
    """Hidden resting threshold so the mean final-epoch hidden rate over 8 training clips hits
    target_hz at a fixed exc_scale (bisection; the rate falls as the threshold rises)."""
    from snnfp.network import Network, make_params
    ex = X.Extractor(spec, cal)
    tr = [e for e in entries if e["split"] == "train" and not e["aug"]][:8]
    drive = [ex.current(np.load(os.path.join(CACHE, spec["encoder"], f"{e['idx']:06d}.npy")),
                        X.label_seed(e["label"])) for e in tr]

    def rate(v):
        net = Network(make_params(**{**spec["net"], "vth_rest": v, "exc_scale": exc_scale}))
        return float(np.mean([net.run(I, n)["hid_counts"].mean() * 1000.0 / I.shape[1]
                              for n, I in enumerate(drive)]))

    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if rate(mid) > target_hz:
            lo = mid
        else:
            hi = mid
    v = 0.5 * (lo + hi)
    r = rate(v)
    log(f"[vth] vth_rest {v:.4f} -> hidden {r:.2f} Hz (target {target_hz}, exc_scale {exc_scale})")
    return v, r


def run_version(name, entries, replicate=0):
    out = os.path.join(RUNS, f"{name}{f'_rep{replicate}' if replicate else ''}.npz")
    if os.path.exists(out):
        log(f"[{name}] exists -> {out}")
        return out
    os.makedirs(RUNS, exist_ok=True)
    spec = V.get(name)
    cal = zca_cal(entries) if spec["encoder"] == "zca20" else None
    t0 = time.time()
    exc_scale, hz_cal, in_hz_cal = 1.0, None, None
    if spec.get("in_hz"):
        spec = dict(spec)
        spec["in_gain"], in_hz_cal = calibrate_in_gain(spec, cal, entries, spec["in_hz"],
                                                       log=lambda m: log(f"[{name}] {m}"))
    if spec.get("rate_via") == "vth_rest":
        # same hidden-rate target, reached by the resting threshold at a FIXED exc_scale
        # (exc_scale also scales the weight budget cap_exc, so this separates rate from budget)
        exc_scale = spec["exc_scale_fixed"]
        spec = dict(spec, net=dict(spec["net"]))
        spec["net"]["vth_rest"], hz_cal = calibrate_vth(spec, cal, entries, exc_scale,
                                                        spec["rate_match"],
                                                        log=lambda m: log(f"[{name}] {m}"))
    elif spec.get("rate_match"):
        ex = X.Extractor(spec, cal)
        tr = [e for e in entries if e["split"] == "train" and not e["aug"]][:8]
        drive = [ex.current(np.load(os.path.join(CACHE, spec["encoder"], f"{e['idx']:06d}.npy")),
                            X.label_seed(e["label"])) for e in tr]
        from snnfp.network import calibrate_exc_scale
        exc_scale, hz_cal = calibrate_exc_scale(spec["net"], drive, spec["rate_match"],
                                                log=lambda m: log(f"[{name}] {m}"))
    if spec.get("l2"):      # lab_02 heads: calibrated on the same 8 training clips' L1 rasters
        assert spec.get("rate_match") and not spec.get("rate_via"), "heads need the exc_scale route"
        cal = dict(cal, l2_scales=X.calibrate_l2(spec, cal, exc_scale, drive,
                                                 log=lambda m: log(f"[{name}] {m}")))
        log(f"[{name}] l2 scales {cal['l2_scales']}")
    ex = X.Extractor(spec, cal, exc_scale)
    ex.fingerprint(np.zeros((ex.P.n_in, 50), np.float32), 0)    # JIT compile before forking
    res = {}
    t1 = time.time()
    with mp.get_context("fork").Pool(WORKERS, _run_init, (spec, cal, exc_scale, replicate)) as pool:
        for n, (i, r) in enumerate(pool.imap_unordered(_run_one, entries, 4), 1):
            if r is not None:
                res[i] = r
            if n % 250 == 0 or n == len(entries):
                log(f"[{name}] {n}/{len(entries)} {time.time() - t1:.0f}s")
    keep = sorted(res)
    sec = (time.time() - t1) * WORKERS / max(len(keep), 1)
    nf = max(res[i]["in_frames"].shape[1] for i in keep)

    def pad(key):
        a = res[keep[0]][key]
        o = np.zeros((len(keep), a.shape[0], nf), np.uint8)
        for k, i in enumerate(keep):
            f = res[i][key]
            o[k, :, :f.shape[1]] = f
        return o

    ex = X.Extractor(spec, cal, exc_scale)
    heads = [h["name"] for h in spec.get("l2", [])]
    extra = {k: np.stack([res[i][k] for i in keep])
             for k in ([f"weights_{h}" for h in heads] + [f"hid_counts_{h}" for h in heads]
                       + (["l1rec_counts"] if heads else []))}
    meta = dict(name=name, replicate=replicate, spec=spec, exc_scale=exc_scale, drive_hz=hz_cal,
                in_hz_cal=in_hz_cal, heads=heads, l2_scales=(cal or {}).get("l2_scales"),
                n_in=ex.P.n_in, n_hidden=ex.P.n_hidden, frame_ms=X.FRAME_MS,
                sec_per_clip_worker=sec, cal_sec=t1 - t0)
    ent = [entries[i] for i in keep]
    np.savez(out,
             weights=np.stack([res[i]["weights"] for i in keep]),
             in_counts=np.stack([res[i]["in_counts"] for i in keep]),
             hid_counts=np.stack([res[i]["hid_counts"] for i in keep]),
             in_frames=pad("in_frames"), hid_frames=pad("hid_frames"),
             T=np.array([res[i]["T"] for i in keep]),
             idx=np.array(keep), in_idx=ex.in_idx,
             person_ids=np.array([e["person_id"] for e in ent]),
             session_ids=np.array([e["session_id"] for e in ent]),
             labels=np.array([e["label"] for e in ent]),
             split=np.array([e["split"] for e in ent]),
             aug=np.array([bool(e["aug"]) for e in ent]),
             meta_json=np.array(json.dumps(meta)), **extra)
    hc = np.stack([res[i]["hid_counts"] for i in keep]).astype(float)
    T = np.array([res[i]["T"] for i in keep])[:, None] / 1000
    log(f"[{name}] {len(keep)} clips | {sec:.3f} s/clip/worker | hidden "
        f"{(hc / T).mean():.2f} Hz, silent {(hc == 0).mean() * 100:.1f}% -> {out}")
    for h in heads:
        c = extra[f"hid_counts_{h}"].astype(float)
        log(f"[{name}] head {h}: {(c / T).mean():.2f} Hz, silent {(c == 0).mean() * 100:.1f}%")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["cache", "run"])
    ap.add_argument("versions", nargs="*")
    ap.add_argument("--replicate", type=int, default=0)
    a = ap.parse_args()
    entries = split()
    log(f"split: {sum(e['split'] == 'train' for e in entries)} train / "
        f"{sum(e['split'] == 'test' for e in entries)} test clips")
    if a.stage == "cache":
        build_cache(entries, tuple(a.versions) or ("gamma", "zca20"))
    else:
        for v in a.versions:
            run_version(v, entries, a.replicate)


if __name__ == "__main__":
    main()

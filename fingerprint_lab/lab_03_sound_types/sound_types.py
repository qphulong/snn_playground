"""sound_types.py — lab_03 experiment 1: does input co-activation measured PER SOUND TYPE carry more
speaker identity than co-activation over the whole clip?

No STDP. Why: on the screen, the B_hz20_in20 weights (0.234 mlp) tie the input's whole-clip
zero-lag co-activation (rates + C0, 0.2296 mlp; lab_02 step0_lags). One average over a 5 s clip
mixes every sound together. If the same table taken separately for each sound type (vowel-like,
hissy, ...) carries clearly more identity, hidden neurons that specialise by sound type (strong
competition) are worth building. If not, weights organised by sound type cannot help much.

Same input spikes as lab_02 step0_lags (B_hz20_in20 input layer, screen calibration, screen seeds),
10 ms bins, 6000 screen clips, same readers (lda + mlp, 3 seeds).

  1. frames : input spikes per clip, 80 neurons x 10 ms bins          -> runs/frames.npz
  2. types  : one fixed k-means (K = 8) on train-speaker frames, fitted once and shared by every
              clip, on ~300k frames sampled evenly from the train clips. Frame descriptor = spikes summed over a centred 50 ms window, sqrt, L2-normalised
              (the pattern of which inputs are active, not the loudness). Frames with no spike in
              the window = silence, label -1, in no type.
  3. feats  : z = spikes standardised per neuron over the whole clip (as step0). Per type k:
              T_k[i, j] = mean over the clip's frames of type k of z_i z_j, same 3040 pairs as C0
              (inputs <= 5 bands apart). Types absent from a clip -> 0. occ = fraction of the
              clip's frames in each type.
              Random control: the clip's labels shuffled across its frames (same occupancy, no
              sound-type meaning), then the same T.
Feature sets:
  lag0    IA + C0                  (= step0's lag0; reproduced here as a check)
  types   IA + T + occ
  random  IA + T_random + occ
Pass (fixed before the run): mlp EER(types) <= mlp EER(lag0) - 0.01 AND
                             mlp EER(types) <= mlp EER(random) - 0.01.

  python sound_types.py          # writes results/sound_types.json (+ runs/*.npz, reused if present)
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json
import multiprocessing as mp
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from snnfp import extract as X, variants as V   # noqa: E402
from step0_lags import IN_GAIN, EXC, R, VERSION, pair_mask   # noqa: E402

BIN_MS, K, SMOOTH_BINS, FIT_FRAMES, SEED = 10, 8, 5, 300_000, 0
FRAMES_NPZ = os.path.join(HERE, "runs", "frames.npz")
FEATS_NPZ = os.path.join(HERE, "runs", "sound_types_feats.npz")
OUT_JSON = os.path.join(HERE, "results", "sound_types.json")
_W = {}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)

# ═══════════════════════════════════════════════════════════════════════════════
# 1. frames
# ═══════════════════════════════════════════════════════════════════════════════

def _init(cal):
    spec = dict(V.get(VERSION), in_gain=IN_GAIN)
    _W["ex"] = X.Extractor(spec, cal, EXC, frame_ms=BIN_MS)


def _one(e):
    path = os.path.join(HERE, "cache", "zca20", f"{e['idx']:06d}.npy")
    if not os.path.exists(path):
        return e["idx"], None
    ex = _W["ex"]
    s = X.label_seed(e["label"])                     # replicate 0 = the screen's seed
    r = ex.net.run(ex.current(np.load(path), s), s, frame_ms=BIN_MS, plastic=False, n_epochs=1)
    return e["idx"], (r["in_counts"], r["in_frames"].astype(np.uint8))


def build_frames(entries, cal):
    os.makedirs(os.path.dirname(FRAMES_NPZ), exist_ok=True)
    _init(cal)
    _one(entries[0])                                  # JIT compile before forking
    res, t0 = {}, time.time()
    with mp.get_context("fork").Pool(os.cpu_count() or 2, _init, (cal,)) as pool:
        for n, (i, r) in enumerate(pool.imap_unordered(_one, entries, 8), 1):
            if r is not None:
                res[i] = r
            if n % 1000 == 0 or n == len(entries):
                log(f"[frames] {n}/{len(entries)} clips {time.time() - t0:.0f}s")
    keep = sorted(res)
    ent = [entries[i] for i in keep]
    lens = np.array([res[i][1].shape[1] for i in keep])
    np.savez(FRAMES_NPZ, in_counts=np.stack([res[i][0] for i in keep]),
             frames=np.concatenate([res[i][1] for i in keep], 1),
             offsets=np.concatenate([[0], np.cumsum(lens)]),
             person_ids=np.array([e["person_id"] for e in ent]),
             session_ids=np.array([e["session_id"] for e in ent]),
             split=np.array([e["split"] for e in ent]), aug=np.array([bool(e["aug"]) for e in ent]))

# ═══════════════════════════════════════════════════════════════════════════════
# 2. sound types
# ═══════════════════════════════════════════════════════════════════════════════

def descriptors(x):
    """x (N, F) spikes per bin -> (F, N) float32 frame descriptors; all-zero rows = silence."""
    c = np.cumsum(np.pad(x.astype(np.float32), ((0, 0), (SMOOTH_BINS // 2 + 1, SMOOTH_BINS // 2))), 1)
    s = np.sqrt(c[:, SMOOTH_BINS:] - c[:, :-SMOOTH_BINS]).T
    n = np.linalg.norm(s, axis=1, keepdims=True)
    return np.where(n > 0, s / np.maximum(n, 1e-12), 0.0).astype(np.float32)


def fit_types(fr, fit_clips):
    from sklearn.cluster import KMeans
    rng = np.random.default_rng(SEED)
    per = -(-FIT_FRAMES // len(fit_clips))           # same number of frames from every clip
    D = []
    for i in fit_clips:
        d = descriptors(clip(fr, i))
        d = d[np.linalg.norm(d, axis=1) > 0]
        D.append(d[rng.choice(len(d), min(per, len(d)), replace=False)])
    D = np.concatenate(D)
    km = KMeans(K, n_init=4, random_state=SEED).fit(D)
    log(f"[types] k-means K={K} on {len(D)} train frames, inertia {km.inertia_:.1f}")
    return km


def labels(km, x):
    D = descriptors(x)
    lab = km.predict(D).astype(np.int64)
    lab[np.linalg.norm(D, axis=1) == 0] = -1
    return lab

# ═══════════════════════════════════════════════════════════════════════════════
# 3. features
# ═══════════════════════════════════════════════════════════════════════════════

def zscore(x):
    z = x - x.mean(1, keepdims=True)
    sd = z.std(1, keepdims=True)
    return np.where(sd > 0, z / np.maximum(sd, 1e-12), 0.0)


def type_coact(z, lab, mask):
    """(K * n_pairs,) per-type mean of z_i z_j over the type's frames; absent types -> 0."""
    out = np.zeros((K, int(mask.sum())), np.float32)
    for k in range(K):
        m = lab == k
        if m.any():
            zk = z[:, m]
            out[k] = ((zk @ zk.T) / m.sum())[mask]
    return out.ravel()


def clip(fr, i):
    return fr["frames"][:, fr["offsets"][i]:fr["offsets"][i + 1]]


def build_feats(fr):
    mask = pair_mask()
    n = len(fr["person_ids"])
    fit = np.flatnonzero((fr["split"] == "train") & ~fr["aug"])
    km = fit_types(fr, fit)
    rng = np.random.default_rng(SEED + 1)
    C0 = np.zeros((n, int(mask.sum())), np.float32)
    T = np.zeros((n, K * int(mask.sum())), np.float32)
    Tr = np.zeros_like(T)
    occ = np.zeros((n, K), np.float32)
    t0 = time.time()
    for i in range(n):
        x = clip(fr, i).astype(np.float64)
        z = zscore(x)
        lab = labels(km, x)
        C0[i] = ((z @ z.T) / z.shape[1])[mask]
        T[i] = type_coact(z, lab, mask)
        Tr[i] = type_coact(z, rng.permutation(lab), mask)
        occ[i] = np.bincount(lab[lab >= 0], minlength=K) / len(lab)
        if (i + 1) % 1000 == 0 or i + 1 == n:
            log(f"[feats] {i + 1}/{n} clips {time.time() - t0:.0f}s")
    np.savez(FEATS_NPZ, C0=C0, T=T, Tr=Tr, occ=occ, centers=km.cluster_centers_)
    return dict(C0=C0, T=T, Tr=Tr, occ=occ, centers=km.cluster_centers_)


def check_c0(C0, fr):
    """C0 must equal lab_02 step0_lags' C0 (same spikes, same formula)."""
    ref = os.path.join(HERE, "..", "lab_02", "runs", "step0_lags.npz")
    if not os.path.exists(ref):
        log("[check] lab_02/runs/step0_lags.npz not found, C0 check skipped")
        return None
    z = np.load(ref)
    assert (z["person_ids"] == fr["person_ids"]).all() and (z["session_ids"] == fr["session_ids"]).all()
    dmax = float(np.abs(z["C0"] - C0).max())
    log(f"[check] C0 vs lab_02 step0: max |diff| {dmax:.2e}")
    assert dmax < 1e-4, dmax
    return dmax


def main():
    import evaluate as EV
    from screen import split, zca_cal
    if not os.path.exists(FRAMES_NPZ):
        entries = split()
        build_frames(entries, zca_cal(entries))
    fr = dict(np.load(FRAMES_NPZ))
    F = load_feats(fr)
    dmax = check_c0(F["C0"], fr)
    EV.PCA_DIMS.update(T=200, Tr=200, occ=K, C0=100)
    d = dict(IA=EV._norm_act(fr["in_counts"].astype(np.float32)), pid=fr["person_ids"].astype(str),
             sid=fr["session_ids"].astype(str), split=fr["split"].astype(str), aug=fr["aug"],
             C0=F["C0"], T=F["T"], Tr=F["Tr"], occ=F["occ"])
    sets = dict(lag0=("IA", "C0"), types=("IA", "T", "occ"), random=("IA", "Tr", "occ"))
    tr = (d["split"] == "train") & ~d["aug"]
    te = (d["split"] == "test") & ~d["aug"]
    occ_tr = F["occ"][tr]
    log(f"[types] mean occupancy (train clips): " + " ".join(f"{v:.3f}" for v in occ_tr.mean(0))
        + f"  silence {1 - occ_tr.sum(1).mean():.3f}")
    out = dict(version=VERSION, bin_ms=BIN_MS, K=K, smooth_bins=SMOOTH_BINS, R=R,
               c0_check_maxdiff=dmax, occupancy=occ_tr.mean(0).tolist(), lda={}, mlp={})
    for name, blk in sets.items():
        E = EV.LDAReader().fit(d, blk, tr).embed(d, te)
        e, sd = EV.eer_with_floor(E, d["pid"][te], d["sid"][te])
        out["lda"][name] = dict(eer=e, sd=sd)
        v = [EV.mlp_eer(d, blk, s) for s in (1, 2, 3)]
        out["mlp"][name] = dict(eer=float(np.mean(v)), sd=float(np.std(v, ddof=1)), seeds=v)
        log(f"[result] {name:7s} lda {e:.4f} (±{sd:.4f})  mlp {np.mean(v):.4f} ± {np.std(v, ddof=1):.4f}")
    m = {k: out["mlp"][k]["eer"] for k in sets}
    out["gain_vs_lag0"], out["gain_vs_random"] = m["lag0"] - m["types"], m["random"] - m["types"]
    out["pass"] = bool(out["gain_vs_lag0"] >= 0.01 and out["gain_vs_random"] >= 0.01)
    json.dump(out, open(OUT_JSON, "w"), indent=1)
    log(f"[result] types vs lag0 {out['gain_vs_lag0']:+.4f}, vs random {out['gain_vs_random']:+.4f} "
        f"-> {'PASS' if out['pass'] else 'no pass'} (rule: both >= 0.01)")


def load_feats(fr):
    if os.path.exists(FEATS_NPZ):
        return dict(np.load(FEATS_NPZ))
    return build_feats(fr)


if __name__ == "__main__":
    main()

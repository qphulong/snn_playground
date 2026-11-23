"""make_routes.py — lab_06 test 2 (user's idea): the fixed strong routes of each hidden neuron learned from ONE person.

Reference speakers come from VoxCeleb1 dev speakers that are NOT in the screen split (800 of 1,211 are used), so no
screen train or test speaker is ever seen. Per reference speaker: N_CLIPS clips spread over its sessions (5 s, encoded
like the screen cache), played back to back for PASSES passes through the SAME network as F_sparse24 but with no fixed
part and a uniform random start (seed 0): 24 hidden neurons, all-to-all inhibition 1.0, triplet STDP x0.25, slow
threshold, calibrated to 20 Hz on the screen's 8 calibration clips. Each hidden neuron then keeps its K largest learned
input weights as its strong routes -> results/routes_<TAG>.npy (80 x 24, 1 = strong, 0 = weak), used by
wta_screen.py init=routes<TAG> in place of the random sparse draw.

Collapse check (lab_03: learned starts were alike across neurons, cosine > 0.95): mean cosine between neurons' learned
weight vectors, mean overlap of two neurons' strong sets (random 8 of 80: about 0.10), identical sets, inputs used.

Two modes (checked 2026-11-12 on reference speaker 0):
  pure     as above. COLLAPSES: neuron cosine 0.99, strong-set overlap 0.44-0.56 (random 0.10), 26-37 of 80 inputs
           used; stronger inhibition while learning (2, 4, 8) does not help (cosine 0.99).
  ref<S>   the person refines a random routing: the network learns exactly as F_sparse24 does (random sparse fixed part,
           seed S, alpha 0.75, plastic part starting from it), and each neuron's K largest PLASTIC weights become its
           routes. Speaker 0, seed 0: cosine 0.91, overlap 0.26, 47 inputs used, 3.5 of 8 routes kept from the seed.

  python make_routes.py TAG RANK MODE [TAG RANK MODE ...]    RANK = which eligible held-out speaker (0, 1, ...)
      -> results/routes_<TAG>.npy, results/routes_<TAG>.json, cache_ref/<speaker>/*.npy
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import screen   # noqa: E402
import wta_probe as WP   # noqa: E402
import wta_screen as WS   # noqa: E402
from snnfp import audio, encoders as E, extract as X, variants as V   # noqa: E402
from snnfp.fullwta import sparse_start   # noqa: E402
from snnfp.network import DEFAULTS   # noqa: E402
from step0_lags import IN_GAIN, VERSION   # noqa: E402

H, INH, TARGET, K, N_CLIPS, PASSES, MIN_SESS = 24, 1.0, 20.0, 8, 20, 16, 3
OVER = dict(tau_vth=2000.0, vth_jump=0.05, **{k: DEFAULTS[k] * 0.25 for k in ("apre", "apost", "a3pre", "a3post")})
REF = os.path.join(HERE, "cache_ref")
MS = 5000


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def eligible(entries):
    """held-out speakers (not in the split) with >= MIN_SESS sessions and >= N_CLIPS utterances, in a fixed random order"""
    used = {e["person_id"] for e in entries}
    root = Path(screen.CORPUS)
    out = []
    for p in sorted((p for b in sorted(root.glob("dev_*")) for p in b.iterdir() if p.is_dir()), key=lambda p: p.name):
        if p.name in used:
            continue
        sess = [(s, sorted(f.name for f in s.iterdir() if f.suffix.lower() in audio_exts()))
                for s in sorted(d for d in p.iterdir() if d.is_dir())]
        sess = [(s, w) for s, w in sess if w]
        if len(sess) >= MIN_SESS and sum(len(w) for _, w in sess) >= N_CLIPS:
            out.append((p.name, sess))
    order = np.random.default_rng(2026).permutation(len(out))
    return [out[i] for i in order], len(used)


def audio_exts():
    from snnfp.data import AUDIO_EXTS
    return AUDIO_EXTS


def clips_of(sess):
    """N_CLIPS utterances, round robin over the sessions (first utterances first)"""
    picks, r = [], 0
    while len(picks) < N_CLIPS:
        for s, w in sess:
            if r < len(w) and len(picks) < N_CLIPS:
                picks.append(str(s / w[r]))
        r += 1
    return picks


def features(spk, paths, cal):
    os.makedirs(os.path.join(REF, spk), exist_ok=True)
    out = []
    for n, p in enumerate(paths):
        f = os.path.join(REF, spk, f"{n:02d}.npy")
        if not os.path.exists(f):
            sig = audio.load(p, MS)
            if sig is None:
                continue
            np.save(f, E.zca_features(sig, cal).astype(np.float16))
        out.append(np.load(f))
    return out


def set_stats(m):
    """m: (80, H) bool strong sets -> mean pairwise overlap |Si & Sj| / K, identical pairs, inputs used"""
    S = m.T.astype(np.float64)
    ov = (S @ S.T) / K
    iu = np.triu_indices(m.shape[1], 1)
    return dict(overlap=float(ov[iu].mean()), overlap_max=float(ov[iu].max()),
                identical_pairs=int((ov[iu] >= 1.0).sum()), inputs_used=int(m.any(1).sum()))


def main():
    a = sys.argv[1:]
    jobs = [(a[i], int(a[i + 1]), a[i + 2]) for i in range(0, len(a), 3)]
    entries = screen.split()
    cal = screen.zca_cal(entries)
    ex = X.Extractor(dict(V.get(VERSION), in_gain=IN_GAIN), cal)
    _, cal_ents = WP.probe_sets(entries)
    cal_cur = WS.currents(ex, cal_ents)
    nets = {}

    def learner(mode):
        if mode not in nets:
            if mode == "pure":
                exc, hz = WP.calibrate(H, INH, cal_cur, TARGET, init="rand", alpha=0.0, **OVER)
                nets[mode] = (WP.net_for(H, INH, exc, init="rand", alpha=0.0, **OVER), exc, None)
                log(f"[pure] H {H} inh {INH}, no fixed part, uniform random start; exc_scale {exc:.3f} -> {hz:.2f} Hz")
            else:
                assert mode.startswith("ref"), mode
                w0 = sparse_start(H, k=K, weak=0.05, seed=int(mode[3:]))
                WP._W0[mode] = w0
                WP._W0["fixed"] = w0
                exc, hz = WP.calibrate(H, INH, cal_cur, TARGET, init=mode, alpha=0.75, **OVER)
                nets[mode] = (WP.net_for(H, INH, exc, init=mode, alpha=0.75, **OVER), exc, w0.reshape(80, H) > 0.5)
                log(f"[{mode}] F_sparse24 with routing seed {mode[3:]}; exc_scale {exc:.3f} -> {hz:.2f} Hz")
        return nets[mode]
    elig, n_used = eligible(entries)
    log(f"held-out speakers: {len(elig)} eligible (split uses {n_used})")
    rnd = [set_stats(sparse_start(H, k=K, weak=0.0, seed=s).reshape(80, H) > 0) for s in (0, 1, 2)]
    log("random routing seeds 0-2: " + " | ".join(f"overlap {r['overlap']:.3f} used {r['inputs_used']}" for r in rnd))
    for tag, rank, mode in jobs:
        net, exc, seed_set = learner(mode)
        spk, sess = elig[rank]
        feats = features(spk, clips_of(sess), cal)
        seed = X.label_seed(f"routes/{spk}")
        I = np.concatenate([ex.current(f, seed + n) for n, f in enumerate(feats)], 1)
        r = net.run(I, seed, n_epochs=PASSES)
        Wl = net.dense(r["w_last"])                                         # (80, H)
        hz_n = r["hid_counts"] * 1000.0 / I.shape[1]
        m = np.zeros((80, H), bool)
        for j in range(H):
            m[np.argsort(-Wl[:, j], kind="stable")[:K], j] = True
        Wn = Wl / np.maximum(np.linalg.norm(Wl, axis=0, keepdims=True), 1e-12)
        C = Wn.T @ Wn
        iu = np.triu_indices(H, 1)
        kept = None if seed_set is None else float((m & seed_set).sum(0).mean())
        st = dict(tag=tag, rank=rank, mode=mode, kept_from_seed=kept, speaker=spk, sessions=len(sess), clips=len(feats), seconds=I.shape[1] / 1000.0,
                  passes=PASSES, exc_scale=exc, hz_mean=float(hz_n.mean()), hz_min=float(hz_n.min()),
                  silent=int((hz_n < 0.5).sum()), cos_mean=float(C[iu].mean()), cos_max=float(C[iu].max()),
                  **set_stats(m), random=rnd)
        np.save(os.path.join(HERE, "results", f"routes_{tag}.npy"), m.astype(np.uint8))
        json.dump(st, open(os.path.join(HERE, "results", f"routes_{tag}.json"), "w"), indent=1)
        log(f"[{tag}] {spk}: {len(feats)} clips {I.shape[1] / 1000:.0f} s over {len(sess)} sessions, last-pass hidden "
            f"{st['hz_mean']:.1f} Hz (min {st['hz_min']:.1f}, silent {st['silent']}); neuron cosine {st['cos_mean']:.3f} "
            f"(max {st['cos_max']:.3f}); strong-set overlap {st['overlap']:.3f} (max {st['overlap_max']:.2f}, "
            f"identical {st['identical_pairs']}), inputs used {st['inputs_used']}/80"
            + ("" if kept is None else f", routes kept from the seed {kept:.2f}/8"))


if __name__ == "__main__":
    main()

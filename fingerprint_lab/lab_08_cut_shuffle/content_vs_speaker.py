"""content_vs_speaker.py — lab_03 experiment 2: do the converged STDP weights record WHAT was said
more than WHO said it, and does more speech per fingerprint average the content out?

B_hz20_in20 exactly as the screen (screen calibration, in_gain / exc_scale of
lab_02 results/eval_B_hz20_in20.json, real schedule: converge + snapmean). Fingerprint = the
synapse weights w (the snapmean readout). No reader: distances between fingerprints.

lab_02 init_test (15 sessions) found: same clip / other noise seed 8% of the different-speaker
distance, two clips of the same session 51%. Missing there: same speaker, OTHER session (= what the
evaluation scores as a genuine pair).

Step 1 (screen clips): every clean test clip of the screen split (200 speakers x 4 sessions x 2 clips),
plus a second noise seed for the first clip of every session. Pair levels:
  noise     same clip, other noise seed
  sess      same session, other clip
  spk       same speaker, other session
  diff      different speakers
reported as mean distance / mean diff distance (Euclidean on w; also centred cosine). Same levels for
the input rates and the input co-activation C0 (runs/frames.npz of experiment 1), to see whether the
content dominance is already in the input or made by STDP.

Step 2 (more speech): screen test speakers, 2 sessions each with >= 8 utterances in the local vox1.
Per session two disjoint halves A / B of k utterances (each <= 8 s as in the screen), k = 1, 2, 4;
the k clips' zca20 frames are joined and trained as ONE input (same schedule, so 4x the speech per
pass). Plus a second noise seed for A. Same pair levels per k. Diagnostic only: k > 1 gives the SNN
more audio than any baseline gets.

  python content_vs_speaker.py step1
  python content_vs_speaker.py step2       # -> results/content_vs_speaker_step{1,2}.json
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from snnfp import audio, encoders as E, extract as X, variants as V   # noqa: E402
from step0_lags import IN_GAIN, EXC, VERSION   # noqa: E402

NOISE_OFF = 12345                        # as init_test
KS, N_SPK2, MAX_MS = (1, 2, 4), 100, 8000
CORPUS = os.path.join(HERE, "..", "..", "datasets", "vox1")
_W = {}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def _init(cal):
    _W["ex"] = X.Extractor(dict(V.get(VERSION), in_gain=IN_GAIN), cal, EXC)
    _W["cal"] = cal


def _w(feat, seed):
    ex = _W["ex"]
    return ex.net.run(ex.current(feat, seed), seed)["w"].astype(np.float32)

# ═══════════════════════════════════════════════════════════════════════════════
# distances
# ═══════════════════════════════════════════════════════════════════════════════

def levels(F, pid, sid, noise_pairs, rng, n_diff=20000):
    """F (n, D). Mean Euclidean distance and centred cosine per pair level, and / diff."""
    mu = F.mean(0)
    Fc = F - mu
    nrm = np.linalg.norm(Fc, axis=1).clip(1e-12)
    n = len(F)
    a, b = np.triu_indices(n, 1)
    same_spk, same_sess = pid[a] == pid[b], (pid[a] == pid[b]) & (sid[a] == sid[b])
    pairs = dict(sess=(a[same_sess], b[same_sess]), spk=(a[same_spk & ~same_sess], b[same_spk & ~same_sess]))
    dk = np.flatnonzero(~same_spk)
    dk = rng.choice(dk, min(n_diff, len(dk)), replace=False)
    pairs["diff"] = (a[dk], b[dk])
    out = {}
    for k, (i, j) in pairs.items():
        out[k] = dict(dist=float(np.linalg.norm(F[i] - F[j], axis=1).mean()),
                      cos=float(((Fc[i] * Fc[j]).sum(1) / (nrm[i] * nrm[j])).mean()), n=int(len(i)))
    if noise_pairs is not None:
        F0, F1 = noise_pairs
        c0, c1 = F0 - mu, F1 - mu
        out["noise"] = dict(dist=float(np.linalg.norm(F0 - F1, axis=1).mean()),
                            cos=float(((c0 * c1).sum(1) / (np.linalg.norm(c0, axis=1) * np.linalg.norm(c1, axis=1)).clip(1e-12)).mean()),
                            n=int(len(F0)))
    ref = out["diff"]["dist"]
    for v in out.values():
        v["rel"] = v["dist"] / ref
    return {k: out[k] for k in ("noise", "sess", "spk", "diff") if k in out}


def show(name, lv):
    log(f"[{name}] " + "  ".join(f"{k} {v['rel']:.3f} (cos {v['cos']:+.3f}, n {v['n']})" for k, v in lv.items()))

# ═══════════════════════════════════════════════════════════════════════════════
# step 1: screen clips
# ═══════════════════════════════════════════════════════════════════════════════

def _one1(job):
    i, path, seed = job
    return i, seed, _w(np.load(path), seed)


def step1():
    from screen import split, zca_cal
    entries = split()
    cal = zca_cal(entries)
    te = [e for e in entries if e["split"] == "test" and not e["aug"]
          and os.path.exists(os.path.join(HERE, "cache", "zca20", f"{e['idx']:06d}.npy"))]
    first = {}
    for e in te:
        first.setdefault((e["person_id"], e["session_id"]), e["idx"])
    noisy = set(first.values())
    jobs = []
    for e in te:
        p, s = os.path.join(HERE, "cache", "zca20", f"{e['idx']:06d}.npy"), X.label_seed(e["label"])
        jobs.append((e["idx"], p, s))
        if e["idx"] in noisy:
            jobs.append((e["idx"], p, s + NOISE_OFF))
    log(f"[step1] {len(te)} clean test clips, {len(noisy)} noise reruns -> {len(jobs)} STDP runs")
    _init(cal)
    _one1(jobs[0])                                    # JIT before forking
    res, t0 = {}, time.time()
    with mp.get_context("fork").Pool(os.cpu_count() or 2, _init, (cal,)) as pool:
        for n, (i, s, w) in enumerate(pool.imap_unordered(_one1, jobs, 4), 1):
            res[i, s] = w
            if n % 200 == 0 or n == len(jobs):
                log(f"[step1] {n}/{len(jobs)} runs {time.time() - t0:.0f}s")
    seed = {e["idx"]: X.label_seed(e["label"]) for e in te}
    W = np.stack([res[e["idx"], seed[e["idx"]]] for e in te])
    pid, sid = np.array([e["person_id"] for e in te]), np.array([e["session_id"] for e in te])
    pos = {e["idx"]: k for k, e in enumerate(te)}
    nz = sorted(noisy)
    noise = (W[[pos[i] for i in nz]], np.stack([res[i, seed[i] + NOISE_OFF] for i in nz]))
    out = dict(version=VERSION, n_clips=len(te), weights=levels(W, pid, sid, noise, np.random.default_rng(0)))
    show("step1 weights", out["weights"])
    fr_path = os.path.join(HERE, "runs", "sound_types_feats.npz")
    if os.path.exists(fr_path):            # input-side comparison, same clips (experiment 1 features)
        fz, ff = np.load(os.path.join(HERE, "runs", "frames.npz")), np.load(fr_path)
        sel = np.flatnonzero((fz["split"] == "test") & ~fz["aug"])
        P, S = fz["person_ids"][sel], fz["session_ids"][sel]
        rates = fz["in_counts"][sel].astype(np.float32)
        rates /= rates.sum(1, keepdims=True).clip(1)
        for name, F in (("input_rates", rates), ("input_C0", ff["C0"][sel])):
            out[name] = levels(F, P, S, None, np.random.default_rng(0))
            show(f"step1 {name}", out[name])
    json.dump(out, open(os.path.join(HERE, "results", "content_vs_speaker_step1.json"), "w"), indent=1)
    np.savez(os.path.join(HERE, "runs", "content_vs_speaker_step1.npz"), W=W, pid=pid, sid=sid,
             W_noise=noise[1], noise_idx=np.array(nz), idx=np.array([e["idx"] for e in te]))

# ═══════════════════════════════════════════════════════════════════════════════
# step 2: more speech per fingerprint
# ═══════════════════════════════════════════════════════════════════════════════

def pick2(entries, rng):
    spk = sorted({e["person_id"] for e in entries if e["split"] == "test"})
    root = Path(CORPUS)
    pdirs = {p.name: p for b in sorted(root.glob("dev_*")) for p in b.iterdir() if p.is_dir()}
    out = []
    for p in rng.permutation(spk):
        sess = []
        for sdir in sorted(d for d in pdirs[p].iterdir() if d.is_dir()):
            utt = sorted(f for f in sdir.iterdir() if f.suffix.lower() in (".m4a", ".wav"))
            if len(utt) >= 2 * max(KS):
                sess.append((sdir, utt))
        if len(sess) < 2:
            continue
        for j in sorted(rng.choice(len(sess), 2, replace=False)):
            sdir, utt = sess[j]
            u = [str(utt[k]) for k in rng.choice(len(utt), 2 * max(KS), replace=False)]
            out.append(dict(pid=p, sid=sdir.name, A=u[:max(KS)], B=u[max(KS):]))
        if len(out) >= 2 * N_SPK2:
            break
    return out


def _feat(path):
    sig = audio.load(path, MAX_MS)
    return None if sig is None else E.zca_features(sig, _W["cal"]).astype(np.float16).astype(np.float32)   # as the cache


def _one2(job):
    key, paths, seed = job
    fs = [_feat(p) for p in paths]
    if any(f is None for f in fs):
        return key, None
    return key, _w(np.concatenate(fs, 1), seed)


def step2():
    from screen import split, zca_cal
    entries = split()
    cal = zca_cal(entries)
    sess = pick2(entries, np.random.default_rng(2))
    jobs = []
    for n, s in enumerate(sess):
        for k in KS:
            for h in ("A", "B"):
                seed = X.label_seed(f"{s['pid']}/{s['sid']}/{h}{k}")
                jobs.append(((n, k, h, 0), s[h][:k], seed))
            jobs.append(((n, k, "A", 1), s["A"][:k], X.label_seed(f"{s['pid']}/{s['sid']}/A{k}") + NOISE_OFF))
    log(f"[step2] {len(sess)} sessions ({len(sess) // 2} speakers), k = {KS} -> {len(jobs)} STDP runs")
    _init(cal)
    jobs.sort(key=lambda j: -len(j[1]))               # longest first
    _w(np.zeros((40, 50), np.float32), 0)             # JIT before forking (zca20 frames: 40 x T)
    res, t0 = {}, time.time()
    with mp.get_context("fork").Pool(os.cpu_count() or 2, _init, (cal,)) as pool:
        for n, (key, w) in enumerate(pool.imap_unordered(_one2, jobs, 1), 1):
            res[key] = w
            if n % 100 == 0 or n == len(jobs):
                log(f"[step2] {n}/{len(jobs)} runs {time.time() - t0:.0f}s")
    out = dict(version=VERSION, n_sessions=len(sess), ks=KS, levels={})
    for k in KS:
        ok = [n for n in range(len(sess)) if all(res.get((n, k, h, r)) is not None
                                                  for h, r in (("A", 0), ("B", 0), ("A", 1)))]
        rows = [(n, h) for n in ok for h in ("A", "B")]
        F = np.stack([res[n, k, h, 0] for n, h in rows])
        pid = np.array([sess[n]["pid"] for n, _ in rows])
        sid = np.array([sess[n]["sid"] for n, _ in rows])
        noise = (np.stack([res[n, k, "A", 0] for n in ok]), np.stack([res[n, k, "A", 1] for n in ok]))
        out["levels"][k] = levels(F, pid, sid, noise, np.random.default_rng(0))
        show(f"step2 k={k}", out["levels"][k])
    json.dump(out, open(os.path.join(HERE, "results", "content_vs_speaker_step2.json"), "w"), indent=1)
    np.savez(os.path.join(HERE, "runs", "content_vs_speaker_step2.npz"),
             **{f"k{k}_{h}{r}": np.stack([res[n, k, h, r] if res.get((n, k, h, r)) is not None
                                          else np.full_like(res[0, 1, "A", 0], np.nan) for n in range(len(sess))])
                for k in KS for h, r in (("A", 0), ("B", 0), ("A", 1))},
             pid=np.array([s["pid"] for s in sess]), sid=np.array([s["sid"] for s in sess]))


if __name__ == "__main__":
    {"step1": step1, "step2": step2}[sys.argv[1]]()

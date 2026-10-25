"""init_test.py — does per-clip STDP forget its starting weights? (user's hypothesis, 2026-10-25:
"if the starter weights are in some range, it converges to the same pattern regardless".)

B_hz20_in20 (screen calibration), 15 test sessions x 2 clean clips. Each clip is trained 8 passes
(the real schedule, same input current and noise seed) from several starting weights:
  default     today's start: wmax * topo, columns scaled to the cap
  rand1-3     uniform(0, 1) * wmax * topo, columns scaled to the cap (inside the usual range)
  low         default x 0.3 (well below the cap)
  mean50      mean learned weights of 50 training clips (a shared, learned start)
  other       the learned weights of a clip of another speaker (a deliberately wrong start)
and, as the noise floor, default with a different network noise seed.
Distances between fingerprints (snapmean weights over passes 5-8, the real readout), compared with
same-session and different-speaker distances under the default start. Also per pass (weights at
the end of each pass) for default vs rand1 / mean50 / other: how fast the start is forgotten.

  python init_test.py        # prints the tables, writes results/init_test.json
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from snnfp import extract as X, variants as V   # noqa: E402
from snnfp.network import Network, make_params   # noqa: E402

IN_GAIN, EXC = 3.133962171418216, 2.3944493422401965      # results/eval_B_hz20_in20.json meta
CACHE = os.path.join(HERE, "cache", "zca20")


def pick(entries, n_sess=15, n_train=50, seed=0):
    rng = np.random.default_rng(seed)
    te = [e for e in entries if e["split"] == "test" and not e["aug"]]
    by = {}
    for e in te:
        by.setdefault((e["person_id"], e["session_id"]), []).append(e)
    spk_done, sess = set(), []
    for k in rng.permutation(len(by)):
        key = list(by)[k]
        if len(by[key]) >= 2 and key[0] not in spk_done:
            spk_done.add(key[0]); sess.append(by[key][:2])
        if len(sess) == n_sess:
            break
    tr = [e for e in entries if e["split"] == "train" and not e["aug"]]
    train = [tr[k] for k in rng.choice(len(tr), n_train, replace=False)]
    return sess, train


def main():
    from screen import split, zca_cal
    entries = split()
    cal = zca_cal(entries)
    ex = X.Extractor(dict(V.get("B_hz20_in20"), in_gain=IN_GAIN), cal, EXC)
    net, P, g = ex.net, ex.net.P, ex.net.g
    cur = lambda e: ex.current(np.load(os.path.join(CACHE, f"{e['idx']:06d}.npy")), X.label_seed(e["label"]))
    sess, train = pick(entries)

    def colcap(w):
        col = np.bincount(g.post, weights=w, minlength=P.n_hidden)
        return w * np.where(col > 0, P.cap_exc / np.maximum(col, 1e-300), 1.0)[g.post]

    rng = np.random.default_rng(7)
    mean50 = np.mean([net.run(cur(e), X.label_seed(e["label"]))["w"] for e in train], 0)
    starts = dict(default=g.w_init.copy(),
                  **{f"rand{k}": colcap(rng.uniform(0, 1, g.w_init.size) * P.wmax * g.topo) for k in (1, 2, 3)},
                  low=g.w_init * 0.3, mean50=mean50)
    clips = [e for pair in sess for e in pair]
    W, traj = {}, {}
    for c, e in enumerate(clips):
        I, s = cur(e), X.label_seed(e["label"])
        for name, w0 in starts.items():
            W[c, name] = net.run(I, s, w_init=w0)["w"]
        W[c, "noise"] = net.run(I, s + 12345)["w"]
    # 'other': start = default-learned weights of a clip from another session/speaker
    for c, e in enumerate(clips):
        donor = (c + 2) % len(clips) if (c // 2) != ((c + 2) % len(clips)) // 2 else (c + 4) % len(clips)
        W[c, "other"] = net.run(cur(e), X.label_seed(e["label"]), w_init=W[donor, "default"])["w"]
    # per pass: weights at the end of pass k, chaining 1-pass runs (same noise stream for every start)
    for c, e in enumerate(clips[:10]):
        I, s = cur(e), X.label_seed(e["label"])
        for name in ("default", "rand1", "mean50", "other"):
            w = starts[name] if name != "other" else W[(c + 2) % len(clips), "default"]
            wi, out = g.w_inh_init, []
            for k in range(P.n_epochs):
                r = net.run(I, s + k, w_init=w, w_inh_init=wi, n_epochs=1)
                w, wi = r["w_last"], r["w_inh"]
                out.append(w.copy())
            traj[c, name] = np.array(out)

    mu = np.mean([W[c, "default"] for c in range(len(clips))], 0)        # centre, as evaluate.convergence
    d = lambda a, b: float(np.linalg.norm(a - b))
    cos = lambda a, b: float((a - mu) @ (b - mu) / (np.linalg.norm(a - mu) * np.linalg.norm(b - mu) + 1e-12))
    n = len(clips)
    same_sess = [(2 * k, 2 * k + 1) for k in range(len(sess))]
    diff_spk = [(a, b) for a in range(0, n, 2) for b in range(a + 2, n, 2)]
    ref = dict(noise=[(c, c) for c in range(n)])
    rows = {}
    rows["noise seed only (same clip, same start)"] = [(d(W[c, "default"], W[c, "noise"]), cos(W[c, "default"], W[c, "noise"])) for c in range(n)]
    for name in ("rand1", "rand2", "rand3", "low", "mean50", "other"):
        rows[f"start = {name} (same clip, same noise)"] = [(d(W[c, "default"], W[c, name]), cos(W[c, "default"], W[c, name])) for c in range(n)]
    rows["same session, other clip (default start)"] = [(d(W[a, "default"], W[b, "default"]), cos(W[a, "default"], W[b, "default"])) for a, b in same_sess]
    rows["different speakers (default start)"] = [(d(W[a, "default"], W[b, "default"]), cos(W[a, "default"], W[b, "default"])) for a, b in diff_spk]
    ref_d = np.mean([v[0] for v in rows["different speakers (default start)"]])
    print(f"{'pair':48s} {'distance':>9s} {'/ diff spk':>10s} {'cosine':>8s}")
    out = {}
    for k, v in rows.items():
        dist, cs = np.mean([x[0] for x in v]), np.mean([x[1] for x in v])
        out[k] = dict(distance=dist, rel=dist / ref_d, cosine=cs, n=len(v))
        print(f"{k:48s} {dist:9.4f} {dist / ref_d:10.3f} {cs:8.3f}")
    start_gap = {name: float(np.mean([d(starts["default"], starts[name])])) for name in starts}
    print("distance of each START from the default start:", {k: round(v / ref_d, 3) for k, v in start_gap.items()}, "(/ diff spk)")
    print("\nper pass, distance to the default-start run (end-of-pass weights, / diff-spk fingerprint distance):")
    tr_out = {}
    for name in ("rand1", "mean50", "other"):
        dd = np.mean([[d(traj[c, "default"][k], traj[c, name][k]) for k in range(P.n_epochs)] for c in range(10)], 0) / ref_d
        tr_out[name] = dd.tolist()
        print(f"  {name:7s}", " ".join(f"{x:.3f}" for x in dd))
    json.dump(dict(rows=out, start_gap_rel={k: v / ref_d for k, v in start_gap.items()}, per_pass_rel=tr_out,
                   n_sessions=len(sess), version="B_hz20_in20"), open(os.path.join(HERE, "results", "init_test.json"), "w"), indent=1)


if __name__ == "__main__":
    main()

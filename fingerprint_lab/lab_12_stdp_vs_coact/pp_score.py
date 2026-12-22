"""pp_score.py — lab_08_pass_protocol: score fingerprint windows from one 32-pass run's per-pass weights.

A window [a, b] (passes counted from 1, inclusive) = the mean of the per-pass mean weights of passes a..b = the snapmean
a run of b passes with snap_from a-1 would give (reset mode: a pass never depends on later passes; same ticks per pass).
Today's fingerprint = [9, 16].

  python pp_score.py NAME            (reads runs/wpass_NAME.npy + runs/wta_NAME.npz)
  -> results/pp_NAME.json, convergence table + one line per window (weights block, lda + mlp 3 seeds)
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import evaluate as EV   # noqa: E402

WINDOWS = [
    (9, 16),                                   # reference = today's fingerprint (must reproduce L30_s0)
    (16, 16), (15, 16), (13, 16), (1, 16),     # last n of 16 (n 1 / 2 / 4 / 8 = ref) and all 16
    (4, 4), (3, 4), (1, 4),                    # 4 passes in total
    (8, 8), (7, 8), (5, 8),                    # 8 passes
    (12, 12), (11, 12), (9, 12), (7, 12),      # 12 passes
    (24, 24), (17, 24), (13, 24),              # 24 passes
    (32, 32), (25, 32), (17, 32), (9, 32),     # 32 passes
    (1, 1), (2, 2), (3, 3), (6, 6),            # single passes, for the score's convergence curve
]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def main():
    name = sys.argv[1]
    z = np.load(os.path.join(HERE, "runs", f"wta_{name}.npz"))
    wp = np.load(os.path.join(HERE, "runs", f"wpass_{name}.npy"), mmap_mode="r")
    idx, perm = z["idx"], z["perm"]
    n_pass = wp.shape[1]
    # matched like the screen's W: neuron order of each clip = its perm (fixed routing: about the identity)
    Wp = np.stack([np.asarray(wp[i])[:, :, p] for i, p in zip(idx, perm)]).reshape(len(idx), n_pass, -1)   # (n, P, 1920)
    pid, sid = z["person_ids"].astype(str), z["session_ids"].astype(str)
    split, aug = z["split"].astype(str), z["aug"].astype(bool)
    tr, te = (split == "train") & ~aug, (split == "test") & ~aug
    log(f"[{name}] {len(idx)} clips, {n_pass} passes, train {tr.sum()} test {te.sum()}")
    out = dict(name=name, n_pass=n_pass, convergence={}, windows={})

    # ---- convergence (clean test clips), the screen's distance (content_vs_speaker.levels): mean Euclidean distance as a
    #      share of the stranger distance at the same pass. Per pass k: k -> k+1, k -> end state (mean of passes 17-32),
    #      and the reference levels: another clip of the same session, the same speaker in another session.
    T = Wp[te].astype(np.float64)
    tp, ts = pid[te], sid[te]
    n = len(T)
    a_, b_ = np.triu_indices(n, 1)
    same_spk, same_sess = tp[a_] == tp[b_], (tp[a_] == tp[b_]) & (ts[a_] == ts[b_])
    rng = np.random.default_rng(0)
    dk = rng.choice(np.flatnonzero(~same_spk), 20000, replace=False)
    P_ = dict(sess=(a_[same_sess], b_[same_sess]), spk=(a_[same_spk & ~same_sess], b_[same_spk & ~same_sess]),
              diff=(a_[dk], b_[dk]))
    del a_, b_, same_spk, same_sess
    end = T[:, 16:32].mean(1) if n_pass >= 32 else T[:, n_pass // 2:].mean(1)
    dist = lambda A, B: float(np.linalg.norm(A - B, axis=1).mean())
    rows = []
    for k in range(n_pass):
        Wk = T[:, k]
        lv = {key: dist(Wk[i], Wk[j]) for key, (i, j) in P_.items()}
        step = dist(Wk, T[:, k + 1]) if k + 1 < n_pass else float("nan")
        to_end = dist(Wk, end)
        r = dict(pass_=k + 1, step=step / lv["diff"], to_end=to_end / lv["diff"], sess=lv["sess"] / lv["diff"],
                 spk=lv["spk"] / lv["diff"], stranger_abs=lv["diff"])
        rows.append(r)
        log(f"[{name} conv] pass {k + 1:2d}: to next pass {r['step']:.4f}  to end {r['to_end']:.4f}  | same session "
            f"{r['sess']:.3f}  same speaker {r['spk']:.3f}  (stranger = 1, abs {lv['diff']:.4f})")
    out["convergence"] = rows
    out["pairs"] = {k: int(len(v[0])) for k, v in P_.items()}

    # ---- readers per window (weights block, as the screen's "weights")
    for a, b in WINDOWS:
        if b > n_pass:
            continue
        d = dict(W=Wp[:, a - 1:b].astype(np.float64).mean(1).astype(np.float32), pid=pid, sid=sid, split=split, aug=aug)
        E = EV.LDAReader().fit(d, ("W",), tr).embed(d, te)
        e, sd = EV.eer_with_floor(E, pid[te], sid[te])
        v = [EV.mlp_eer(d, ("W",), s) for s in (1, 2, 3)]
        out["windows"][f"{a}-{b}"] = dict(a=a, b=b, lda=e, lda_sd=sd, mlp=float(np.mean(v)), mlp_sd=float(np.std(v, ddof=1)),
                                          mlp_seeds=v)
        log(f"[{name}] window {a:2d}-{b:2d} ({b - a + 1:2d} passes averaged, {b:2d} run)  lda {e:.4f} (±{sd:.4f})  "
            f"mlp {np.mean(v):.4f} ± {np.std(v, ddof=1):.4f}")
        json.dump(out, open(os.path.join(HERE, "results", f"pp_{name}.json"), "w"), indent=1)
    log(f"[{name}] done")


if __name__ == "__main__":
    main()

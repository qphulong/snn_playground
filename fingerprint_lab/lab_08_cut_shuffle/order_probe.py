"""order_probe.py — lab_07 data side, step 1 (user 2026-11-19: "the first epoch we may go ABC the second may go BAC"):
do the converged weights change when the pass order changes? Champion network (F_sparse24, routing 0), 15 s clips.

Per clip: weights with the normal schedule (same), then perm3 / rot / crop, compared with `same` by correlation over the
1,920 weights. Yardsticks: the same clip with another hidden-noise seed (how far a run moves on its own), and another clip
of the same session / of another speaker (how far the weights move between clips).
If an order option moves the weights no more than the noise seed, it cannot change the fingerprint -> no screen.

  python order_probe.py [CACHE cache_j3x8000/zca20] [N_CLIPS 16]  -> results/order_probe.json
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def main():
    cache = sys.argv[1] if len(sys.argv) > 1 else "cache_j3x8000/zca20"
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 16
    import wta_screen as S
    import wta_probe as WP
    from screen import split, zca_cal
    from snnfp import extract as X, variants as V
    from snnfp.network import DEFAULTS
    from snnfp.fullwta import sparse_start
    from step0_lags import IN_GAIN, VERSION
    S._W["cache"] = os.path.join(HERE, cache)
    ents = split()
    ex = X.Extractor(dict(V.get(VERSION), in_gain=IN_GAIN), zca_cal(ents))
    te = [e for e in ents if e["split"] == "test" and not e["aug"]]
    by = {}
    for e in te:
        by.setdefault((e["person_id"], e["session_id"]), []).append(e)
    have = lambda e: os.path.exists(os.path.join(S._W["cache"], f"{e['idx']:06d}.npy"))
    pairs = [v[:2] for v in by.values() if len(v) >= 2 and have(v[0]) and have(v[1])][:n]
    base = dict(tau_vth=2000.0, vth_jump=0.05, n_epochs=16, snap_from=8,
                **{k: DEFAULTS[k] * 0.25 for k in ("apre", "apost", "a3pre", "a3post")})
    w0 = sparse_start(24)
    exc = float(sys.argv[3]) if len(sys.argv) > 3 else 23.565       # lab_06 J15_s0 calibration
    nets = {k: WP.FullWTANetwork(WP.make_full_params(n_hidden=24, inh=1.0, exc_scale=exc, **base, **o), w0=w0, fixed=w0, alpha=0.75)
            for k, o in dict(same={}, perm3=dict(pass_order="perm3"), rot=dict(pass_order="rot"),
                            crop60=dict(pass_order="crop", crop_frac=0.6), crop33=dict(pass_order="crop", crop_frac=1 / 3)).items()}
    rows = {k: [] for k in ("noise_seed", "perm3", "rot", "crop60", "crop33", "same_session_clip", "other_speaker")}
    W_same = []
    for a, b in pairs:
        f, s = S.feat_of(a), X.label_seed(a["label"])
        I = ex.current(f, s)
        w = {k: net.run(I, s)["w"] for k, net in nets.items()}
        w_noise = nets["same"].run(I, s + 1000)["w"]
        fb, sb = S.feat_of(b), X.label_seed(b["label"])
        w_b = nets["same"].run(ex.current(fb, sb), sb)["w"]
        c = lambda x, y: float(np.corrcoef(x, y)[0, 1])
        rows["noise_seed"].append(c(w["same"], w_noise))
        for k in ("perm3", "rot", "crop60", "crop33"):
            rows[k].append(c(w["same"], w[k]))
        rows["same_session_clip"].append(c(w["same"], w_b))
        W_same.append(w["same"])
        print(a["idx"], f.shape[1], {k: round(v[-1], 4) for k, v in rows.items() if v}, flush=True)
    W_same = np.array(W_same)
    for i in range(len(W_same)):
        rows["other_speaker"].append(float(np.corrcoef(W_same[i], W_same[(i + 1) % len(W_same)])[0, 1]))
    # distances as 1 - corr, relative to the noise-seed distance
    out = {k: dict(corr_mean=float(np.mean(v)), dist_mean=float(np.mean(1 - np.array(v)))) for k, v in rows.items()}
    dn = out["noise_seed"]["dist_mean"]
    for k in out:
        out[k]["dist_vs_noise"] = out[k]["dist_mean"] / dn
    out["n_clips"] = len(pairs)
    out["cache"] = cache
    json.dump(out, open(os.path.join(HERE, "results", "order_probe.json"), "w"), indent=1)
    for k, v in out.items():
        if isinstance(v, dict):
            print(f"{k:18s} corr {v['corr_mean']:.4f}  1-corr {v['dist_mean']:.5f}  x noise {v['dist_vs_noise']:.2f}")


if __name__ == "__main__":
    main()

"""ctrl12.py — lab_12 phase H controls (same split / readers).

  dims    idea 1: the 6-piece reader gives LDA 6 x 200 PCA dims; is the lda gain time or just more dims?
          final trio / C2 read with ONE block of 1200 PCA dims (lda only), and the SG48 pieces (lda + mlp; seq12 SG48
          was killed by memory next to another job).
  clip    idea 2: N2S (rate-normalised pair STDP minus chance, symmetric part) is good on lda, bad on mlp: outliers from
          small counts? Same features clipped per feature to the train 1st..99th percentile.

  pcamlp  the mlp reads raw features (BatchNorm, no PCA), so 69k-dim pieces overfit. Fair reader for every set: the
          lda reader's own front (per block: standardise, 200 PCA dims whitened, fit on train) feeds the mlp.
          Sets: final trios, 6 pieces (SG24, SG48), C2, C2 pieces, lagged C2, kernel C2, N2S_20, pieces48 + N2S_20.

  python ctrl12.py dims | clip | pcamlp        -> results/ctrl12_<cmd>.json
"""
import json
import os
import sys
import time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import c0_control as C0   # noqa: E402
import evaluate as EV   # noqa: E402
import inpair12 as IP   # noqa: E402


def base():
    f = np.load(os.path.join(HERE, "runs", "c0_M20.npz"))
    z0, _ = C0.trio_weights(["H48_s0", "H48_s1", "H48_s2"])
    assert np.array_equal(f["idx"], z0["idx"])
    return f, dict(IA=EV._norm_act(f["in_counts"].astype(np.float32)), C0all=f["C0all"],
                   pid=z0["person_ids"].astype(str), sid=z0["session_ids"].astype(str),
                   split=z0["split"].astype(str), aug=z0["aug"].astype(bool))


def run_sets(d, sets, path, mlp=()):
    tr = (d["split"] == "train") & ~d["aug"]
    te = (d["split"] == "test") & ~d["aug"]
    out = dict(dims={}, lda={}, mlp={})
    for name, blk in sets.items():
        out["dims"][name] = int(sum(d[b].shape[1] for b in blk))
        E = EV.LDAReader().fit(d, blk, tr).embed(d, te)
        e, sd = EV.eer_with_floor(E, d["pid"][te], d["sid"][te])
        out["lda"][name] = dict(eer=e, sd=sd)
        msg = ""
        if name in mlp:
            v = [EV.mlp_eer(d, blk, s) for s in (1, 2, 3)]
            out["mlp"][name] = dict(eer=float(np.mean(v)), sd=float(np.std(v, ddof=1)), seeds=v)
            msg = f"  mlp {np.mean(v):.4f} ± {np.std(v, ddof=1):.4f} {np.round(v, 4).tolist()}"
        print(time.strftime("%H:%M:%S"), f"[ctrl] {name:16s} dims {out['dims'][name]:6d} lda {e:.4f} (±{sd:.4f}){msg}",
              flush=True)
        json.dump(out, open(path, "w"), indent=1)


def dims():
    import seq12 as SQ
    f, d = base()
    sets = {}
    for tag in ("SG24", "SG48"):
        runs = [f"{tag}_s{k}" for k in range(3)]
        _, WJ = C0.trio_weights(runs)
        d[f"{tag}_F"] = d[f"{tag}_Fx"] = WJ
        EV.PCA_DIMS.update({f"{tag}_F": 200, f"{tag}_Fx": 1200})
        sets[f"{tag}_final_pca200"] = (f"{tag}_F",)
        sets[f"{tag}_final_pca1200"] = (f"{tag}_Fx",)
        if tag == "SG48":
            WS = SQ.pieces(runs)
            for k in range(WS.shape[1]):
                d[f"P48_{k}"] = WS[:, k]
                EV.PCA_DIMS[f"P48_{k}"] = 200
            del WS
            sets["SG48_pieces"] = tuple(f"P48_{k}" for k in range(6))
    d["C0allx"] = d["C0all"]
    EV.PCA_DIMS.update(C0all=200, C0allx=1200)
    sets.update(c2_pca200=("IA", "C0all"), c2_pca1200=("IA", "C0allx"))
    run_sets(d, sets, os.path.join(HERE, "results", "ctrl12_dims.json"), mlp=("SG48_pieces",))


def clip():
    f, d = base()
    p = np.load(IP.NPZ)
    assert np.array_equal(f["idx"], p["idx"])
    n = f["in_counts"].astype(np.float64)
    Tms = np.load(os.path.join(HERE, "runs", "wta_H48_s0.npz"))["T"].astype(np.float64)
    sq = np.sqrt(n[:, :, None] * n[:, None, :]) + 1e-9
    tr = (d["split"] == "train") & ~d["aug"]
    sets = {}
    for tau in IP.TAUS:
        F = np.zeros((len(n), 80, 80)); F[:, IP.OFF] = p[f"F{tau}"] * (Tms[:, None] / 1000.0)
        dd = np.exp(-1.0 / tau)
        E = n[:, :, None] * n[:, None, :] / Tms[:, None, None] * dd / (1 - dd)
        N = (F - E) / sq
        W = IP.APRE * N + IP.APOST * N.transpose(0, 2, 1)
        del F, E, N
        S = (W + W.transpose(0, 2, 1))[:, IP.IU[0], IP.IU[1]].astype(np.float32)
        del W
        lo, hi = np.percentile(S[tr], 1, axis=0), np.percentile(S[tr], 99, axis=0)
        d[f"N2Sc_{tau}"] = np.clip(S, lo, hi)
        EV.PCA_DIMS[f"N2Sc_{tau}"] = 200
        sets[f"N2Sc_{tau}_rates"] = (f"N2Sc_{tau}", "IA")
        print(time.strftime("%H:%M:%S"), f"[ctrl] N2S tau {tau}: |value| 99.9th pct {np.percentile(np.abs(S), 99.9):.3g}, "
              f"max {np.abs(S).max():.3g}, median {np.median(np.abs(S)):.3g}", flush=True)
    run_sets(d, sets, os.path.join(HERE, "results", "ctrl12_clip.json"), mlp=tuple(sets))


def n2s(f, p, tau):
    n = f["in_counts"].astype(np.float64)
    Tms = np.load(os.path.join(HERE, "runs", "wta_H48_s0.npz"))["T"].astype(np.float64)
    F = np.zeros((len(n), 80, 80)); F[:, IP.OFF] = p[f"F{tau}"] * (Tms[:, None] / 1000.0)
    dd = np.exp(-1.0 / tau)
    F -= n[:, :, None] * n[:, None, :] / Tms[:, None, None] * dd / (1 - dd)
    F /= np.sqrt(n[:, :, None] * n[:, None, :]) + 1e-9
    W = IP.APRE * F + IP.APOST * F.transpose(0, 2, 1)
    return (W + W.transpose(0, 2, 1))[:, IP.IU[0], IP.IU[1]].astype(np.float32)


def pcamlp():
    import seq12 as SQ
    f, d = base()
    p = np.load(IP.NPZ)
    g = np.load(os.path.join(HERE, "runs", "lag_M20.npz"))
    assert np.array_equal(f["idx"], p["idx"]) and np.array_equal(f["idx"], g["idx"])
    tr = (d["split"] == "train") & ~d["aug"]
    te = (d["split"] == "test") & ~d["aug"]
    allm = np.ones(len(d["pid"]), bool)
    out = dict(dims={}, lda={}, mlp={})
    path = os.path.join(HERE, "results", "ctrl12_pcamlp.json")

    def score(name, blk):
        r = EV.LDAReader().fit(d, blk, tr)
        e, sd = EV.eer_with_floor(r.embed(d, te), d["pid"][te], d["sid"][te])
        dz = dict(Z=r._pca(d, allm).astype(np.float32), pid=d["pid"], sid=d["sid"], split=d["split"], aug=d["aug"])
        v = [EV.mlp_eer(dz, ("Z",), s) for s in (1, 2, 3)]
        out["dims"][name] = int(dz["Z"].shape[1])
        out["lda"][name] = dict(eer=e, sd=sd)
        out["mlp"][name] = dict(eer=float(np.mean(v)), sd=float(np.std(v, ddof=1)), seeds=v)
        print(time.strftime("%H:%M:%S"), f"[pcamlp] {name:16s} reader dims {out['dims'][name]:5d} lda {e:.4f} (±{sd:.4f})  "
              f"mlp {np.mean(v):.4f} ± {np.std(v, ddof=1):.4f} {np.round(v, 4).tolist()}", flush=True)
        json.dump(out, open(path, "w"), indent=1)
    for k in ("C0all", "L1", "K20", "N2S20"):
        EV.PCA_DIMS[k] = 200
    d.update(L1=g["L1"].astype(np.float32), K20=p["K20"], N2S20=n2s(f, p, 20))
    SEG = p["SEG"].astype(np.float32)
    for k in range(6):
        d[f"CS{k}"] = SEG[:, k]; EV.PCA_DIMS[f"CS{k}"] = 200
    del SEG
    score("c2", ("IA", "C0all"))
    score("c2_lag1", ("IA", "C0all", "L1"))
    score("kernel_c2_20", ("K20", "IA"))
    score("N2S_20", ("N2S20", "IA"))
    score("c2_pieces", ("IA",) + tuple(f"CS{k}" for k in range(6)))
    for tag in ("SG24", "SG48"):
        runs = [f"{tag}_s{k}" for k in range(3)]
        _, d["WJ"] = C0.trio_weights(runs); EV.PCA_DIMS["WJ"] = 200
        score(f"{tag}_final", ("WJ",))
        WS = SQ.pieces(runs)
        for k in range(6):
            d[f"WS{k}"] = np.ascontiguousarray(WS[:, k]); EV.PCA_DIMS[f"WS{k}"] = 200
        del WS
        score(f"{tag}_pieces", tuple(f"WS{k}" for k in range(6)))
    score("SG48_pieces_N2S", tuple(f"WS{k}" for k in range(6)) + ("N2S20", "IA"))
    score("SG48_pieces_c2", tuple(f"WS{k}" for k in range(6)) + ("IA", "C0all"))


if __name__ == "__main__":
    {"dims": dims, "clip": clip, "pcamlp": pcamlp}[sys.argv[1]]()

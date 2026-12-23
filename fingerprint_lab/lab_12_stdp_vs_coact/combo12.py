import os, sys, json, time, numpy as np
HERE = "/home/qphulong/workspace/snn_playground/fingerprint_lab/lab_12_stdp_vs_coact"; sys.path.insert(0, HERE); os.chdir(HERE)
import evaluate as EV, ctrl12 as CT, inpair12 as IP, seq12 as SQ
f, d = CT.base(); p = np.load(IP.NPZ); q = np.load("runs/leaky.npz")
tr = (d["split"] == "train") & ~d["aug"]; te = (d["split"] == "test") & ~d["aug"]; allm = np.ones(len(d["pid"]), bool)
out = dict(lda={}, mlp={})
def score(name, blk):
    r = EV.LDAReader().fit(d, blk, tr); e, sd = EV.eer_with_floor(r.embed(d, te), d["pid"][te], d["sid"][te])
    dz = dict(Z=r._pca(d, allm).astype(np.float32), pid=d["pid"], sid=d["sid"], split=d["split"], aug=d["aug"])
    v = [EV.mlp_eer(dz, ("Z",), s) for s in (1, 2, 3)]
    out["lda"][name] = dict(eer=e, sd=sd); out["mlp"][name] = dict(eer=float(np.mean(v)), sd=float(np.std(v, ddof=1)), seeds=v)
    print(time.strftime("%H:%M:%S"), f"[combo] {name:22s} lda {e:.4f}  mlp {np.mean(v):.4f} ± {np.std(v, ddof=1):.4f}", flush=True)
    json.dump(out, open("results/combo12.json", "w"), indent=1)
d["N2S20"] = CT.n2s(f, p, 20); EV.PCA_DIMS.update(N2S20=200, C0all=200)
score("N2S20_plus_c2", ("N2S20", "IA", "C0all"))
LC = q["LC10"].astype(np.float32)
for k in range(6): d[f"LC{k}"] = np.ascontiguousarray(LC[:, k]); EV.PCA_DIMS[f"LC{k}"] = 200
del LC
WS = SQ.pieces([f"SG48_s{k}" for k in range(3)])
for k in range(6): d[f"WS{k}"] = np.ascontiguousarray(WS[:, k]); EV.PCA_DIMS[f"WS{k}"] = 200
del WS
score("leaky10_plus_SG48pieces", ("IA",) + tuple(f"LC{k}" for k in range(6)) + tuple(f"WS{k}" for k in range(6)))

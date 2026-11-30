"""leak_check.py — lab_03: is the F_sparse24 backend result (vox1 EER 0.109, v75) partly a
"which Kaggle session computed this" signature instead of voice?

Each vox1 shard (dev_01..07) was extracted in its own Kaggle session, and every speaker lives in
exactly one shard. The fully connected WTA network is chaotic (tiny float differences can change
the winner), so a machine-dependent trace in the weights could let the backend reject cross-shard
impostor pairs without hearing the voice.

A. Shard decoding on held-out speakers (speaker-grouped 2-fold): logistic regression predicts the
   shard from weights / input rates / hidden rates / backend embedding. Input rates = what the
   data itself says about the shard (VoxCeleb1 ids are alphabetical, so ~chance expected).
   Weights clearly above input = a session signature.
B. Re-score the backend embeddings (v75 real, v76 shuffled-weights control) with impostor pairs
   restricted to the SAME shard. Genuine pairs are same-shard anyway. If EER(same-shard) ~ EER(all),
   cross-shard pairs were not easier -> no leak.

  python leak_check.py [--data leak_data] [--ckpt leak_data/backend]   # -> results/leak_check.json

lab_04, networks joined (F_sparse24x3): the fingerprint is the three networks side by side, all from one session per shard.
  python leak_check.py --join F_sparse24_s1,F_sparse24_s2 --real v78_best_F_sparse24_join3.pt \\
      --shuffled v79_best_F_sparse24_shufW_join3.pt --names v78_real,v79_shuffled --out leak_check_join3.json
"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np   # noqa: E402
import torch   # noqa: E402

import ann_backend as AB   # noqa: E402


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def shard_decoding(X, shard, groups, seed=0):
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    accs = []
    for tr, te in GroupKFold(2).split(X, shard, groups):
        steps = [StandardScaler()]
        if X.shape[1] > 200:
            steps.append(PCA(200, random_state=seed))
        clf = make_pipeline(*steps, LogisticRegression(max_iter=2000, C=1.0))
        clf.fit(X[tr], shard[tr])
        accs.append(float((clf.predict(X[te]) == shard[te]).mean()))
    return float(np.mean(accs)), accs


@torch.no_grad()
def eer_by_shard_mode(E, spk, ses, shard, bins=4000, block=1024):
    """eer with impostors: all / same shard only / cross shard only (same-session genuine excluded)."""
    E = torch.as_tensor(E)
    spk, ses, shard = (torch.as_tensor(x) for x in (spk, ses, shard))
    N = len(E)
    gen = np.zeros(bins)
    imp = {k: np.zeros(bins) for k in ("all", "same_shard", "cross_shard")}
    cross_gen = 0
    for s in range(0, N, block):
        S = E[s:s + block] @ E.T
        r = torch.arange(s, min(s + block, N))
        ss = spk[r, None] == spk[None]
        se = ses[r, None] == ses[None]
        sh = shard[r, None] == shard[None]
        h = lambda m: torch.histc(S[m], bins, -1, 1).numpy()  # noqa: E731
        gen += h(ss & ~se)
        cross_gen += int((ss & ~sh).sum())
        imp["all"] += h(~ss)
        imp["same_shard"] += h(~ss & sh)
        imp["cross_shard"] += h(~ss & ~sh)
    out = {k: AB.eer_from_hist(gen, v) for k, v in imp.items()}
    out["n_imp"] = {k: float(v.sum()) for k, v in imp.items()}
    out["genuine_cross_shard_pairs"] = cross_gen
    return out


def per_shard_eer(E, spk, ses, shard):
    return {int(k): AB.verify(torch.as_tensor(E[shard == k]), spk[shard == k], ses[shard == k],
                              torch.device("cpu"))["eer"] for k in np.unique(shard)}


def embed(ckpt, d, shuffle):
    st = torch.load(ckpt, map_location="cpu", weights_only=True)
    g = dict(n_bands=d["W"].shape[-1], hpb=1) if st["args"].get("join") else AB.GEOM["F"]   # as ann_backend
    net = AB.AttnNet(d["in_idx"], d["IR"].shape[1], g["n_bands"], g["hpb"], st["args"]["d"],
                     st["args"]["layers"], st["args"]["heads"])
    net.load_state_dict(st["net"])
    d = dict(d)
    d.pop("WIDX", None)
    if shuffle:   # own permutation (the run's exact one needs vox2 loaded first): still other-speaker weights
        AB.shuffle_weights(d, np.random.default_rng(1235))
    torch.set_num_threads(os.cpu_count() or 2)
    return AB.embed(net, d, torch.device("cpu")).numpy(), st["row"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(HERE, "leak_data"))
    ap.add_argument("--ckpt", default=os.path.join(HERE, "leak_data", "backend"))
    ap.add_argument("--version", default="F_sparse24", help="base version, as ann_backend --version")
    ap.add_argument("--join", default="", help="other versions to join, as ann_backend --join")
    ap.add_argument("--real", default="v75_best_F_sparse24.pt")
    ap.add_argument("--shuffled", default="v76_best_F_sparse24_shufW.pt")
    ap.add_argument("--names", default="v75_real,v76_shuffled")
    ap.add_argument("--out", default="leak_check.json")
    a = ap.parse_args()
    files = AB.shard_files(a.data, a.version, "vox1")
    join = [v for v in a.join.split(",") if v]
    extra_h = 0
    for v in join:
        with np.load(AB.shard_files(a.data, v, "vox1")[0]) as z:
            extra_h += z["hid_counts"].shape[1]
    d = AB.load(files, extra_h=extra_h)
    if join:
        AB.append_networks(d, [AB.shard_files(a.data, v, "vox1") for v in join])
    ns = [len(np.load(f)["person_ids"]) for f in files]
    shard = np.repeat(np.arange(1, len(files) + 1), ns)
    spk, _ = AB.codes(d["PID"])
    ses, _ = AB.codes(d["SID"])
    assert all(len(np.unique(shard[spk == k])) == 1 for k in np.unique(spk)), "speaker in 2 shards"
    chance = float(np.bincount(shard).max() / len(shard))
    log(f"{len(shard)} rows, {spk.max() + 1} speakers, shards {np.bincount(shard)[1:].tolist()}, "
        f"chance (majority) {chance:.3f}")
    out = dict(rows=len(shard), chance=chance, decoding={}, rescoring={})

    log("A. shard decoding (speaker-grouped 2-fold)")
    feats = dict(input_rates=d["IR"].astype(np.float32), hidden_rates=d["HR"].astype(np.float32),
                 weights=d["W"].reshape(len(shard), -1).astype(np.float32))
    feats["input+hidden"] = np.concatenate([feats["input_rates"], feats["hidden_rates"]], 1)
    for name, X in feats.items():
        m, accs = shard_decoding(X, shard, spk)
        out["decoding"][name] = dict(acc=m, folds=accs)
        log(f"  {name:14s} acc {m:.3f}  (chance {chance:.3f})")

    log("B. backend re-scoring")
    real, shuffled = a.names.split(",")
    for tag, f, shuf in ((real, a.real, False), (shuffled, a.shuffled, True)):
        E, row = embed(os.path.join(a.ckpt, f), d, shuf)
        r = eer_by_shard_mode(E, spk, ses, shard)
        r["per_shard"] = per_shard_eer(E, spk, ses, shard)
        r["kaggle_best_row_eer"] = row["eer"]
        m, accs = shard_decoding(E, shard, spk)
        r["embedding_shard_decoding"] = m
        out["rescoring"][tag] = r
        log(f"  {tag}: kaggle {row['eer']:.4f} | here all {r['all']:.4f} same-shard {r['same_shard']:.4f} "
            f"cross-shard {r['cross_shard']:.4f} | per shard " +
            " ".join(f"{k}:{v:.3f}" for k, v in r["per_shard"].items()) + f" | embedding->shard acc {m:.3f}")
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    json.dump(out, open(os.path.join(HERE, "results", a.out), "w"), indent=1)
    log(f"-> results/{a.out}")


if __name__ == "__main__":
    main()

"""evaluate.py — score screened versions (runs/*.npz) on the local split.

  python evaluate.py A_champ B_r5 ...        # writes results/eval_<version>.json, prints a table
  python evaluate.py --mlp A_champ ...       # also the trained reader (3 seeds, slower)

What is measured (all on the 200 held-out test speakers, never seen in training):

1. Speaker verification EER, session-free (pairs from the same session are excluded, as in
   ann_backend), for several feature CONTROLS fed to the same reader:
     full    = weights + input rates + hidden rates
     rates   = input rates + hidden rates          (what the weights must beat)
     input   = input rates alone                   (what the whole SNN must beat)
     weights = weights alone                       (identity carried by STDP weights)
   Readers:
     lda : block-wise PCA (per feature block) -> shrinkage LDA on the 600 train speakers ->
           cosine. Deterministic, seconds.
     mlp : ann_backend's MLP reader (2x256, AAM-softmax, PK sampling), dev-early-stopped,
           3 seeds. Optional (--mlp).
2. Session convergence (the SNN's design goal: same session -> same fingerprint), no
   learned reader: AUC that a same-session pair of raw weight images is more similar than
   a different-speaker pair (and than a same-speaker different-session pair).
3. Robustness: EER when each test session's first utterance is replaced by its augmented copy
   (noise / babble / reverb), lda reader.
4. Health: hidden / input rate, silent hidden units, cost.
Noise floor: half-sample SD of each EER (200 random halves of the test speakers).

Versions with L2 heads (lab_02) get four more controls per head h (L1 controls unchanged):
     h.w     = the head's weights alone
     h.ww    = L1 weights + head weights
     h.rates = input rates + L1 rates + head rates   (what the two weight layers must beat)
     h.full  = everything

Versions with delay taps (lab_02 experiment 3, D > 1 taps) get two more controls: the taps
collapsed back into one weight per input->hidden pair (sum over taps), so the reader keeps the
weights' strength but loses WHEN each input mattered:
     tapsum.weights = summed weights alone        (vs weights: does the lag carry identity?)
     tapsum.full    = summed weights + rates      (vs full)
A control may also be given as a tuple of feature-block keys (step0_lags.py).
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "4")

import argparse
import json
import sys

import numpy as np
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "runs")
RESULTS = os.path.join(HERE, "results")
CONTROLS = ("full", "rates", "input", "weights")
PCA_DIMS = dict(W=200, IA=100, HA=100)
HEAD_CONTROLS = ("w", "ww", "rates", "full")
TAP_CONTROLS = ("tapsum.weights", "tapsum.full")


def pca_dims(key):
    return PCA_DIMS.get(key, PCA_DIMS["W"] if key.startswith("W") else PCA_DIMS["HA"])


def log(*a):
    import time
    print(time.strftime("%H:%M:%S"), *a, flush=True)
N_HALVES = 200

# ═══════════════════════════════════════════════════════════════════════════════
# Data
# ═══════════════════════════════════════════════════════════════════════════════

def _norm_act(c):
    """ann_backend's per-sample activity: counts / 99th percentile, clipped to [0, 1]."""
    d = np.percentile(c, 99, axis=1, keepdims=True)
    return np.clip(c / np.maximum(d, 1e-9), 0, 1) * (d > 0)


def load(name):
    z = np.load(os.path.join(RUNS, f"{name}.npz"), allow_pickle=False)
    d = dict(W=z["weights"].reshape(len(z["labels"]), -1).astype(np.float32),
             IA=_norm_act(z["in_counts"].astype(np.float32)),
             HA=_norm_act(z["hid_counts"].astype(np.float32)),
             ic=z["in_counts"].astype(np.float64), hc=z["hid_counts"].astype(np.float64),
             T=z["T"].astype(np.float64), pid=z["person_ids"].astype(str),
             sid=z["session_ids"].astype(str), lab=z["labels"].astype(str),
             split=z["split"].astype(str), aug=z["aug"], meta=json.loads(str(z["meta_json"])))
    d["heads"] = d["meta"].get("heads") or []
    d["n_taps"] = len(d["meta"]["spec"]["net"].get("delays", (0,)))
    if d["n_taps"] > 1:
        d["Wsum"] = d["W"].reshape(len(d["W"]), d["n_taps"], -1).sum(1)
    for h in d["heads"]:
        d[f"W_{h}"] = z[f"weights_{h}"].reshape(len(z["labels"]), -1).astype(np.float32)
        d[f"HA_{h}"] = _norm_act(z[f"hid_counts_{h}"].astype(np.float32))
        d[f"hc_{h}"] = z[f"hid_counts_{h}"].astype(np.float64)
    return d


def controls(d):
    return (list(CONTROLS) + [f"{h}.{k}" for h in d["heads"] for k in HEAD_CONTROLS]
            + (list(TAP_CONTROLS) if d["n_taps"] > 1 else []))


def blocks(control):
    if isinstance(control, tuple):
        return control
    if control in TAP_CONTROLS:
        return dict(weights=("Wsum",), full=("Wsum", "IA", "HA"))[control.split(".")[1]]
    if "." in control:
        h, k = control.split(".")
        return dict(w=(f"W_{h}",), ww=("W", f"W_{h}"), rates=("IA", "HA", f"HA_{h}"),
                    full=("W", f"W_{h}", "IA", "HA", f"HA_{h}"))[k]
    return dict(full=("W", "IA", "HA"), rates=("IA", "HA"), input=("IA",),
                weights=("W",))[control]

# ═══════════════════════════════════════════════════════════════════════════════
# Scoring
# ═══════════════════════════════════════════════════════════════════════════════

def eer(gen, imp):
    s = np.concatenate([gen, imp])
    y = np.concatenate([np.ones(len(gen)), np.zeros(len(imp))])
    o = np.argsort(-s, kind="stable")
    y = y[o]
    tp = np.cumsum(y) / max(len(gen), 1)          # 1 - FRR
    fp = np.cumsum(1 - y) / max(len(imp), 1)      # FAR
    frr = 1 - tp
    k = int(np.argmin(np.abs(frr - fp)))
    return float((frr[k] + fp[k]) / 2)


def pair_scores(E, pid, sid, rows=None, cols=None):
    """Cosine scores; genuine = same speaker / different session; same-session pairs dropped.
    rows/cols: index sets for queries and gallery (default: all-vs-all upper triangle)."""
    E = E / np.linalg.norm(E, axis=1, keepdims=True).clip(1e-12)
    if rows is None:
        S = E @ E.T
        iu = np.triu_indices(len(E), 1)
        a, b = iu
    else:
        S = E[rows] @ E[cols].T
        a, b = np.meshgrid(np.arange(len(rows)), np.arange(len(cols)), indexing="ij")
        a, b = a.ravel(), b.ravel()
        a, b = np.asarray(rows)[a], np.asarray(cols)[b]
        S = S.ravel()
    keep = ~((pid[a] == pid[b]) & (sid[a] == sid[b])) & (a != b)
    s = S[iu][keep] if rows is None else S[keep]
    same = (pid[a] == pid[b])[keep]
    return s, same, a[keep], b[keep]


def eer_with_floor(E, pid, sid, seed=0, **kw):
    s, same, a, b = pair_scores(E, pid, sid, **kw)
    full = eer(s[same], s[~same])
    spk, code = np.unique(pid, return_inverse=True)
    ca, cb = code[a], code[b]
    rng = np.random.default_rng(seed)
    halves = []
    for _ in range(N_HALVES):
        sel = np.zeros(len(spk), bool)
        sel[rng.choice(len(spk), len(spk) // 2, replace=False)] = True
        m = sel[ca] & sel[cb]
        halves.append(eer(s[same & m], s[~same & m]))
    # SD of a half-sample EER ~ sqrt(2) x SD of the full-sample EER
    return full, float(np.std(halves) / np.sqrt(2))


class LDAReader:
    def fit(self, d, ctrl, tr):
        self.parts = []
        for k in blocks(ctrl):
            X = d[k][tr]
            mu, sd = X.mean(0), X.std(0) + 1e-6
            n = min(pca_dims(k), X.shape[1], X.shape[0] - 1)
            pca = PCA(n, whiten=True, random_state=0).fit((X - mu) / sd)
            self.parts.append((k, mu, sd, pca))
        Z = self._pca(d, tr)
        self.lda = LinearDiscriminantAnalysis(solver="eigen", shrinkage="auto").fit(Z, d["pid"][tr])
        self.mu = self.lda.transform(Z).mean(0)
        return self

    def _pca(self, d, m):
        return np.concatenate([p.transform((d[k][m] - mu) / sd) for k, mu, sd, p in self.parts], 1)

    def embed(self, d, m):
        return self.lda.transform(self._pca(d, m)) - self.mu

# ═══════════════════════════════════════════════════════════════════════════════
# MLP reader (ann_backend's, CPU)
# ═══════════════════════════════════════════════════════════════════════════════

def mlp_eer(d, ctrl, seed, n_dev=100, epochs=40, patience=8):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    torch.set_num_threads(4)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    tr_all = (d["split"] == "train") & ~d["aug"]
    spk = np.unique(d["pid"][tr_all])
    dev_spk = set(np.random.default_rng(1234).choice(spk, n_dev, replace=False))
    is_dev = np.array([p in dev_spk for p in d["pid"]])
    tr, dv = tr_all & ~is_dev, tr_all & is_dev
    te = (d["split"] == "test") & ~d["aug"]
    X = np.concatenate([d[k] for k in blocks(ctrl)], 1).astype(np.float32)
    keep = X[tr].std(0) > 0
    X = X[:, keep]
    classes = {p: i for i, p in enumerate(sorted(set(d["pid"][tr])))}
    y = np.array([classes.get(p, -1) for p in d["pid"]])
    Xt = torch.from_numpy(X)

    class AAM(nn.Module):
        def __init__(self, e, c, m=0.2, s=30):
            super().__init__()
            self.W = nn.Parameter(torch.empty(c, e)); nn.init.xavier_normal_(self.W)
            self.m, self.s = m, s

        def forward(self, x, lab, m):
            cos = F.linear(F.normalize(x), F.normalize(self.W)).clamp(-1 + 1e-7, 1 - 1e-7)
            th = torch.acos(cos)
            tgt = torch.cos(th + m)
            oh = F.one_hot(lab, cos.shape[1]).bool()
            return F.cross_entropy(self.s * torch.where(oh, tgt, cos), lab)

    D = X.shape[1]
    net = nn.Sequential(nn.BatchNorm1d(D), nn.Linear(D, 256), nn.BatchNorm1d(256), nn.PReLU(256),
                        nn.Dropout(0.5), nn.Linear(256, 256), nn.BatchNorm1d(256), nn.PReLU(256),
                        nn.Dropout(0.5), nn.Linear(256, 128, bias=False), nn.BatchNorm1d(128))
    aam = AAM(128, len(classes))
    opt = torch.optim.SGD(list(net.parameters()) + list(aam.parameters()), lr=0.05,
                          momentum=0.9, nesterov=True, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, 1e-5)
    idx_by = {}
    for i in np.flatnonzero(tr):
        idx_by.setdefault(y[i], []).append(i)
    cls = np.array(list(idx_by))

    def emb(m):
        net.eval()
        with torch.no_grad():
            return net(Xt[np.flatnonzero(m)]).numpy()

    best = (9, None)
    since = 0
    for ep in range(epochs):
        net.train()
        for _ in range(max(1, tr.sum() // 128)):
            ch = rng.choice(cls, 32, replace=False)
            b = np.concatenate([rng.choice(idx_by[c], 4, replace=len(idx_by[c]) < 4) for c in ch])
            loss = aam(net(Xt[b]), torch.from_numpy(y[b]), 0.2 * min(1, ep / 5))
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
        s, same, _, _ = pair_scores(emb(dv), d["pid"][dv], d["sid"][dv])
        e_dev = eer(s[same], s[~same])
        if e_dev < best[0]:
            s, same, _, _ = pair_scores(emb(te), d["pid"][te], d["sid"][te])
            best, since = (e_dev, eer(s[same], s[~same])), 0
        else:
            since += 1
            if since >= patience:
                break
    return best[1]

def attn_eer(name, seed, use_weights=True, n_dev=100, epochs=40, patience=8):
    """Frame reader, a small stand-in for the planned attention backend: per-50 ms spike
    counts of input + hidden neurons -> 2 Conv1d (context) -> attentive statistics pooling,
    concatenated with an MLP embedding of the weight image (use_weights) -> AAM-softmax.
    Returns test EER at the best-dev epoch."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    torch.set_num_threads(4)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    z = np.load(os.path.join(RUNS, f"{name}.npz"), allow_pickle=False)
    pid, sid = z["person_ids"].astype(str), z["session_ids"].astype(str)
    split, aug = z["split"].astype(str), z["aug"]
    fr = np.concatenate([z["in_frames"], z["hid_frames"]], 1)            # (N, C, F)
    nf = np.ceil(z["T"] / 1000 * 1000 / json.loads(str(z["meta_json"]))["frame_ms"]).astype(int)
    Xf = torch.from_numpy(np.log1p(fr.astype(np.float32)))
    mask = torch.from_numpy(np.arange(fr.shape[2])[None, :] < nf[:, None])
    W = z["weights"].reshape(len(pid), -1).astype(np.float32)
    tr_all = (split == "train") & ~aug
    keep = W[tr_all].std(0) > 0
    Wt = torch.from_numpy(W[:, keep])
    spk = np.unique(pid[tr_all])
    dev_spk = set(np.random.default_rng(1234).choice(spk, n_dev, replace=False))
    is_dev = np.array([p in dev_spk for p in pid])
    tr, dv, te = tr_all & ~is_dev, tr_all & is_dev, (split == "test") & ~aug
    classes = {p: i for i, p in enumerate(sorted(set(pid[tr])))}
    y = np.array([classes.get(p, -1) for p in pid])
    C, Dw = fr.shape[1], Wt.shape[1]

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.bn0 = nn.BatchNorm1d(C)
            self.c1 = nn.Conv1d(C, 256, 3, padding=1)
            self.b1 = nn.BatchNorm1d(256)
            self.c2 = nn.Conv1d(256, 256, 3, padding=2, dilation=2)
            self.b2 = nn.BatchNorm1d(256)
            self.att = nn.Sequential(nn.Conv1d(256, 64, 1), nn.Tanh(), nn.Conv1d(64, 256, 1))
            self.wb = nn.Sequential(nn.BatchNorm1d(Dw), nn.Linear(Dw, 128), nn.BatchNorm1d(128),
                                    nn.PReLU(128), nn.Dropout(0.5)) if use_weights else None
            self.fc = nn.Sequential(nn.Dropout(0.3),
                                    nn.Linear(512 + (128 if use_weights else 0), 128, bias=False),
                                    nn.BatchNorm1d(128))

        def forward(self, x, m, w):
            h = F.relu(self.b1(self.c1(self.bn0(x))))
            h = F.relu(self.b2(self.c2(h))) + h
            a = self.att(h).masked_fill(~m[:, None, :], -1e4).softmax(-1)
            mu = (a * h).sum(-1)
            sd = ((a * h * h).sum(-1) - mu ** 2).clamp_min(1e-6).sqrt()
            e = [mu, sd] + ([self.wb(w)] if self.wb is not None else [])
            return self.fc(torch.cat(e, 1))

    net = Net()
    Wc = nn.Parameter(torch.empty(len(classes), 128)); nn.init.xavier_normal_(Wc)
    opt = torch.optim.SGD(list(net.parameters()) + [Wc], lr=0.05, momentum=0.9, nesterov=True,
                          weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, 1e-5)
    idx_by = {}
    for i in np.flatnonzero(tr):
        idx_by.setdefault(y[i], []).append(i)
    cls = np.array(list(idx_by))

    def emb(m):
        net.eval()
        ix = np.flatnonzero(m)
        with torch.no_grad():
            return np.concatenate([net(Xf[ix[k:k + 256]], mask[ix[k:k + 256]],
                                       Wt[ix[k:k + 256]]).numpy() for k in range(0, len(ix), 256)])

    best, since = (9, None), 0
    for ep in range(epochs):
        net.train()
        mm = 0.2 * min(1, ep / 5)
        for _ in range(max(1, tr.sum() // 128)):
            ch = rng.choice(cls, 32, replace=False)
            b = np.concatenate([rng.choice(idx_by[c], 4, replace=len(idx_by[c]) < 4) for c in ch])
            e = net(Xf[b], mask[b], Wt[b])
            cos = F.linear(F.normalize(e), F.normalize(Wc)).clamp(-1 + 1e-7, 1 - 1e-7)
            lab = torch.from_numpy(y[b])
            oh = F.one_hot(lab, cos.shape[1]).bool()
            loss = F.cross_entropy(30 * torch.where(oh, torch.cos(torch.acos(cos) + mm), cos), lab)
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
        s, same, _, _ = pair_scores(emb(dv), pid[dv], sid[dv])
        e_dev = eer(s[same], s[~same])
        if e_dev < best[0]:
            s, same, _, _ = pair_scores(emb(te), pid[te], sid[te])
            best, since = (e_dev, eer(s[same], s[~same])), 0
        else:
            since += 1
            if since >= patience:
                break
    return best[1]

# ═══════════════════════════════════════════════════════════════════════════════
# Session convergence / health
# ═══════════════════════════════════════════════════════════════════════════════

def auc(pos, neg, n=400000, seed=0):
    """P(random positive pair scores above random negative pair), Monte Carlo."""
    rng = np.random.default_rng(seed)
    p, q = rng.choice(pos, n), rng.choice(neg, n)
    return float(np.mean(p > q) + 0.5 * np.mean(p == q))


def convergence(d, key):
    tr = (d["split"] == "train") & ~d["aug"]
    te = np.flatnonzero((d["split"] == "test") & ~d["aug"])
    X = d[key][te] - d[key][tr].mean(0)
    X = X / np.linalg.norm(X, axis=1, keepdims=True).clip(1e-12)
    S = X @ X.T
    a, b = np.triu_indices(len(te), 1)
    pid, sid = d["pid"][te], d["sid"][te]
    s = S[a, b]
    same_sess = (pid[a] == pid[b]) & (sid[a] == sid[b])
    same_spk = (pid[a] == pid[b]) & ~same_sess
    diff = pid[a] != pid[b]
    return dict(auc_session_vs_other_speaker=auc(s[same_sess], s[diff]),
                auc_session_vs_same_speaker=auc(s[same_sess], s[same_spk]),
                auc_speaker_vs_other_speaker=auc(s[same_spk], s[diff]),
                cos_same_session=float(s[same_sess].mean()),
                cos_same_speaker=float(s[same_spk].mean()),
                cos_other_speaker=float(s[diff].mean()))


def health(d):
    T = d["T"][:, None] / 1000
    hz_h, hz_i = d["hc"] / T, d["ic"] / T
    clean = ~d["aug"]
    heads = {h: dict(hidden_hz=float((d[f"hc_{h}"] / T)[clean].mean()),
                     hidden_silent_pct=float((d[f"hc_{h}"][clean] == 0).mean() * 100),
                     hidden_dead_units_pct=float(((d[f"hc_{h}"][clean] == 0).mean(0) > 0.9).mean() * 100),
                     n_weight_dims=int(d[f"W_{h}"].shape[1]))
             for h in d["heads"]}
    return dict(heads=heads,hidden_hz=float(hz_h[clean].mean()), input_hz=float(hz_i[clean].mean()),
                hidden_silent_pct=float((d["hc"][clean] == 0).mean() * 100),
                hidden_dead_units_pct=float(((d["hc"][clean] == 0).mean(0) > 0.9).mean() * 100),
                input_silent_pct=float((d["ic"][clean] == 0).mean() * 100),
                weight_zero_pct=float((d["W"][clean] == 0).mean() * 100),
                n_weight_dims=int(d["W"].shape[1]),
                sec_per_clip_worker=d["meta"]["sec_per_clip_worker"],
                exc_scale=d["meta"]["exc_scale"])

# ═══════════════════════════════════════════════════════════════════════════════

def evaluate(name, use_mlp=False, use_attn=False, seeds=(1, 2, 3)):
    d = load(name)
    tr = (d["split"] == "train") & ~d["aug"]
    te = (d["split"] == "test") & ~d["aug"]
    out = dict(name=name, meta=d["meta"], health=health(d), lda={}, mlp={})
    embs = {}
    for c in controls(d):
        log(f"[{name}] lda {c}")
        r = LDAReader().fit(d, c, tr)
        Ete = r.embed(d, te)
        embs[c] = Ete.astype(np.float32)
        e, sd = eer_with_floor(Ete, d["pid"][te], d["sid"][te])
        out["lda"][c] = dict(eer=e, sd=sd)
        if c == "full":
            # robustness: query = augmented copy, gallery = clean clips of the OTHER sessions
            te_idx = np.flatnonzero(te)
            aug_idx = np.flatnonzero((d["split"] == "test") & d["aug"])
            allm = te | ((d["split"] == "test") & d["aug"])
            E_all = np.zeros((len(d["pid"]), Ete.shape[1]))
            E_all[allm] = r.embed(d, allm)
            first = {}
            for i in te_idx:
                first.setdefault((d["pid"][i], d["sid"][i]), i)
            q_clean = np.array(sorted(first.values()))
            for tag, q in (("clean_query", q_clean), ("aug_query", aug_idx)):
                s, same, _, _ = pair_scores(E_all, d["pid"], d["sid"], rows=q, cols=te_idx)
                out["lda"]["full"][tag] = eer(s[same], s[~same])
    np.savez(os.path.join(RESULTS, f"emb_{name}.npz"), labels=d["lab"][te], pid=d["pid"][te],
             sid=d["sid"][te], **embs)
    out["convergence_weights"] = convergence(d, "W")
    out["convergence_rates"] = convergence(d, "HA")
    for h in d["heads"]:
        out[f"convergence_weights_{h}"] = convergence(d, f"W_{h}")
    if d["n_taps"] > 1:
        out["convergence_weights_tapsum"] = convergence(d, "Wsum")
    if use_mlp:
        for c in controls(d):
            v = []
            for s in seeds:
                v.append(mlp_eer(d, c, s))
                log(f"[{name}] mlp {c} seed {s}: {v[-1]:.4f}")
            out["mlp"][c] = dict(eer=float(np.mean(v)), sd=float(np.std(v, ddof=1)), seeds=v)
    if use_attn:
        out["attn"] = {}
        for tag, uw in (("frames+weights", True), ("frames", False)):
            v = []
            for s in seeds:
                v.append(attn_eer(name, s, uw))
                log(f"[{name}] attn {tag} seed {s}: {v[-1]:.4f}")
            out["attn"][tag] = dict(eer=float(np.mean(v)), sd=float(np.std(v, ddof=1)), seeds=v)
    os.makedirs(RESULTS, exist_ok=True)
    json.dump(out, open(os.path.join(RESULTS, f"eval_{name}.json"), "w"), indent=1)
    return out


def paired(a, b, control="full", seed=0):
    """EER(b) - EER(a) on the identical test pairs, with the SD of that DIFFERENCE over
    half-samples of the test speakers (paired: much tighter than either EER's own SD)."""
    za, zb = (np.load(os.path.join(RESULTS, f"emb_{n}.npz")) for n in (a, b))
    assert (za["labels"] == zb["labels"]).all(), "different test clips"
    pid, sid = za["pid"].astype(str), za["sid"].astype(str)
    sa, same, ia, ib = pair_scores(za[control], pid, sid)
    sb, _, _, _ = pair_scores(zb[control], pid, sid)
    spk, code = np.unique(pid, return_inverse=True)
    ca, cb = code[ia], code[ib]
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(N_HALVES):
        sel = np.zeros(len(spk), bool)
        sel[rng.choice(len(spk), len(spk) // 2, replace=False)] = True
        m = sel[ca] & sel[cb]
        diffs.append(eer(sb[same & m], sb[~same & m]) - eer(sa[same & m], sa[~same & m]))
    d = eer(sb[same], sb[~same]) - eer(sa[same], sa[~same])
    return float(d), float(np.std(diffs) / np.sqrt(2))


def table(names):
    rows = []
    for n in names:
        p = os.path.join(RESULTS, f"eval_{n}.json")
        if not os.path.exists(p):
            continue
        r = json.load(open(p))
        L, h, cw = r["lda"], r["health"], r["convergence_weights"]
        m = r.get("mlp") or {}
        rows.append((n, L["full"]["eer"], L["full"]["sd"], L["rates"]["eer"], L["input"]["eer"],
                     L["weights"]["eer"], L["full"].get("aug_query", np.nan),
                     L["full"].get("clean_query", np.nan),
                     m.get("full", {}).get("eer", np.nan), m.get("rates", {}).get("eer", np.nan),
                     m.get("weights", {}).get("eer", np.nan),
                     cw["auc_session_vs_other_speaker"], cw["auc_session_vs_same_speaker"],
                     h["hidden_hz"], h["hidden_dead_units_pct"], h["sec_per_clip_worker"]))
    hdr = ("version", "full", "±", "rates", "input", "wonly", "augQ", "clnQ", "mlpF", "mlpR",
           "mlpW", "sessA", "sessB", "hidHz", "dead%", "s/clip")
    print(("{:<16}" + "{:>7}" * (len(hdr) - 1)).format(*hdr))
    for r in rows:
        print(("{:<16}" + "{:>7.4f}" * 12 + "{:>7.2f}{:>7.1f}{:>7.3f}").format(*r))
    for n in names:
        p = os.path.join(RESULTS, f"eval_{n}.json")
        if not os.path.exists(p):
            continue
        r = json.load(open(p))
        hs = r["meta"].get("heads") or []
        for h in hs:
            hh = r["health"]["heads"][h]
            print(f"  {n} head {h}: {hh['hidden_hz']:.2f} Hz, dead {hh['hidden_dead_units_pct']:.1f}% | " +
                  "  ".join(f"{k} lda {r['lda'][f'{h}.{k}']['eer']:.4f}"
                            + (f" mlp {r['mlp'][f'{h}.{k}']['eer']:.4f}" if r.get("mlp") else "")
                            for k in HEAD_CONTROLS))
        if any(c in r["lda"] for c in TAP_CONTROLS):
            print(f"  {n} taps collapsed: " + "  ".join(
                f"{c} lda {r['lda'][c]['eer']:.4f}" + (f" mlp {r['mlp'][c]['eer']:.4f}" if r.get("mlp") else "")
                for c in TAP_CONTROLS) + f" | sessA {r['convergence_weights_tapsum']['auc_session_vs_other_speaker']:.4f}")
    print("\nfull/rates/input/wonly: lda EER by control | ± noise SD of full | augQ/clnQ: EER with "
          "augmented vs clean queries\nmlpF/R/W: trained reader EER | sessA: same-session vs other "
          "speaker AUC (raw weights) | sessB: same-session vs same-speaker-other-session AUC")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("versions", nargs="*")
    ap.add_argument("--mlp", action="store_true")
    ap.add_argument("--attn", action="store_true")
    ap.add_argument("--table", action="store_true")
    a = ap.parse_args()
    if not a.table:
        for v in a.versions:
            evaluate(v, a.mlp, a.attn)
            print(f"done {v}", flush=True)
    names = a.versions or sorted(f[5:-5] for f in os.listdir(RESULTS) if f.startswith("eval_"))
    table(names)


if __name__ == "__main__":
    main()

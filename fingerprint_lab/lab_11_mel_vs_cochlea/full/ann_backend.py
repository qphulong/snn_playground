"""ann_backend.py — speaker embeddings from whole-clip fingerprints, attention between hidden neurons.

Input per fingerprint (no spike frames): the weight image, the whole-clip rate of every input
neuron and of every hidden neuron. One token per hidden neuron h:

  W[:, :, h]                         (n_types, 11)  its incoming weights, by input type and band offset
  log1p(in_rate)[in_idx[:, :, h]]    (n_types, 11)  rates of the input neurons behind those weights
  log1p(hid_rate[h])                 (1,)
  + learned band embedding + slot-in-band embedding

-> transformer encoder (self-attention between the H hidden-neuron tokens: A 128, B 40)
-> attentive statistics pooling -> 256-d embedding -> AAM-softmax over the vox2 speakers.

Train: all vox2 rows (clean + augmented). Eval every epoch: vox1, cosine over all pairs;
`eer` excludes same-session pairs (the main number), `eer_leaky` keeps them. The checkpoint with
the best vox1 `eer` is kept (as the earlier ann_backend notebook; vox1 picks the epoch).
Rates are spikes per second over the final pass of the clip (counts * 1000 / T_ms).

Control --shuffle-weights: every row keeps its own rates but takes the weight image of another
row of a DIFFERENT speaker (one fixed seeded permutation per split, so each weight image is used
exactly once; train and vox1 alike). If EER does not get worse, the weights add nothing over rates.

Control --features weights|rates: tokens keep only the T*11 weight columns (B 44), or only the T*11
input-rate columns + the hidden rate (the in_idx wiring and band/slot embeddings are fixed, so they stay).

Regularisation --w-noise S --neuron-drop P (training only, weights only; eval untouched): add
Gaussian noise of S x (sd of the raw training weights) to every weight, and zero all incoming weights
of a random fraction P of the hidden neurons, fresh each step. Rates are never touched, so it is
moot with --features rates. Local subset test (weights only, 0.1 / 0.15): EER 0.2320 -> 0.2265.

Model --model graph (GraphNet): neural-graph reader. Input neurons and hidden neurons are nodes,
every real synapse is an edge carrying its weight; edge updates + mean message passing both ways +
self-attention over all nodes. Same data, loss, eval and controls as the default --model attn.

Scaling --speaker-frac F: train on a random fraction F of the vox2 speakers (all their rows); vox1
eval unchanged. Subsets are nested (one seeded speaker order, first F of it), so 0.25 c 0.5 c 0.75.
Tests whether EER is limited by the number of training speakers or by what the fingerprint holds.

Control --no-aug: train on the clean vox2 rows only (augmented copies dropped; vox1 is clean anyway).
Half the rows = half the steps per epoch, so match the updates of the main run with
--epochs 80 --warmup 2 --margin-warmup 10. If EER gets clearly worse, the augmentation helps.

Stacked layers --stack (lab_02, versions with L2 heads, e.g. B2_hz20): which layers' neurons are
tokens. l1 = as above (default; plain AttnNet). <head> (l2x4, l2x2) = only that head's neurons: token =
its incoming weights (L1 slot x 6 bands), the L1 rates behind them, its own rate. l1+<head> = both in
one sequence (StackAttnNet: per-layer projection + band/slot embeddings + a layer embedding, one
shared transformer, so L1 and L2 tokens attend to each other). --shuffle-weights shuffles every
layer's weights with the same permutation; rates are kept.

Memory map --mmap PATH (lab_05, F_sparse120: 120 x 80 weights, ~30 GB train, > T4 RAM): the training weights are
written to PATH (.npy) while loading and then read as a memory map; each batch reads only its rows. Same values, same
batches; only the place W lives changes. Eval weights stay in RAM.

Joined networks --join (lab_04, F_sparse24x3): more versions whose fingerprints are appended to --version's,
e.g. --version F_sparse24 --join F_sparse24_s1,F_sparse24_s2: independent networks on the same clips. Rows must match
by label. One token per hidden neuron of every network (72), each with its own identity. Rates of the inputs come from
--version; every file's are checked against it. --shuffle-weights takes all networks' weights from the same other row.

lab_09 (all 30 s windows of every vox2 session, 2-pass versions P2_s0/1/2 under --family F):
--per-session-epoch K: each epoch draws <= K windows per session at random, fresh every epoch; each drawn window brings
its clean row and ONE of its augmented copies (at random if it has more). Epoch size = sum over sessions of min(K, its
windows), the same every epoch. Long sessions then weigh as much per epoch as with <= K windows extracted, and over the
epochs show all their windows. Eval unchanged.
--k-subset K (arm A): keep only the train windows that a `--per-session K` extraction would have picked (the first K of
the session's crc32(person/session) permutation over its windows, recomputed from the labels, as fullscale.py's
enumerate_shard) and only the clean row + copy #aug1: the lab_08 training set, from an all-windows extraction.
Both need the session's FULL window list in the data (an all-windows extraction).

  python ann_backend.py --family A --data <dir with fp_*.npz> --out <dir> [--smoke]
"""
import argparse
import glob
import json
import math
import os
import time
import zlib

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

GEOM = {  # n_bands, hidden per band (hidden h sits in band h // hpb)
    "A": dict(n_bands=64, hpb=2),
    "B": dict(n_bands=20, hpb=2),
    "F": dict(n_bands=24, hpb=1),   # lab_03 fully connected: one "band" per hidden neuron = its identity
}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ═══════════════════════════════ data ═══════════════════════════════

def shard_files(data, version, corpus):
    fs = sorted(glob.glob(os.path.join(data, f"fp_{version}__{corpus}__*.npz")))
    if not fs:
        raise FileNotFoundError(f"no fp_{version}__{corpus}__*.npz in {data}")
    return fs


def load(files, heads=(), extra_h=0, mmap=None):
    """Eager, preallocated: W f16 (N,T,11,H), IR/HR f16 log1p rates, ids. Only the small members
    and `weights` are read; the frame arrays are never touched. heads: L2 heads to load as well
    (W_<h>, HR_<h>, in_idx_<h>, geometry from the file's meta).
    mmap (lab_05): path of a .npy file; W is written there and read back as a memory map instead of
    held in RAM (same values; only the rows of each batch are read)."""
    ns = []
    for f in files:
        with np.load(f) as z:
            ns.append(len(z["person_ids"]))
            if f is files[0]:
                wshape, n_in, H = z["weights"].shape[1:], z["in_counts"].shape[1], z["hid_counts"].shape[1]
                in_idx = z["in_idx"].astype(np.int64)
                hshape = {h: z[f"weights_{h}"].shape[1:] for h in heads}
                hidx = {h: z[f"in_idx_{h}"].astype(np.int64) for h in heads}
                spec = json.loads(str(z["meta_json"]))["spec"]
                hgeom = {x["name"]: dict(n_bands=x["net"]["n_bands"], hpb=x["net"]["hpb"])
                         for x in spec.get("l2", []) if x["name"] in heads}
    N = sum(ns)
    wfull = (N, *wshape[:-1], H + extra_h)
    W = np.empty(wfull, np.float16) if mmap is None else \
        np.lib.format.open_memmap(mmap, mode="w+", dtype=np.float16, shape=wfull)
    d = dict(W=W, IR=np.empty((N, n_in), np.float16),
             HR=np.empty((N, H + extra_h), np.float16), PID=np.empty(N, object), SID=np.empty(N, object),
             AUG=np.empty(N, object), LBL=np.empty(N, object))
    for h in heads:
        d[f"W_{h}"] = np.empty((N, *hshape[h]), np.float16)
        d[f"HR_{h}"] = np.empty((N, hshape[h][-1]), np.float16)
    o = 0
    for f, n in zip(files, ns):
        with np.load(f) as z:
            assert np.array_equal(z["in_idx"], in_idx), f"{f}: in_idx differs"
            sl = slice(0, n)
            T_s = z["T_ms"][sl].astype(np.float32)[:, None] / 1000.0
            d["W"][o:o + n, ..., :H] = z["weights"][sl]
            d["IR"][o:o + n] = np.log1p(z["in_counts"][sl] / T_s)
            d["HR"][o:o + n, :H] = np.log1p(z["hid_counts"][sl] / T_s)
            for h in heads:
                assert np.array_equal(z[f"in_idx_{h}"], hidx[h]), f"{f}: in_idx_{h} differs"
                d[f"W_{h}"][o:o + n] = z[f"weights_{h}"][sl]
                d[f"HR_{h}"][o:o + n] = np.log1p(z[f"hid_counts_{h}"][sl] / T_s)
            pid = z["person_ids"][sl].astype(str)
            d["PID"][o:o + n] = pid
            d["SID"][o:o + n] = np.char.add(np.char.add(pid, "/"), z["session_ids"][sl].astype(str))
            d["AUG"][o:o + n] = z["aug_kind"][sl].astype(str)
            d["LBL"][o:o + n] = z["labels"][sl].astype(str)
        o += n
        log(f"  {os.path.basename(f)}: {n} rows")
    if mmap is not None:
        d["W"].flush()
        del d["W"], W
        d["W"] = np.load(mmap, mmap_mode="r")
        log(f"  W memory-mapped from {mmap} ({os.path.getsize(mmap) / 1e9:.1f} GB on disk)")
    d["in_idx"] = in_idx
    d["FILES"], d["H0"] = list(files), H
    for h in heads:
        d[f"in_idx_{h}"], d[f"geom_{h}"] = hidx[h], hgeom[h]
    return d


def append_networks(d, file_lists):
    """Fill the space load() kept (extra_h) with the weights and hidden rates of other versions: same shard
    order, same rows (checked by label), same input rates (checked)."""
    ref = [str(x) for f in d["FILES"] for x in np.load(f)["labels"]]
    N, at = d["W"].shape[0], d["H0"]
    for files in file_lists:
        assert len(files) == len(d["FILES"]), f"{len(files)} vs {len(d['FILES'])} shard files"
        o = 0
        for f in files:
            with np.load(f) as z:
                n, h = len(z["labels"]), z["hid_counts"].shape[1]
                assert [str(x) for x in z["labels"]] == ref[o:o + n], f"{f}: rows differ from the first version"
                T_s = z["T_ms"].astype(np.float32)[:, None] / 1000.0
                ir = np.log1p(z["in_counts"] / T_s).astype(np.float32)
                diff = float(np.abs(ir - d["IR"][o:o + n].astype(np.float32)).mean())
                assert diff < 0.01, f"{f}: input rates differ from the first version ({diff:.4f})"
                d["W"][o:o + n, ..., at:at + h] = z["weights"]
                d["HR"][o:o + n, at:at + h] = np.log1p(z["hid_counts"] / T_s)
                log(f"  {os.path.basename(f)}: {n} rows, rows match, input rate diff {diff:.5f}")
                o += n
        assert o == N
        at += h
    assert at == d["W"].shape[-1], (at, d["W"].shape)
    d["in_idx"] = np.ascontiguousarray(np.broadcast_to(d["in_idx"][..., :1], (*d["in_idx"].shape[:-1], at)))
    del d["H0"]


def set_stack(d, stack):
    """d["groups"]: per token layer (weights, source rates, own rates) keys, in sequence order."""
    d["groups"] = [("W", "IR", "HR") if g == "l1" else (f"W_{g}", "HR", f"HR_{g}") for g in stack]


def shuffle_weights(d, rng):
    """Seeded permutation p with PID[p[i]] != PID[i] for all i; rows then read W[p[i]]."""
    pid, _ = codes(d["PID"])
    p = rng.permutation(len(pid))
    bad = np.flatnonzero(pid[p] == pid)
    while len(bad):                                          # few hundred rows: swap one by one
        for i in bad:
            j = int(rng.integers(len(pid)))
            p[i], p[j] = p[j], p[i]
        bad = np.flatnonzero(pid[p] == pid)
    d["WIDX"] = p


def rows(d, idx):
    """(W, IR, HR) numpy rows per token layer, flattened; every W goes through WIDX when weights
    are shuffled (the same permutation for all layers)."""
    widx = d["WIDX"][idx] if "WIDX" in d else idx
    return [x for wk, sk, ok in d.get("groups", [("W", "IR", "HR")])
            for x in (d[wk][widx], d[sk][idx], d[ok][idx])]


def ROW_KEYS(d):
    """Per-row arrays of a loaded split (sliced together when rows are dropped)."""
    return [n for n in d if not n.startswith(("in_idx", "geom_")) and n not in ("groups", "FILES", "H0")]


def codes(x):
    u, inv = np.unique(x.astype(str), return_inverse=True)
    return inv.astype(np.int64), len(u)


def window_table(lbl):
    """lab_09. Rows -> windows. Label = person/session/w<first>-<last>[#aug<c>]. Returns
    win (n_rows,) window code, copy (n_rows,) 0 = clean else c, wkey (n_win,) window label, wsess (n_win,) session code,
    wrank (n_win,) position of the window in its session's file order (= enumerate_shard's unit index), clean (n_win,) clean row (-1 if none), augs (n_win, C) augmented rows (-1 = none)."""
    lbl = lbl.astype(str)
    base, copy = np.empty(len(lbl), object), np.zeros(len(lbl), np.int64)
    for i, x in enumerate(lbl):
        b, _, c = x.partition("#aug")
        base[i], copy[i] = b, int(c) if c else 0
    wkey, win = np.unique(base.astype(str), return_inverse=True)
    sess = np.array([k.rsplit("/", 1)[0] for k in wkey])
    first = np.array([k.rsplit("/", 1)[1][1:].split("-")[0] for k in wkey])
    skey, wsess = np.unique(sess, return_inverse=True)
    o = np.lexsort((first, wsess))                         # session, then first piece name (file order)
    wrank = np.empty(len(wkey), np.int64)
    start = np.r_[0, np.flatnonzero(np.diff(wsess[o])) + 1]
    cnt = np.diff(np.r_[start, len(o)])
    wrank[o] = np.arange(len(o)) - np.repeat(start, cnt)
    C = int(copy.max()) if len(copy) else 0
    clean, augs = -np.ones(len(wkey), np.int64), -np.ones((len(wkey), max(C, 1)), np.int64)
    for r in range(len(lbl)):
        if copy[r] == 0:
            clean[win[r]] = r
        else:
            augs[win[r], copy[r] - 1] = r
    return dict(win=win, copy=copy, wkey=wkey, wsess=wsess, skey=skey, wrank=wrank, clean=clean, augs=augs)


def k_subset_rows(t, k):
    """lab_09 arm A: rows of the windows a --per-session k extraction picks (first k of
    default_rng(crc32(person/session)).permutation(n windows)), clean + copy #aug1 only."""
    keep = np.zeros(len(t["wkey"]), bool)
    o = np.argsort(t["wsess"], kind="stable")
    bounds = np.r_[0, np.flatnonzero(np.diff(t["wsess"][o])) + 1, len(o)]
    for b0, b1 in zip(bounds[:-1], bounds[1:]):
        ws = o[b0:b1]
        n = len(ws)
        pick = np.random.default_rng(zlib.crc32(t["skey"][t["wsess"][ws[0]]].encode())).permutation(n)[:k]
        by_rank = ws[np.argsort(t["wrank"][ws])]
        keep[by_rank[pick]] = True
    rows_ = np.flatnonzero(keep[t["win"]] & (t["copy"] <= 1))
    return rows_, keep


def epoch_rows(t, k, rng):
    """lab_09 --per-session-epoch k: <= k windows per session at random (fresh draw), each with its clean row and one
    of its augmented copies at random. Same number of rows every epoch."""
    u = rng.random(len(t["wkey"]))
    o = np.lexsort((u, t["wsess"]))
    start = np.r_[0, np.flatnonzero(np.diff(t["wsess"][o])) + 1]
    rank = np.arange(len(o)) - np.repeat(start, np.diff(np.r_[start, len(o)]))
    w = np.sort(o[rank < k])
    out = [t["clean"][w]]
    na = (t["augs"][w] >= 0).sum(1)
    has = na > 0
    if has.any():
        j = (rng.random(int(has.sum())) * na[has]).astype(np.int64)
        out.append(t["augs"][w[has], j])
    r = np.concatenate(out)
    return r[r >= 0]


# ═══════════════════════════════ model ═══════════════════════════════

class AttnNet(nn.Module):
    def __init__(self, in_idx, n_in, n_bands, hpb, d=128, layers=4, heads=4, emb=256, drop=0.1,
                 features="all"):
        super().__init__()
        T, O, H = in_idx.shape
        self.T, self.O, self.H, self.n_in = T, O, H, n_in
        self.register_buffer("in_idx", torch.as_tensor(in_idx).reshape(-1), persistent=False)
        self.register_buffer("band", torch.arange(H) // hpb, persistent=False)
        self.register_buffer("slot", torch.arange(H) % hpb, persistent=False)
        wcols, rcols = torch.arange(T * O), torch.arange(T * O, 2 * T * O + 1)   # weights | in rates + hid rate
        keep = {"all": torch.arange(2 * T * O + 1), "weights": wcols, "rates": rcols}[features]
        self.register_buffer("keep", keep, persistent=False)
        self.n_feat = len(keep)
        self.register_buffer("mu", torch.zeros(self.n_feat))
        self.register_buffer("sd", torch.ones(self.n_feat))
        self.proj = nn.Linear(self.n_feat, d)
        self.band_emb = nn.Embedding(n_bands, d)
        self.slot_emb = nn.Embedding(hpb, d)
        layer = nn.TransformerEncoderLayer(d, heads, 2 * d, drop, batch_first=True, norm_first=True,
                                           activation="gelu")
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.att = nn.Sequential(nn.Linear(d, d // 2), nn.Tanh(), nn.Linear(d // 2, 1))
        self.head = nn.Sequential(nn.Linear(2 * d, emb), nn.BatchNorm1d(emb))

    def tokens(self, w, ir, hr):
        """w (B,T,11,H), ir (B,n_in), hr (B,H) -> raw token features (B,H,n_feat)."""
        B = w.shape[0]
        irp = torch.cat([ir, ir.new_zeros(B, 1)], 1)          # index n_in = no synapse -> 0
        g = irp[:, self.in_idx].view(B, self.T * self.O, self.H)
        x = torch.cat([w.reshape(B, self.T * self.O, self.H), g, hr[:, None, :]], 1)
        return x[:, self.keep].transpose(1, 2)

    @torch.no_grad()
    def fit_norm(self, w, ir, hr):
        f = self.tokens(w, ir, hr).reshape(-1, self.n_feat)
        self.mu.copy_(f.mean(0))
        self.sd.copy_(f.std(0).clamp_min(1e-3))

    def forward(self, w, ir, hr):
        x = (self.tokens(w.float(), ir.float(), hr.float()) - self.mu) / self.sd
        x = self.proj(x) + self.band_emb(self.band) + self.slot_emb(self.slot)
        x = self.norm(self.enc(x))                              # attention between hidden neurons
        a = torch.softmax(self.att(x).float(), dim=1)            # (B,H,1) attentive stats pooling
        x = x.float()
        m = (a * x).sum(1)
        s = ((a * x * x).sum(1) - m * m).clamp_min(1e-6).sqrt()
        return self.head(torch.cat([m, s], 1))


class StackAttnNet(nn.Module):
    """AttnNet over the tokens of several layers in one sequence (lab_02): groups = [dict(in_idx,
    n_src, n_bands, hpb)], inputs (w, src_rates, own_rates) per group, flattened. Per group its own
    token projection, band and slot embeddings and feature standardisation, plus a layer embedding;
    one shared transformer and pooling as AttnNet."""

    def __init__(self, groups, d=128, layers=4, heads=4, emb=256, drop=0.1, features="all"):
        super().__init__()
        self.parts = nn.ModuleList()
        for g in groups:
            T, O, H = g["in_idx"].shape
            m = nn.Module()
            m.T, m.O, m.H = T, O, H
            m.register_buffer("in_idx", torch.as_tensor(g["in_idx"]).reshape(-1), persistent=False)
            m.register_buffer("band", torch.arange(H) // g["hpb"], persistent=False)
            m.register_buffer("slot", torch.arange(H) % g["hpb"], persistent=False)
            wcols, rcols = torch.arange(T * O), torch.arange(T * O, 2 * T * O + 1)
            keep = {"all": torch.arange(2 * T * O + 1), "weights": wcols, "rates": rcols}[features]
            m.register_buffer("keep", keep, persistent=False)
            m.n_feat = len(keep)
            m.register_buffer("mu", torch.zeros(m.n_feat))
            m.register_buffer("sd", torch.ones(m.n_feat))
            m.proj = nn.Linear(m.n_feat, d)
            m.band_emb = nn.Embedding(g["n_bands"], d)
            m.slot_emb = nn.Embedding(g["hpb"], d)
            self.parts.append(m)
        self.layer_emb = nn.Embedding(len(groups), d)
        self.H = sum(m.H for m in self.parts)
        self.n_feat = "/".join(str(m.n_feat) for m in self.parts)
        layer = nn.TransformerEncoderLayer(d, heads, 2 * d, drop, batch_first=True, norm_first=True,
                                           activation="gelu")
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.att = nn.Sequential(nn.Linear(d, d // 2), nn.Tanh(), nn.Linear(d // 2, 1))
        self.head = nn.Sequential(nn.Linear(2 * d, emb), nn.BatchNorm1d(emb))

    @staticmethod
    def _tokens(m, w, src, own):
        B = w.shape[0]
        srcp = torch.cat([src, src.new_zeros(B, 1)], 1)       # index n_src = no synapse -> 0
        g = srcp[:, m.in_idx].view(B, m.T * m.O, m.H)
        x = torch.cat([w.reshape(B, m.T * m.O, m.H), g, own[:, None, :]], 1)
        return x[:, m.keep].transpose(1, 2)

    @torch.no_grad()
    def fit_norm(self, *xs):
        for m, k in zip(self.parts, range(0, len(xs), 3)):
            f = self._tokens(m, *xs[k:k + 3]).reshape(-1, m.n_feat)
            m.mu.copy_(f.mean(0))
            m.sd.copy_(f.std(0).clamp_min(1e-3))

    def forward(self, *xs):
        toks = []
        for i, (m, k) in enumerate(zip(self.parts, range(0, len(xs), 3))):
            w, src, own = (x.float() for x in xs[k:k + 3])
            x = (self._tokens(m, w, src, own) - m.mu) / m.sd
            toks.append(m.proj(x) + m.band_emb(m.band) + m.slot_emb(m.slot) + self.layer_emb.weight[i])
        x = self.norm(self.enc(torch.cat(toks, 1)))
        a = torch.softmax(self.att(x).float(), dim=1)
        x = x.float()
        mu = (a * x).sum(1)
        s = ((a * x * x).sum(1) - mu * mu).clamp_min(1e-6).sqrt()
        return self.head(torch.cat([mu, s], 1))


class GraphLayer(nn.Module):
    """Edge update from (edge, its input node, its hidden node), then mean of edge messages into
    both end nodes, then self-attention over all nodes. Pre-norm residual throughout. The wiring is
    the same for every fingerprint, so gather and mean-scatter are matmuls with fixed 0/1 matrices
    (tensor cores; ~10x faster than index gather + index_add_ on a T4)."""

    def __init__(self, d, de, heads, drop):
        super().__init__()
        self.ln_e, self.ln_i, self.ln_h = nn.LayerNorm(de), nn.LayerNorm(d), nn.LayerNorm(d)
        self.p_e, self.p_i, self.p_h = nn.Linear(de, 2 * de), nn.Linear(d, 2 * de), nn.Linear(d, 2 * de)
        self.edge = nn.Sequential(nn.GELU(), nn.Linear(2 * de, de))   # = MLP of concat, nodes projected first
        self.msg = nn.Linear(de, 2 * d)                           # -> message to hidden | to input
        self.upd_h = nn.Sequential(nn.LayerNorm(2 * d), nn.Linear(2 * d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        self.upd_i = nn.Sequential(nn.LayerNorm(2 * d), nn.Linear(2 * d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        self.att = nn.TransformerEncoderLayer(d, heads, 2 * d, drop, batch_first=True, norm_first=True,
                                              activation="gelu")
        self.drop = nn.Dropout(drop)

    def forward(self, xi, xh, e, g_i, g_h, s_i, s_h):
        z = self.p_e(self.ln_e(e)) + g_i @ self.p_i(self.ln_i(xi)) + g_h @ self.p_h(self.ln_h(xh))
        e = e + self.drop(self.edge(z))
        mh, mi = self.msg(e).chunk(2, -1)
        ah, ai = s_h @ mh, s_i @ mi
        xh = xh + self.drop(self.upd_h(torch.cat([xh, ah.to(xh.dtype)], -1)))
        xi = xi + self.drop(self.upd_i(torch.cat([xi, ai.to(xi.dtype)], -1)))
        x = self.att(torch.cat([xi, xh], 1))
        return x[:, :xi.shape[1]], x[:, xi.shape[1]:], e


class GraphNet(nn.Module):
    """Neural-graph reader (Kofinas et al., ICLR 2024): the fingerprint as a graph, input neurons and
    hidden neurons are nodes, every real synapse is an edge carrying its weight. Unlike AttnNet, each
    input neuron is a node of its own and sees all its outgoing weights (how every hidden neuron
    learned from it), and hidden neurons sharing an input exchange information through it.
    Edge init: weight + type/offset embedding; input node: log rate + type/band embedding; hidden node:
    log rate + band/slot embedding. --features drops the weights (edges keep only the wiring
    embeddings) or the rates (nodes keep only their embeddings), as in AttnNet."""

    def __init__(self, in_idx, n_in, n_bands, hpb, d=128, layers=4, heads=4, emb=256, drop=0.1,
                 features="all"):
        super().__init__()
        T, O, H = in_idx.shape
        self.T, self.O, self.H, self.n_in = T, O, H, n_in
        self.use_w, self.use_r = features in ("all", "weights"), features in ("all", "rates")
        flat = torch.as_tensor(in_idx).reshape(-1)                # (T*O*H,), slot order of w.reshape
        valid = torch.nonzero(flat < n_in).squeeze(1)
        t, o, h = valid // (O * H), (valid // H) % O, valid % H
        src = flat[valid]
        for n, v in dict(eslot=valid, src=src, dst=h, etype=t, eoff=o,
                         in_type=torch.arange(n_in) % T, in_band=torch.arange(n_in) // T,
                         band=torch.arange(H) // hpb, slot=torch.arange(H) % hpb).items():
            self.register_buffer(n, v, persistent=False)
        assert (self.in_band < n_bands).all()
        g_i = F.one_hot(src, n_in).float()                        # (E,n_in) gather; s_i (n_in,E) mean-scatter
        g_h = F.one_hot(h, H).float()
        for n, g in dict(i=g_i, h=g_h).items():
            self.register_buffer(f"g_{n}", g, persistent=False)
            self.register_buffer(f"s_{n}", (g / g.sum(0).clamp_min(1)).T.contiguous(), persistent=False)
        for n, k in dict(w=1, ir=n_in, hr=H).items():             # standardisation
            self.register_buffer(f"{n}_mu", torch.zeros(k))
            self.register_buffer(f"{n}_sd", torch.ones(k))
        de = d // 2
        self.e_w, self.e_type, self.e_off = nn.Linear(1, de), nn.Embedding(T, de), nn.Embedding(O, de)
        self.i_r, self.i_type, self.i_band = nn.Linear(1, d), nn.Embedding(T, d), nn.Embedding(n_bands, d)
        self.h_r, self.h_band, self.h_slot = nn.Linear(1, d), nn.Embedding(n_bands, d), nn.Embedding(hpb, d)
        self.kind = nn.Embedding(2, d)                            # input node | hidden node
        self.layers = nn.ModuleList(GraphLayer(d, de, heads, drop) for _ in range(layers))
        self.norm = nn.LayerNorm(d)
        self.att = nn.Sequential(nn.Linear(d, d // 2), nn.Tanh(), nn.Linear(d // 2, 1))
        self.head = nn.Sequential(nn.Linear(2 * d, emb), nn.BatchNorm1d(emb))
        self.n_edges = len(valid)

    @torch.no_grad()
    def fit_norm(self, w, ir, hr):
        we = w.reshape(w.shape[0], -1)[:, self.eslot]
        self.w_mu.fill_(we.mean()); self.w_sd.fill_(we.std().clamp_min(1e-3))
        self.ir_mu.copy_(ir.mean(0)); self.ir_sd.copy_(ir.std(0).clamp_min(1e-3))
        self.hr_mu.copy_(hr.mean(0)); self.hr_sd.copy_(hr.std(0).clamp_min(1e-3))

    def forward(self, w, ir, hr):
        B = w.shape[0]
        e = self.e_type(self.etype) + self.e_off(self.eoff)        # (E,de)
        xi = self.i_type(self.in_type) + self.i_band(self.in_band) + self.kind.weight[0]
        xh = self.h_band(self.band) + self.h_slot(self.slot) + self.kind.weight[1]
        e, xi, xh = (z.expand(B, -1, -1) for z in (e, xi, xh))
        if self.use_w:
            we = (w.float().reshape(B, -1)[:, self.eslot] - self.w_mu) / self.w_sd
            e = e + self.e_w(we[..., None])
        if self.use_r:
            xi = xi + self.i_r(((ir.float() - self.ir_mu) / self.ir_sd)[..., None])
            xh = xh + self.h_r(((hr.float() - self.hr_mu) / self.hr_sd)[..., None])
        for layer in self.layers:
            xi, xh, e = layer(xi, xh, e, self.g_i, self.g_h, self.s_i, self.s_h)
        x = self.norm(torch.cat([xi, xh], 1))
        a = torch.softmax(self.att(x).float(), dim=1)             # attentive stats pooling, all nodes
        x = x.float()
        m = (a * x).sum(1)
        s = ((a * x * x).sum(1) - m * m).clamp_min(1e-6).sqrt()
        return self.head(torch.cat([m, s], 1))


class AAMSoftmax(nn.Module):
    def __init__(self, emb, n_cls, m=0.2, s=30.0):
        super().__init__()
        self.W = nn.Parameter(torch.empty(n_cls, emb))
        nn.init.xavier_normal_(self.W)
        self.s, self.m = s, m

    def forward(self, e, y, m):
        cos = F.linear(F.normalize(e.float()), F.normalize(self.W.float())).clamp(-1 + 1e-7, 1 - 1e-7)
        sin = (1 - cos * cos).sqrt()
        phi = cos * math.cos(m) - sin * math.sin(m)
        phi = torch.where(cos > math.cos(math.pi - m), phi, cos - math.sin(math.pi - m) * m)
        logits = torch.where(F.one_hot(y, cos.shape[1]).bool(), phi, cos) * self.s
        return F.cross_entropy(logits, y), (cos.argmax(1) == y).float().mean()


# ═══════════════════════════════ eval ═══════════════════════════════

def eer_from_hist(gen, imp):
    frr = np.cumsum(gen) / max(gen.sum(), 1)
    far = 1.0 - np.cumsum(imp) / max(imp.sum(), 1)
    k = int(np.argmin(np.abs(frr - far)))
    return float((frr[k] + far[k]) / 2)


def min_dcf(gen, imp, p_target, c_miss=1.0, c_fa=1.0):
    """lab_10: normalised minimum detection cost from the same score histograms as the EER (threshold = bin edge):
    min_t (c_miss p P_miss(t) + c_fa (1 - p) P_fa(t)) / min(c_miss p, c_fa (1 - p))."""
    if gen.sum() == 0 or imp.sum() == 0:                 # e.g. NaN embeddings (histc drops NaN)
        return float("nan")
    frr = np.r_[0.0, np.cumsum(gen) / max(gen.sum(), 1)]
    far = np.r_[1.0, 1.0 - np.cumsum(imp) / max(imp.sum(), 1)]
    dcf = c_miss * p_target * frr + c_fa * (1 - p_target) * far
    return float(dcf.min() / min(c_miss * p_target, c_fa * (1 - p_target)))


@torch.no_grad()
def embed(net, d, dev, batch=1024):
    net.eval()
    out = []
    for s in range(0, len(d["W"]), batch):
        idx = np.arange(s, min(s + batch, len(d["W"])))
        with torch.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda"):
            e = net(*(torch.from_numpy(x).to(dev) for x in rows(d, idx)))
        out.append(F.normalize(e.float(), dim=1))
    return torch.cat(out)


@torch.no_grad()
def verify(E, spk, sess, dev, block=1024, bins=4000):
    """All-pairs cosine EER on the eval set. eer: same-session pairs excluded; eer_leaky: kept.
    rank1: nearest neighbour from another session is the same speaker."""
    spk = torch.as_tensor(spk, device=dev)
    sess = torch.as_tensor(sess, device=dev)
    N = E.shape[0]
    g_sf, g_lk, imp = np.zeros(bins), np.zeros(bins), np.zeros(bins)
    r1 = n1 = 0
    for s in range(0, N, block):
        S = E[s:s + block] @ E.T
        rows = torch.arange(s, min(s + block, N), device=dev)
        same_spk = spk[rows, None] == spk[None]
        same_ses = sess[rows, None] == sess[None]
        self_ = rows[:, None] == torch.arange(N, device=dev)[None]
        h = lambda m: torch.histc(S[m], bins, -1, 1).cpu().numpy()  # noqa: E731
        g_sf += h(same_spk & ~same_ses)
        g_lk += h(same_spk & ~self_)
        imp += h(~same_spk)
        Sx = S.masked_fill(same_ses, -3.0)
        has = (same_spk & ~same_ses).any(1)
        nn_ = Sx.argmax(1)
        r1 += int((spk[nn_] == spk[rows])[has].sum())
        n1 += int(has.sum())
    return dict(eer=eer_from_hist(g_sf, imp), eer_leaky=eer_from_hist(g_lk, imp),
                rank1=r1 / max(n1, 1), mindcf01=min_dcf(g_sf, imp, 0.01), mindcf05=min_dcf(g_sf, imp, 0.05))


# ═══════════════════════════════ train ═══════════════════════════════

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", choices=("A", "B", "F"), required=True)
    ap.add_argument("--version", default=None,
                    help="fingerprint version in the file names (fp_<version>__*.npz); default <family>_final")
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--warmup", type=float, default=1.0, help="epochs of linear LR warmup")
    ap.add_argument("--margin-warmup", type=int, default=5, help="epochs to ramp the AAM margin")
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--stop-at", type=float, default=0, help="unix time; no epoch starts if it would end after")
    ap.add_argument("--smoke", action="store_true", help="load everything (RAM/time check), train 2 epochs on 40k random rows, eval on full vox1")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--shuffle-weights", action="store_true",
                    help="control: each row gets the weight image of a row of another speaker")
    ap.add_argument("--no-aug", action="store_true",
                    help="control: train on the clean vox2 rows only")
    ap.add_argument("--features", choices=("all", "weights", "rates"), default="all",
                    help="control: token holds weights + rates (all), only the weights, or only the rates")
    ap.add_argument("--w-noise", type=float, default=0.0,
                    help="train only: Gaussian weight noise, in units of the raw training-weight sd")
    ap.add_argument("--neuron-drop", type=float, default=0.0,
                    help="train only: fraction of hidden neurons whose incoming weights are zeroed each step")
    ap.add_argument("--speaker-frac", type=float, default=1.0,
                    help="scaling: train on this nested random fraction of the vox2 speakers")
    ap.add_argument("--model", choices=("attn", "graph"), default="attn",
                    help="attn: tokens = hidden neurons (AttnNet); graph: input + hidden neurons as nodes, synapses as edges")
    ap.add_argument("--join", default="",
                    help="comma list of versions to append as independent networks (lab_04)")
    ap.add_argument("--stack", default="l1",
                    help="token layers: l1 (default), an L2 head (l2x4, l2x2) or l1+<head>")
    ap.add_argument("--cpu", action="store_true", help="force CPU (local tests)")
    ap.add_argument("--mmap", default="",
                    help="lab_05: .npy path; the TRAIN weights live there as a memory map, not in RAM (F_sparse120)")
    ap.add_argument("--per-session-epoch", type=int, default=0,
                    help="lab_09: each epoch <= K windows per session (fresh draw), clean + 1 aug copy each")
    ap.add_argument("--k-subset", type=int, default=0,
                    help="lab_09 arm A: train only on the windows a --per-session K extraction picks, clean + #aug1")
    a = ap.parse_args()
    stack = a.stack.split("+")
    heads = [g for g in stack if g != "l1"]
    plain = stack == ["l1"]
    join = [v for v in a.join.split(",") if v]
    assert not join or (plain and a.model == "attn"), "--join: plain attention reader only"
    assert not (a.mmap and (join or a.no_aug or a.speaker_frac < 1)), "--mmap: not with --join / --no-aug / --speaker-frac"
    assert plain or (a.model == "attn" and not (a.w_noise or a.neuron_drop)), \
        "--stack beyond l1: attention reader only, no --w-noise / --neuron-drop"
    assert not (a.shuffle_weights and a.features == "rates"), "--shuffle-weights is moot with --features rates"
    reg = a.w_noise > 0 or a.neuron_drop > 0
    assert not (reg and a.features == "rates"), "--w-noise/--neuron-drop are moot with --features rates"
    a.version = a.version or f"{a.family}_final"
    assert a.version.startswith(a.family) or (a.family == "F" and a.version.startswith(("P2_", "P2M_"))) \
        or (a.family == "F" and a.version in ("C0", "C0M")), \
        "--version must belong to --family (geometry)"   # B_*, B2_*; lab_09: P2_* are F networks; lab_10: C0 (arm C2); lab_11: P2M_*, C0M
    assert not (a.mmap and (a.per_session_epoch or a.k_subset)), "--mmap: not with --per-session-epoch / --k-subset"
    assert not (a.smoke and a.per_session_epoch), "--smoke: not with --per-session-epoch"
    if a.smoke:
        a.epochs = 2
    os.makedirs(a.out, exist_ok=True)
    tag = ((a.family if a.version == f"{a.family}_final" else a.version) + ("_graph" if a.model == "graph" else "") + ("_shufW" if a.shuffle_weights else "") + ("_noaug" if a.no_aug else "")
           + ("" if a.features == "all" else f"_{a.features}only")
           + (f"_spk{a.speaker_frac:g}" if a.speaker_frac < 1 else "")
           + (f"_wn{a.w_noise:g}" if a.w_noise else "") + (f"_nd{a.neuron_drop:g}" if a.neuron_drop else "")
           + ("" if plain else "_" + a.stack.replace("+", "-")) + (f"_join{len(join) + 1}" if join else "")
           + (f"_k{a.k_subset}" if a.k_subset else "") + (f"_pse{a.per_session_epoch}" if a.per_session_epoch else "")
           + f"_s{a.seed}")                                       # lab_10: several seeds per session
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    dev = torch.device("cpu" if a.cpu or not torch.cuda.is_available() else "cuda")
    log(f"device {dev} {torch.cuda.get_device_name(0) if dev.type == 'cuda' else ''} | args {vars(a)}")

    t0 = time.time()
    tr_files, te_files = shard_files(a.data, a.version, "vox2"), shard_files(a.data, a.version, "vox1")
    log(f"loading train ({len(tr_files)} files)")
    extra_h = 0
    for v in join:
        with np.load(shard_files(a.data, v, "vox2")[0]) as z:
            extra_h += z["hid_counts"].shape[1]
    tr = load(tr_files, heads, extra_h, a.mmap or None)
    log(f"loading eval ({len(te_files)} files)")
    te = load(te_files, heads, extra_h)
    if join:
        log(f"joining {join}")
        append_networks(tr, [shard_files(a.data, v, "vox2") for v in join])
        append_networks(te, [shard_files(a.data, v, "vox1") for v in join])
    if a.no_aug:
        k = np.flatnonzero(tr["AUG"] == "")
        log(f"control: clean rows only, {len(k)} of {len(tr['AUG'])} train rows kept")
        for n in list(tr):
            if n in ROW_KEYS(tr):
                tr[n] = tr[n][k]                                  # one array at a time: peak RAM ~ 1.5x W
        assert (tr["AUG"] == "").all()
    if a.k_subset:
        k, keep = k_subset_rows(window_table(tr["LBL"]), a.k_subset)
        log(f"arm A: windows of a --per-session {a.k_subset} extraction: {int(keep.sum())} of {len(keep)} windows, "
            f"{len(k)} of {len(tr['LBL'])} train rows (clean + #aug1)")
        for n in list(tr):
            if n in ROW_KEYS(tr):
                tr[n] = tr[n][k]
    if a.speaker_frac < 1:
        u = np.unique(tr["PID"].astype(str))
        order = np.random.default_rng(a.seed + 2).permutation(len(u))   # own stream: rest of the run = main runs
        keep = u[order[:max(1, round(a.speaker_frac * len(u)))]]
        k = np.flatnonzero(np.isin(tr["PID"].astype(str), keep))
        log(f"scaling: {len(keep)} of {len(u)} speakers, {len(k)} of {len(tr['PID'])} train rows kept")
        for n in list(tr):
            if n in ROW_KEYS(tr):
                tr[n] = tr[n][k]
    if a.smoke:
        full_rows = len(tr["W"])
        k = np.sort(rng.choice(full_rows, min(40000, full_rows), replace=False))
        tr = {n: (v[k] if isinstance(v, np.ndarray) and n in ROW_KEYS(tr) else v) for n, v in tr.items()}
        log(f"smoke: training on {len(k)} of {full_rows} rows")
    assert np.array_equal(tr["in_idx"], te["in_idx"])
    for d in (tr, te):
        set_stack(d, stack)
    y, n_cls = codes(tr["PID"])
    te_spk, _ = codes(te["PID"])
    te_ses, _ = codes(te["SID"])
    assert not set(tr["PID"]) & set(te["PID"]), "train/eval speaker overlap"
    if a.shuffle_weights:
        srng = np.random.default_rng(a.seed + 1)              # own stream: rest of the run = main runs
        for d in (tr, te):
            shuffle_weights(d, srng)
            assert not (d["PID"][d["WIDX"]] == d["PID"]).any()
            assert np.array_equal(np.sort(d["WIDX"]), np.arange(len(d["WIDX"])))
        log("control: weights shuffled across speakers (train and eval), rates kept")
    n_aug = int((tr["AUG"] != "").sum())
    log(f"loaded in {time.time() - t0:.0f}s: train {len(y)} rows ({n_aug} augmented), {n_cls} speakers | "
        f"eval {len(te_spk)} rows, {te_spk.max() + 1} speakers, {te_ses.max() + 1} sessions | "
        f"W {tr['W'].shape[1:]} n_in {tr['IR'].shape[1]} H {tr['HR'].shape[1]} | "
        f"{'memmap' if a.mmap else 'RAM'} W {tr['W'].nbytes / 1e9:.1f} GB")

    g = GEOM[a.family]
    if join or a.family == "F":
        g = dict(n_bands=tr["W"].shape[-1], hpb=1)             # every neuron of every network has its own identity
        # (lab_05: also any F network: H 24 gives GEOM["F"] unchanged, H 120 needs 120 identities)
    if plain:
        net = {"attn": AttnNet, "graph": GraphNet}[a.model](tr["in_idx"], tr["IR"].shape[1], g["n_bands"], g["hpb"], a.d, a.layers, a.heads,
                      features=a.features).to(dev)
    else:
        groups = [dict(in_idx=tr["in_idx"], n_src=tr["IR"].shape[1], **g) if s == "l1" else
                  dict(in_idx=tr[f"in_idx_{s}"], n_src=tr["HR"].shape[1], **tr[f"geom_{s}"]) for s in stack]
        net = StackAttnNet(groups, a.d, a.layers, a.heads, features=a.features).to(dev)
    # token feature standardisation from 20k training rows
    k = rng.choice(len(y), min(20000, len(y)), replace=False)
    net.fit_norm(*(torch.from_numpy(x).float().to(dev) for x in rows(tr, np.sort(k))))
    w_sd = float(rows(tr, np.sort(k))[0].astype(np.float32).std())
    if reg:
        log(f"regularisation: weight noise {a.w_noise} x sd {w_sd:.4f}, neuron drop {a.neuron_drop}")
    aam = AAMSoftmax(256, n_cls).to(dev)
    n_par = sum(p.numel() for p in net.parameters())
    log(f"model: {n_par / 1e6:.2f}M params (+ AAM {aam.W.numel() / 1e6:.2f}M), "
        + (f"{net.H} tokens x {net.n_feat} features" if a.model == "attn"
           else f"{net.n_in} input + {net.H} hidden nodes, {net.n_edges} edges"))

    if a.per_session_epoch:
        wt = window_table(tr["LBL"])
        srng = np.random.default_rng(a.seed + 3)                 # own stream
        n_ep = len(epoch_rows(wt, a.per_session_epoch, np.random.default_rng(0)))
        log(f"per-session resampling: <= {a.per_session_epoch} windows per session per epoch: {n_ep} of {len(y)} rows "
            f"per epoch ({len(wt['wkey'])} windows, {len(wt['skey'])} sessions)")
    steps_ep = (n_ep if a.per_session_epoch else len(y)) // a.batch
    total, warm = steps_ep * a.epochs, int(steps_ep * a.warmup)
    opt = torch.optim.AdamW([{"params": [p for p in net.parameters() if p.ndim > 1], "weight_decay": a.wd},
                             {"params": [p for p in net.parameters() if p.ndim <= 1], "weight_decay": 0.0},
                             {"params": aam.parameters(), "weight_decay": a.wd}], lr=a.lr)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / max(warm, 1) if s < warm
        else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(total - warm, 1))))
    scaler = torch.amp.GradScaler(enabled=dev.type == "cuda")

    hist, best, ep_s = [], None, None
    for ep in range(a.epochs):
        if a.stop_at and ep_s and time.time() + 1.1 * ep_s > a.stop_at:
            log(f"stop: epoch {ep} would end after --stop-at")
            break
        te0 = time.time()
        net.train(); aam.train()
        m = aam.m * min(1.0, ep / max(a.margin_warmup, 1))
        if a.per_session_epoch:
            er = epoch_rows(wt, a.per_session_epoch, srng)
            assert len(er) == n_ep
            perm = er[rng.permutation(len(er))]
        else:
            perm = rng.permutation(len(y))
        lsum = asum = 0.0
        for i in range(steps_ep):
            idx = np.sort(perm[i * a.batch:(i + 1) * a.batch])
            xs = [torch.from_numpy(x).to(dev, non_blocking=True) for x in rows(tr, idx)]
            w, rest = xs[0], xs[1:]
            yy = torch.from_numpy(y[idx]).to(dev)
            if reg:                                               # torch RNG only: batch order = main runs
                w = w.float()
                if a.w_noise:
                    w = w + a.w_noise * w_sd * torch.randn_like(w)
                if a.neuron_drop:
                    w = w * (torch.rand(w.shape[0], 1, 1, w.shape[3], device=dev) >= a.neuron_drop)
            with torch.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda"):
                e = net(w, *rest)
            loss, acc = aam(e, yy, m)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(list(net.parameters()) + list(aam.parameters()), 5.0)
            scaler.step(opt); scaler.update(); sched.step()
            lsum += loss.item(); asum += acc.item()
            if i == 9 and ep == 0:
                t9 = time.time()
            if i == 109 and ep == 0:
                s_step = (time.time() - t9) / 100
                full_steps = (full_rows if a.smoke else len(y)) // a.batch
                log(f"  {s_step * 1000:.0f} ms/step -> ~{s_step * full_steps / 60:.1f} min per full-data epoch "
                    f"({full_steps} steps)")
            if (i + 1) % max(steps_ep // 5, 1) == 0:
                log(f"  ep {ep} step {i + 1}/{steps_ep} loss {lsum / (i + 1):.3f} acc {asum / (i + 1):.3f}")
        t_tr = time.time() - te0
        tv = time.time()
        r = verify(embed(net, te, dev), te_spk, te_ses, dev)
        t_ev = time.time() - tv
        ep_s = time.time() - te0
        row = dict(epoch=ep, loss=lsum / steps_ep, train_acc=asum / steps_ep, margin=m,
                   lr=sched.get_last_lr()[0], **r, train_s=t_tr, eval_s=t_ev)
        hist.append(row)
        is_best = best is None or r["eer"] < best["eer"]
        if is_best:
            best = row
            torch.save(dict(net=net.state_dict(), aam=aam.state_dict(), args=vars(a), row=row),
                       os.path.join(a.out, f"best_{tag}.pt"))
        log(f"ep {ep}: loss {row['loss']:.3f} acc {row['train_acc']:.3f} | vox1 EER {r['eer']:.4f} "
            f"(leaky {r['eer_leaky']:.4f}) rank1 {r['rank1']:.3f} minDCF {r['mindcf01']:.3f}/{r['mindcf05']:.3f}{'  *best*' if is_best else ''} | "
            f"train {t_tr / 60:.1f} min, eval {t_ev / 60:.1f} min")
        json.dump(dict(family=a.family, args=vars(a), best=best, history=hist),
                  open(os.path.join(a.out, f"history_{tag}.json"), "w"), indent=1)
    import resource
    log(f"peak RAM {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.1f} GB")
    log(f"done. best epoch {best['epoch']}: vox1 EER {best['eer']:.4f} rank1 {best['rank1']:.3f}")


if __name__ == "__main__":
    main()

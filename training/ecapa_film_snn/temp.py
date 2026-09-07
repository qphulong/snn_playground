"""
temp.py — the four temporary diagnostic cells lifted out of ecapa_film_snn.ipynb.

NOT AN IMPORTABLE MODULE, and not runnable on its own. Each block below was a
notebook cell and still reads the notebook's globals (`train_fp`, `test_fp`,
`device`, `CKPT_DIR`, `SR`, `CLIP_SEC`, `EMBED_DIM`, `ECAPA_TDNN`, ...). To run
one, paste it back into ecapa_film_snn.ipynb after the cells listed in its
header and execute it there.

They are one-way: everything they define is named PROBE*/_p*/_q*/_r3*/_r4*, and
nothing in the training pipeline reads any of it. That is why they could be
moved out without touching the pipeline. They read the fingerprint memmaps
directly rather than through `FingerprintBank.batch()`, so `FP_SHUFFLE` does not
reach them — they always measure real fingerprints. Do not rely on that if you
ever move one onto `.batch()`.

Their findings are already written up in RESULTS.md §§3-6; this file is the
reproduction path, not the result.

STALE: Experiment 5 decodes its own eval clips at `-t CLIP_SEC` and scores them
with `best_ecapa_C1024_nofilm.pt`, which was trained at CLIP_SEC = 2.0. The
notebook now uses 5.0, so that checkpoint would be fed 5s audio and its w=0
baseline of EER 0.1353 will not reproduce. Re-running it needs either a
5s-trained checkpoint or a local `_r4_cap = int(2.0 * SR)` override.
"""


# ==============================================================================
# Experiment 2 — does the fingerprint carry speaker identity at all?
# Was: ecapa_film_snn.ipynb cell 12   |   needs: cells 1, 2, 3   |   runtime: ~1 min
# ==============================================================================

# ══════════════════════════════════════════════════════════════════════════════
#  TEMPORARY PROBE — does the SNN fingerprint carry speaker identity AT ALL?
#  Self-contained. Delete this cell once the question is answered; nothing else
#  in the notebook reads anything it defines (every name here is PROBE_*/_p*).
#
#  Runs THIS notebook's own eval protocol (session-free all-pairs retrieval,
#  EER / Rank-1 / Rank-5 / mAP) directly on the raw fingerprints with **L1
#  distance** — no ECAPA, no training, no audio. If the fingerprints alone are at
#  chance for speaker retrieval, the ~1% FiLM delta is not identity information
#  and no number of seeds will change that. Also breaks the answer down per
#  component, which is the 4-run ablation for free.
#
#  PREREQUISITES: only the CONFIG cell and the fingerprint-cache cell (they define
#  `test_fp` / `train_fp` / `device`). The audio-decode, WaveBank and train cells
#  are NOT needed — skip them and jump straight here.
#
#  Reference points printed below: EER 0.5 = chance; the `random` control row is
#  an empirical floor (Gaussian noise features, same protocol, same N).
# ══════════════════════════════════════════════════════════════════════════════
import numpy as np, torch, time

PROBE_BANK      = test_fp    # vox1 eval fingerprints (speakers unseen by any training)
PROBE_MAX_CLIPS = 5000       # random subsample; None = all 22496 (cost is O(N^2*D),
                             #  and the N x N score matrix must fit in GPU memory:
                             #  5000 -> 100 MB, 22496 -> 2.0 GB)
PROBE_SEED      = 0
PROBE_ROW_BLOCK = 128

# Each component on its own, then all four concatenated. "l1-normalised" divides
# every vector by its own L1 mass first: without it, raw L1 distance is dominated
# by how much total weight/activity a sample has (silent-cell zeroing makes that
# vary a lot between clips), which would measure loudness, not identity.
PROBE_CONFIGS = [
    ("in_weights",      False), ("in_weights",      True),
    ("hid_weights",     False), ("hid_weights",     True),
    ("input_activity",  False), ("input_activity",  True),
    ("hidden_activity", False), ("hidden_activity", True),
    ("all4",            True),
    ("random",          False),   # control: Gaussian noise -> expect EER ~ 0.5
]

# ── Sample selection + protocol masks ─────────────────────────────────────────
_prng = np.random.default_rng(PROBE_SEED)
_n_all = PROBE_BANK.n
if PROBE_MAX_CLIPS is None or PROBE_MAX_CLIPS >= _n_all:
    _rows = np.arange(_n_all)
else:
    _rows = np.sort(_prng.choice(_n_all, PROBE_MAX_CLIPS, replace=False))
_N = len(_rows)

_pid = PROBE_BANK.person_ids[_rows]
_sid = PROBE_BANK.session_ids[_rows]
_lab = torch.as_tensor(np.unique(_pid, return_inverse=True)[1], device=device)
_rid = torch.as_tensor(
    np.unique(np.char.add(np.char.add(_pid, "/"), _sid), return_inverse=True)[1],
    device=device)

# Same exclusion rule as retrieval_metrics(session_free=True): drop same-recording
# pairs. prepare_fingerprints keeps exactly ONE utterance per session, so this
# degenerates to excluding the diagonal — printed below so that's visible, not assumed.
_excl  = _rid[:, None] == _rid[None, :]
_same  = (_lab[:, None] == _lab[None, :]) & (~_excl)
_valid = ~_excl
_rel        = _same.sum(dim=1)
_n_valid    = _valid.sum(dim=1)
_chance_r1  = float((_rel.float() / _n_valid.clamp(min=1).float()).mean())
_ok_rows    = _rel > 0

print(f"[probe] bank={_N}/{_n_all} clips | {len(set(_pid.tolist()))} speakers | "
      f"{int(_rel.float().mean())} same-speaker targets per query (median "
      f"{int(_rel.median())})")
print(f"[probe] excluded pairs per query: {float(_excl.sum(1).float().mean()):.2f} "
      f"(1.0 == self only, i.e. one utterance per session as expected)")
print(f"[probe] queries with >=1 target: {int(_ok_rows.sum())}/{_N} | "
      f"chance Rank-1 = {_chance_r1:.4f} | chance EER = 0.5")
print()

# ── Feature builders ──────────────────────────────────────────────────────────
def _probe_features(key, l1_norm):
    if key == "random":
        g = torch.Generator(device="cpu").manual_seed(PROBE_SEED)
        X = torch.randn(_N, 512, generator=g).to(device)
    elif key == "all4":
        # Concatenate AFTER per-block L1 normalisation, otherwise the two 5888-d
        # weight blocks outweigh the two 128-d activity blocks ~46:1 by dimension.
        X = torch.cat([_probe_features(k, True) for k in
                       ("in_weights", "hid_weights", "input_activity", "hidden_activity")],
                      dim=1)
        return X
    else:
        a = np.asarray(getattr(PROBE_BANK, key)[_rows]).astype(np.float32).reshape(_N, -1)
        X = torch.from_numpy(np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0)).to(device)
    if l1_norm:
        X = X / X.abs().sum(dim=1, keepdim=True).clamp(min=1e-8)
    return X

# ── Retrieval metrics under L1 distance ───────────────────────────────────────
def _probe_eval(X):
    """Same metric definitions as retrieval_metrics(), scored by -L1 distance.
    EER is computed exactly here (global sort over every valid pair) rather than
    from a 20000-bin histogram — N is small enough that exactness is free."""
    ranks = torch.arange(1, _N + 1, device=device, dtype=torch.float32).view(1, -1)
    r1 = r5 = 0; ap_sum = 0.0; n_ok = 0
    s_parts, y_parts = [], []

    for s in range(0, _N, PROBE_ROW_BLOCK):
        e = X[s:s + PROBE_ROW_BLOCK]
        d = torch.cdist(e, X, p=1)                     # (b, N) L1 distance
        sc = -d                                        # higher = more similar
        blk = slice(s, s + e.shape[0])
        ex, sm, vl = _excl[blk], _same[blk], _valid[blk]
        sc = sc.masked_fill(ex, -float("inf"))
        order = torch.argsort(sc, dim=1, descending=True)
        sm_sorted = torch.gather(sm, 1, order).float()
        r1 += sm_sorted[:, 0].sum().item()
        r5 += (sm_sorted[:, :5].sum(dim=1) > 0).sum().item()
        prec = torch.cumsum(sm_sorted, dim=1) / ranks
        rel  = sm.sum(dim=1)
        ap   = (prec * sm_sorted).sum(dim=1) / rel.clamp(min=1)
        ok   = rel > 0
        ap_sum += float(ap[ok].sum()); n_ok += int(ok.sum())

        s_parts.append(sc[vl]); y_parts.append(sm[vl])

    # Exact EER over all valid pairs (each unordered pair appears twice — that
    # affects neither FRR nor FAR, both being ratios within their own class).
    sc_all = torch.cat(s_parts); y_all = torch.cat(y_parts).float()
    del s_parts, y_parts
    o   = torch.argsort(sc_all, descending=True)
    y   = y_all[o]
    tp  = torch.cumsum(y, 0);        fp = torch.cumsum(1.0 - y, 0)
    frr = 1.0 - tp / tp[-1].clamp(min=1);  far = fp / fp[-1].clamp(min=1)
    k   = int(torch.argmin((frr - far).abs()))
    eer = float((frr[k] + far[k]) / 2)
    del sc_all, y_all, o, y, tp, fp, frr, far
    return dict(eer=eer, rank1=r1 / max(n_ok, 1), rank5=r5 / max(n_ok, 1),
                mAP=ap_sum / max(n_ok, 1))

# ── Run ───────────────────────────────────────────────────────────────────────
print(f"{'component':>16s} {'norm':>5s} {'dim':>6s} | {'EER':>7s} {'R@1':>7s} "
      f"{'R@5':>7s} {'mAP':>7s} | {'sec':>5s}")
print("-" * 74)
_probe_results = {}
for _key, _nrm in PROBE_CONFIGS:
    _t0 = time.time()
    _X = _probe_features(_key, _nrm)
    _m = _probe_eval(_X)
    _probe_results[(_key, _nrm)] = _m
    print(f"{_key:>16s} {'L1' if _nrm else '-':>5s} {_X.shape[1]:>6d} | "
          f"{_m['eer']:>7.4f} {_m['rank1']:>7.4f} {_m['rank5']:>7.4f} "
          f"{_m['mAP']:>7.4f} | {time.time()-_t0:>5.0f}", flush=True)
    del _X
    torch.cuda.empty_cache()

print("-" * 74)
print(f"chance: EER 0.5000, R@1 {_chance_r1:.4f}. ECAPA on this eval set (2s clips, "
      f"full 22496 gallery): EER 0.1328 no-FiLM / 0.1314 FiLM.")
print("NOTE: EER is comparable across gallery sizes; R@1/R@5/mAP on a "
      f"{_N}-clip subsample are optimistic vs the full 22496-clip gallery.")


# ==============================================================================
# Experiment 3 — why is it so weak? (variance / PCA / Fisher)
# Was: ecapa_film_snn.ipynb cell 13   |   needs: cells 1, 2, 3   |   runtime: ~2 min
# ==============================================================================

# ══════════════════════════════════════════════════════════════════════════════
#  TEMPORARY DIAGNOSTIC #2 — WHY is there so little identity in the fingerprints?
#  Delete once answered. Self-contained; every name is PROBE2_*/_q*.
#
#  The L1 probe said the signal is real but ~useless (EER 0.40) and sits in the
#  INPUT side, not the STDP-learned side. This cell tests the suspected mechanism:
#  that every clip's fingerprint is pinned near one shared attractor, so there is
#  barely any between-clip variance for identity to live in.
#
#  Four questions, per component:
#    1. HOW MUCH does a fingerprint vary between clips at all?  (spread ||sd||/||mean||,
#       and what fraction of entries are exactly 0 from silent-cell masking)
#    2. Is that variance ONE global factor?                     (PCA: var explained by PC1)
#    3. Is that factor just loudness / silence?                 (|corr| of PC1 with total
#       mass and with per-sample zero-fraction)
#    4. Is ANY of the variance speaker-related?                 (Fisher ratio F =
#       between-speaker var / within-speaker var, per dim. F = 1 means no speaker
#       structure whatsoever; the `random` control row shows the empirical null.)
#  Plus, for in_weights only: how far did STDP actually move the weights off the
#  shared W_IH_INIT that every wav starts from?
#
#  PREREQUISITES: the CONFIG cell and the fingerprint-cache cell only (`train_fp`,
#  `test_fp`, `device`). No audio decode, no training. Runs in ~1-2 minutes.
#
#  Sampling: whole speakers (not random clips), so within-speaker variance is
#  estimated from ~25 clips each rather than ~1. Defaults to the vox2 train bank
#  because vox1 averages only ~4 clips/speaker.
# ══════════════════════════════════════════════════════════════════════════════
import numpy as np, torch, time

PROBE2_BANK        = train_fp   # vox2: ~25 clips/speaker -> usable within-speaker variance
PROBE2_N_SPEAKERS  = 300
PROBE2_MAX_PER_SPK = 30
PROBE2_SEED        = 0
PROBE2_KEYS        = ("in_weights", "hid_weights", "input_activity", "hidden_activity")

# ── Sample whole speakers ─────────────────────────────────────────────────────
_q_rng = np.random.default_rng(PROBE2_SEED)
_q_pid_all = PROBE2_BANK.person_ids
_q_speakers = _q_rng.choice(np.unique(_q_pid_all), PROBE2_N_SPEAKERS, replace=False)
_q_rows = []
for _s in _q_speakers:
    _idx = np.flatnonzero(_q_pid_all == _s)
    if len(_idx) > PROBE2_MAX_PER_SPK:
        _idx = _q_rng.choice(_idx, PROBE2_MAX_PER_SPK, replace=False)
    _q_rows.append(_idx)
_q_rows = np.sort(np.concatenate(_q_rows))
_q_N = len(_q_rows)
_q_spk = torch.as_tensor(np.unique(_q_pid_all[_q_rows], return_inverse=True)[1], device=device)
_q_S = int(_q_spk.max()) + 1
print(f"[diag] {_q_N} clips from {_q_S} speakers "
      f"({_q_N/_q_S:.1f} clips/speaker) out of {PROBE2_BANK.n}\n")


def _q_load(key):
    if key == "random":
        g = torch.Generator(device="cpu").manual_seed(PROBE2_SEED)
        return torch.randn(_q_N, 512, generator=g).to(device)
    a = np.asarray(getattr(PROBE2_BANK, key)[_q_rows]).astype(np.float32).reshape(_q_N, -1)
    return torch.from_numpy(np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0)).to(device)


def _q_corr(a, b):
    a = a - a.mean(); b = b - b.mean()
    d = (a.norm() * b.norm()).clamp(min=1e-12)
    return float((a @ b / d).abs())


def _q_analyse(X):
    N, D = X.shape
    mu, sd = X.mean(0), X.std(0)
    spread   = float(sd.norm() / mu.norm().clamp(min=1e-12))
    zero_fr  = float((X == 0).float().mean())
    dead     = float((sd < 1e-6).float().mean())          # entries constant across all clips

    Xc  = X - mu
    tot = (Xc ** 2).sum().clamp(min=1e-12)
    q   = int(min(64, D, N - 1))
    U, Sv, _ = torch.pca_lowrank(Xc, q=q, center=False)
    ev  = (Sv ** 2) / tot
    pc1_scores = U[:, 0] * Sv[0]

    mass = X.abs().sum(1)
    zfr  = (X == 0).float().mean(1)

    # Fisher ratio per dim: between-speaker variance / pooled within-speaker variance.
    # F = 1 under the null (no speaker structure) — see the `random` control row.
    cnt  = torch.zeros(_q_S, device=X.device).index_add_(
        0, _q_spk, torch.ones(N, device=X.device))
    sums = torch.zeros(_q_S, D, device=X.device).index_add_(0, _q_spk, X)
    mu_s = sums / cnt[:, None].clamp(min=1)
    within  = ((X - mu_s[_q_spk]) ** 2).sum(0) / max(N - _q_S, 1)
    between = (cnt[:, None] * (mu_s - mu) ** 2).sum(0) / max(_q_S - 1, 1)
    live = sd > 1e-6
    F = (between / within.clamp(min=1e-12))[live]

    return dict(D=D, spread=spread, zero_fr=zero_fr, dead=dead,
                pc1=float(ev[0]), pc5=float(ev[:5].sum()), pc20=float(ev[:20].sum()),
                c_mass=_q_corr(pc1_scores, mass), c_zero=_q_corr(pc1_scores, zfr),
                F_med=float(F.median()) if F.numel() else float("nan"),
                F_p99=float(torch.quantile(F, 0.99)) if F.numel() else float("nan"))


print(f"{'component':>16s} {'dim':>6s} {'spread':>7s} {'zero%':>6s} {'dead%':>6s} | "
      f"{'PC1':>6s} {'PC1-5':>6s} {'PC1-20':>7s} | {'|r|mass':>7s} {'|r|zero':>7s} | "
      f"{'F med':>6s} {'F p99':>6s}")
print("-" * 108)
_q_res = {}
for _k in PROBE2_KEYS + ("random",):
    _X = _q_load(_k)
    _r = _q_analyse(_X)
    _q_res[_k] = _r
    print(f"{_k:>16s} {_r['D']:>6d} {_r['spread']:>7.3f} {_r['zero_fr']*100:>5.1f}% "
          f"{_r['dead']*100:>5.1f}% | {_r['pc1']:>6.3f} {_r['pc5']:>6.3f} {_r['pc20']:>7.3f} | "
          f"{_r['c_mass']:>7.3f} {_r['c_zero']:>7.3f} | {_r['F_med']:>6.2f} {_r['F_p99']:>6.2f}",
          flush=True)
    del _X; torch.cuda.empty_cache()
print("-" * 108)
print("spread = ||sd||/||mean|| across clips (small => every clip's fingerprint is nearly")
print("         the same vector). zero% = entries zeroed by silent-cell masking.")
print("dead%  = entries identical in EVERY clip. PC1..  = fraction of between-clip variance")
print("         explained. |r|mass/|r|zero = how much PC1 is just loudness / silence.")
print("F      = between-speaker / within-speaker variance per dim; 1.0 = no speaker structure")
print("         (check the `random` row: it should sit at ~1.0).\n")

# ── in_weights only: how far did STDP move off the shared init? ───────────────
# W_IH_INIT is identical for every wav, so if the corpus mean fingerprint is still
# ~= init and per-clip displacement is small, 2s of exposure never left the attractor.
# Formulas verbatim from prepare_fingerprints.ipynb's _fingerprint_core.py.
_qN_IN, _qN_H, _qN_CH, _qN_PC, _qR, _qP, _qNORM = 128, 128, 64, 2, 11, 3, 1.0455
_qd = np.abs((np.arange(_qN_IN) // _qN_PC).reshape(-1, 1) - (np.arange(_qN_H) // _qN_PC).reshape(1, -1))
_qd = np.minimum(_qd, _qN_CH - _qd)
_qtopo = np.maximum(0.0, 1.0 - (_qd / _qR) ** _qP)
_qsrc, _qtgt = np.where(_qd <= _qR)
_qW = np.zeros((_qN_IN, _qN_H)); _qW[_qsrc, _qtgt] = _qtopo[_qsrc, _qtgt]
for _j in range(_qN_H):
    _qr = _qsrc[_qtgt == _j]; _qs = _qW[_qr, _j].sum()
    if _qs > 0: _qW[_qr, _j] *= _qNORM / _qs
_qoff = (np.arange(_qN_H) // _qN_PC)[None, :] + np.arange(-_qR, _qR + 1)[:, None]
_qIDX = np.stack([(_qoff % _qN_CH) * _qN_PC + t for t in range(_qN_PC)])
_qINIT = torch.from_numpy(
    _qW[_qIDX, np.broadcast_to(np.arange(_qN_H), _qIDX.shape)].astype(np.float32)
).reshape(-1).to(device)

_X = _q_load("in_weights")
_qlive = (_X != 0) & (_qINIT[None, :] != 0)     # ignore silent-cell zeros, which are a
                                                 # masking artefact, not an STDP change
_qrel = ((_X - _qINIT[None, :]).abs() * _qlive).sum(1) / (_qINIT[None, :].abs() * _qlive).sum(1).clamp(min=1e-12)
_qmean = _X.mean(0)
print(f"[init] per-clip relative displacement from W_IH_INIT (non-masked entries only):")
print(f"       median {float(_qrel.median()):.4f}  p10 {float(torch.quantile(_qrel,0.1)):.4f}"
      f"  p90 {float(torch.quantile(_qrel,0.9)):.4f}")
print(f"[init] corpus-mean fingerprint vs init: cosine "
      f"{float(torch.nn.functional.cosine_similarity(_qmean, _qINIT, dim=0)):.4f}")
print(f"[init] between-clip spread vs displacement-from-init: "
      f"{_q_res['in_weights']['spread']:.4f} vs {float(_qrel.median()):.4f}")
print("       If displacement is LARGE but spread is SMALL, STDP moves every clip to the")
print("       SAME new place (a shared attractor). If BOTH are small, STDP barely moved")
print("       anything in 2s. The two imply different upstream fixes.")
del _X; torch.cuda.empty_cache()


# ==============================================================================
# Experiment 4 — how much is actually extractable?
# Was: ecapa_film_snn.ipynb cell 14   |   needs: cells 1, 2, 3   |   runtime: ~5 min
# ==============================================================================

# ══════════════════════════════════════════════════════════════════════════════
#  TEMPORARY DIAGNOSTIC #3 — how much speaker identity is EXTRACTABLE?
#  Delete once answered. Self-contained; every name is PROBE3_*/_r3*.
#
#  Diagnostic #2 found real speaker structure (F 3.0-5.7 vs null 0.99) that is
#  low-rank and dominated by an energy/silence factor (PC1 |r| 0.90 with total
#  mass). That explains why raw L1 retrieval looked near-chance without proving
#  the fingerprints are empty. Two tests here, cheap -> expensive:
#
#  PART A (unsupervised, seconds): re-run the SAME retrieval after removing the
#    energy directions. If EER moves sharply off 0.40, energy-dominance is
#    confirmed as the reason the first probe failed.
#  PART B (supervised, minutes): train a linear head and an MLP on vox2
#    fingerprints -> speaker ID, then evaluate retrieval on HELD-OUT vox1
#    speakers. This upper-bounds what FiLM could ever extract from these
#    fingerprints, and is the honest decider for the whole direction.
#
#  All PCA / whitening / standardisation statistics are fit on vox2 (train) and
#  applied to vox1 (eval) — never fit on the evaluation set.
#
#  PREREQUISITES: the CONFIG cell and the fingerprint-cache cell only
#  (`train_fp`, `test_fp`, `device`). No audio decode, no training cells.
#
#  The eval subsample is byte-identical to diagnostic #1's (same seed, same draw),
#  so the "raw / L1" rows below MUST reproduce that table — a built-in check.
# ══════════════════════════════════════════════════════════════════════════════
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, time

PROBE3_KEYS      = ("in_weights", "hid_weights", "input_activity", "hidden_activity")
PROBE3_EVAL_N    = 5000     # vox1 clips; matches diagnostic #1 exactly
PROBE3_FIT_N     = 10000    # vox2 clips used to fit PCA / standardisation
PROBE3_TRAIN_N   = 80000    # vox2 clips used to train the supervised probe
PROBE3_SEED      = 0
PROBE3_EPOCHS    = 20
PROBE3_BATCH     = 1024
PROBE3_EMBED     = 192      # same embedding width ECAPA uses
PROBE3_SCALE     = 30       # cosine-head scale (AAMSoftmax with m=0)

_r3_dev = device

# ── Eval-set masks (identical protocol + identical rows as diagnostic #1) ─────
_r3_rows = np.sort(np.random.default_rng(PROBE3_SEED).choice(
    test_fp.n, PROBE3_EVAL_N, replace=False))
_r3_pid = test_fp.person_ids[_r3_rows]
_r3_sid = test_fp.session_ids[_r3_rows]
_r3_lab = torch.as_tensor(np.unique(_r3_pid, return_inverse=True)[1], device=_r3_dev)
_r3_rec = torch.as_tensor(np.unique(
    np.char.add(np.char.add(_r3_pid, "/"), _r3_sid), return_inverse=True)[1], device=_r3_dev)
_r3_excl  = _r3_rec[:, None] == _r3_rec[None, :]
_r3_same  = (_r3_lab[:, None] == _r3_lab[None, :]) & (~_r3_excl)
_r3_valid = ~_r3_excl
_r3_N     = len(_r3_rows)


def _r3_read(bank, rows, keys=PROBE3_KEYS, dtype=np.float32):
    """Concatenated feature matrix for `rows` of `bank`, allocated once at `dtype`
    and filled per component. Building it with concatenate+astype+nan_to_num instead
    would peak at ~4x this size on the 80k-row training read."""
    n = len(rows)
    dims = [int(np.prod(getattr(bank, k).shape[1:])) for k in keys]
    out = np.empty((n, sum(dims)), dtype=dtype)
    o = 0
    for k, d in zip(keys, dims):
        out[:, o:o + d] = np.asarray(getattr(bank, k)[rows]).reshape(n, -1)
        o += d
    np.nan_to_num(out, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    return torch.from_numpy(out)


def _r3_eval(X, metric="l1", block=256):
    """Session-free all-pairs retrieval on the eval subsample. Same metric
    definitions as retrieval_metrics(); EER exact via a global sort."""
    X = X.to(_r3_dev)
    if metric == "cos":
        X = F.normalize(X, dim=1)
    ranks = torch.arange(1, _r3_N + 1, device=_r3_dev, dtype=torch.float32).view(1, -1)
    r1 = r5 = 0; ap_sum = 0.0; n_ok = 0; s_parts, y_parts = [], []
    for s in range(0, _r3_N, block):
        e = X[s:s + block]
        sc = (e @ X.t()) if metric == "cos" else (-torch.cdist(e, X, p=1))
        blk = slice(s, s + e.shape[0])
        ex, sm, vl = _r3_excl[blk], _r3_same[blk], _r3_valid[blk]
        sc = sc.masked_fill(ex, -float("inf"))
        order = torch.argsort(sc, dim=1, descending=True)
        sm_s = torch.gather(sm, 1, order).float()
        r1 += sm_s[:, 0].sum().item()
        r5 += (sm_s[:, :5].sum(dim=1) > 0).sum().item()
        rel = sm.sum(dim=1); ok = rel > 0
        ap = ((torch.cumsum(sm_s, dim=1) / ranks) * sm_s).sum(dim=1) / rel.clamp(min=1)
        ap_sum += float(ap[ok].sum()); n_ok += int(ok.sum())
        s_parts.append(sc[vl]); y_parts.append(sm[vl])
    sc_all = torch.cat(s_parts); y_all = torch.cat(y_parts).float()
    del s_parts, y_parts
    o = torch.argsort(sc_all, descending=True); y = y_all[o]
    tp = torch.cumsum(y, 0); fp = torch.cumsum(1.0 - y, 0)
    frr = 1.0 - tp / tp[-1].clamp(min=1); far = fp / fp[-1].clamp(min=1)
    k = int(torch.argmin((frr - far).abs()))
    out = dict(eer=float((frr[k] + far[k]) / 2), rank1=r1 / max(n_ok, 1),
               rank5=r5 / max(n_ok, 1), mAP=ap_sum / max(n_ok, 1))
    del sc_all, y_all, o, y, tp, fp, frr, far, X
    torch.cuda.empty_cache()
    return out


def _r3_row(name, variant, metric, D, m, t0):
    print(f"{name:>16s} {variant:>9s} {metric:>4s} {D:>6d} | {m['eer']:>7.4f} "
          f"{m['rank1']:>7.4f} {m['rank5']:>7.4f} {m['mAP']:>7.4f} | {time.time()-t0:>5.0f}",
          flush=True)


# ══════════════════════════════════════════════════════════════════════════════
#  PART A — does removing the energy directions rescue unsupervised retrieval?
# ══════════════════════════════════════════════════════════════════════════════
_r3_fit_rows = np.sort(np.random.default_rng(PROBE3_SEED + 1).choice(
    train_fp.n, PROBE3_FIT_N, replace=False))

print("PART A — unsupervised retrieval, energy directions removed "
      "(PCA fit on vox2, applied to vox1)\n")
print(f"{'component':>16s} {'variant':>9s} {'dist':>4s} {'dim':>6s} | {'EER':>7s} "
      f"{'R@1':>7s} {'R@5':>7s} {'mAP':>7s} | {'sec':>5s}")
print("-" * 82)

for _k in PROBE3_KEYS:
    _Xf = _r3_read(train_fp, _r3_fit_rows, (_k,)).to(_r3_dev)
    _mu = _Xf.mean(0)
    _q  = int(min(64, _Xf.shape[1], PROBE3_FIT_N - 1))
    _U, _S, _V = torch.pca_lowrank(_Xf - _mu, q=_q, center=False)
    _sd_pc = (_S / np.sqrt(PROBE3_FIT_N - 1)).clamp(min=1e-6)
    del _Xf, _U; torch.cuda.empty_cache()

    _Xe = _r3_read(test_fp, _r3_rows, (_k,)).to(_r3_dev)
    _Xc = _Xe - _mu
    _variants = {
        "raw":      _Xe,
        "-PC1":     _Xc - (_Xc @ _V[:, :1]) @ _V[:, :1].t(),
        "-PC5":     _Xc - (_Xc @ _V[:, :5]) @ _V[:, :5].t(),
        "whiten64": (_Xc @ _V) / _sd_pc,
    }
    for _vn, _Xv in _variants.items():
        for _met in ("l1", "cos"):
            _t0 = time.time()
            _r3_row(_k, _vn, _met, _Xv.shape[1], _r3_eval(_Xv, _met), _t0)
    del _Xe, _Xc, _variants, _V; torch.cuda.empty_cache()
print("-" * 82)
print("`raw`/`l1` rows must match diagnostic #1's table exactly (same rows, same protocol).")
print("chance EER 0.5 | ECAPA on this eval set: 0.1328 no-FiLM / 0.1314 FiLM.\n")


# ══════════════════════════════════════════════════════════════════════════════
#  PART B — supervised probe: upper bound on extractable identity
# ══════════════════════════════════════════════════════════════════════════════
print("PART B — supervised probe (train on vox2 speakers, eval on held-out vox1)\n")

_r3_tr_rows = np.sort(np.random.default_rng(PROBE3_SEED + 2).choice(
    train_fp.n, min(PROBE3_TRAIN_N, train_fp.n), replace=False))
_r3_Xtr = _r3_read(train_fp, _r3_tr_rows, dtype=np.float16)   # keep in RAM as f16
_r3_ytr = torch.from_numpy(
    np.unique(train_fp.person_ids[_r3_tr_rows], return_inverse=True)[1]).long()
_r3_C = int(_r3_ytr.max()) + 1
_r3_D = _r3_Xtr.shape[1]
print(f"[probe] train {len(_r3_tr_rows)} clips / {_r3_C} speakers "
      f"({len(_r3_tr_rows)/_r3_C:.1f} per speaker) | D={_r3_D}")

# Standardise with vox2 statistics only.
_r3_fit = _r3_read(train_fp, _r3_fit_rows).to(_r3_dev)
_r3_mu, _r3_sd = _r3_fit.mean(0), _r3_fit.std(0).clamp(min=1e-4)
del _r3_fit; torch.cuda.empty_cache()

_r3_Xev = ((_r3_read(test_fp, _r3_rows).to(_r3_dev) - _r3_mu) / _r3_sd)


class _R3Head(nn.Module):
    """Linear or 1-hidden-layer MLP -> L2-normalised embedding + cosine classifier
    (AAMSoftmax with m=0; the margin is irrelevant for measuring extractability)."""
    def __init__(self, D, C, embed, hidden=None):
        super().__init__()
        self.body = nn.Linear(D, embed) if hidden is None else nn.Sequential(
            nn.Linear(D, hidden), nn.BatchNorm1d(hidden), nn.ReLU(), nn.Linear(hidden, embed))
        self.W = nn.Parameter(torch.empty(C, embed)); nn.init.xavier_normal_(self.W)

    def embed(self, x):
        return self.body(x)

    def forward(self, x, y):
        cos = F.linear(F.normalize(self.embed(x)), F.normalize(self.W))
        return F.cross_entropy(cos * PROBE3_SCALE, y)


def _r3_train_probe(hidden, tag):
    torch.manual_seed(PROBE3_SEED)
    net = _R3Head(_r3_D, _r3_C, PROBE3_EMBED, hidden).to(_r3_dev)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=PROBE3_EPOCHS)
    n = len(_r3_tr_rows); rng = np.random.default_rng(PROBE3_SEED)
    t0 = time.time()
    for ep in range(PROBE3_EPOCHS):
        net.train(); perm = rng.permutation(n); tot = 0.0; hit = 0; seen = 0
        for s in range(0, n - PROBE3_BATCH + 1, PROBE3_BATCH):
            idx = perm[s:s + PROBE3_BATCH]
            xb = ((_r3_Xtr[idx].to(_r3_dev).float() - _r3_mu) / _r3_sd)
            yb = _r3_ytr[idx].to(_r3_dev)
            loss = net(xb, yb)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            with torch.no_grad():
                cos = F.linear(F.normalize(net.embed(xb)), F.normalize(net.W))
                hit += int((cos.argmax(1) == yb).sum()); seen += len(idx)
            tot += float(loss) * len(idx)
        sch.step()
        if ep % 5 == 4 or ep == PROBE3_EPOCHS - 1:
            print(f"  [{tag} e{ep:02d}] loss={tot/seen:.4f} train_acc={hit/seen:.4f} "
                  f"({time.time()-t0:.0f}s)", flush=True)
    net.eval()
    with torch.no_grad():
        emb = torch.cat([net.embed(_r3_Xev[i:i + 2048]) for i in range(0, _r3_N, 2048)])
    return _r3_eval(emb.float(), "cos")


print(f"\n{'model':>16s} {'variant':>9s} {'dist':>4s} {'dim':>6s} | {'EER':>7s} "
      f"{'R@1':>7s} {'R@5':>7s} {'mAP':>7s} | {'sec':>5s}")
print("-" * 82)
_t0 = time.time(); _m = _r3_eval(_r3_Xev, "cos")
_r3_row("no-probe (z)", "identity", "cos", _r3_D, _m, _t0)
for _hid, _tag in ((None, "linear"), (512, "mlp512")):
    print()
    _t0 = time.time(); _m = _r3_train_probe(_hid, _tag)
    _r3_row(_tag, "trained", "cos", PROBE3_EMBED, _m, _t0)
print("-" * 82)
print("`no-probe (z)` is the untrained floor: standardised features, cosine, no learning.")
print("The trained rows are the UPPER BOUND on what FiLM could extract from these")
print("fingerprints. Compare against ECAPA's own 0.1328 (no-FiLM) on this eval set:")
print("if the probe lands near chance, the ~1% FiLM delta was regularisation, not signal.")


# ==============================================================================
# Experiment 5 — is the fingerprint complementary to the audio?
# Was: ecapa_film_snn.ipynb cell 15   |   needs: cells 1, 2, 3, 4, and Experiment 4 above   |   runtime: ~5 min
# ==============================================================================

# ══════════════════════════════════════════════════════════════════════════════
#  TEMPORARY DIAGNOSTIC #4 — is the fingerprint COMPLEMENTARY to the audio?
#  Delete once answered. Self-contained; every name is PROBE4_*/_r4*.
#
#  Diagnostic #3 measured how STRONG the fingerprint is on its own (EER 0.345 vs
#  ECAPA's 0.133). That does not answer whether it knows anything the audio does
#  NOT. A weak-but-orthogonal side channel can still improve a strong model; a
#  weak-and-redundant one cannot. This cell decides that, with no retraining of
#  ECAPA: it scores the same vox1 pairs with the saved ECAPA checkpoint and with
#  the fingerprint probe, then fuses the two score matrices.
#
#    fused = cos_ecapa + w * cos_probe,  swept over w
#
#  DELIBERATELY GENEROUS: w is swept on the evaluation set itself, so the best
#  fused row is an optimistic, tuned-on-test number. That is the point — if even
#  the best possible weighting cannot beat w=0 (ECAPA alone), the answer is a
#  clean NO and the direction is dead. If some w does help, the effect is real
#  but would still need honest validation on a held-out split before being claimed.
#
#  PREREQUISITES — run these cells first, in order, then this one:
#    1 env check | 2 CONFIG | 3 fingerprint cache | 4 model definitions |
#    14 diagnostic #3 (supplies the probe data + the shared eval protocol)
#  SKIP the decode/bank/train cells (7-11). This cell decodes ONLY the 5000
#  evaluation clips it needs (~3 min), so the ~90 min corpus decode is not required.
# ══════════════════════════════════════════════════════════════════════════════
import os, glob, subprocess, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from concurrent.futures import ThreadPoolExecutor

PROBE4_CKPT    = os.path.join(CKPT_DIR, "best_ecapa_C1024_nofilm.pt")
PROBE4_WEIGHTS = (0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0)
PROBE4_BATCH   = 64

for _need in ("_r3_rows", "_r3_excl", "_r3_same", "_r3_valid", "_r3_Xev",
              "_r3_Xtr", "_r3_ytr", "_r3_mu", "_r3_sd", "_R3Head"):
    assert _need in dir(), f"run diagnostic #3 (cell 14) first — `{_need}` is undefined"
assert "ECAPA_TDNN" in dir(), "run the model-definition cell (cell 4) first"
assert os.path.exists(PROBE4_CKPT), (
    f"checkpoint not found: {PROBE4_CKPT}\n"
    f"    available in {CKPT_DIR}: {sorted(os.listdir(CKPT_DIR))}\n"
    f"    set PROBE4_CKPT to the no-FiLM best checkpoint (re-upload it if the "
    f"Kaggle session that produced it has ended).")

_r4_N = len(_r3_rows)

# ── 1. Resolve + decode ONLY the 5000 evaluation clips ────────────────────────
def _r4_person_index(pattern, dev_nn_style):
    index = {}
    for root in sorted(glob.glob(pattern)):
        bases = sorted(glob.glob(os.path.join(root, "dev_*"))) if dev_nn_style else [root]
        for base in bases:
            try:
                for p in os.listdir(base):
                    index.setdefault(p, base)
            except OSError:
                pass
    return index

_r4_idx = _r4_person_index(TEST_GLOB, dev_nn_style=True)
_r4_paths = []
for _i in _r3_rows:
    _p, _s, _f = (test_fp.person_ids[_i], test_fp.session_ids[_i], test_fp.file_names[_i])
    _b = _r4_idx.get(_p)
    _r4_paths.append(None if _b is None else os.path.join(_b, _p, _s, _f))
assert all(p is not None for p in _r4_paths), "some eval speakers have no audio directory"

_r4_cap = int(CLIP_SEC * SR)

def _r4_decode(path):
    """First CLIP_SEC of one clip as int16, or None. Same ffmpeg invocation the
    notebook's own decode cache uses (-t stops the decode early)."""
    try:
        pr = subprocess.run(
            ["ffmpeg", "-nostdin", "-loglevel", "error", "-i", path,
             "-t", f"{CLIP_SEC:.3f}", "-ac", "1", "-ar", str(SR),
             "-f", "f32le", "-acodec", "pcm_f32le", "-"], capture_output=True)
        if pr.returncode != 0:
            return None
        y = np.frombuffer(pr.stdout, dtype="<f4").astype(np.float32)[:_r4_cap]
        if y.size == 0:
            return None
        if y.size < _r4_cap:                       # wrap-pad short clips, as WaveBank does
            y = np.pad(y, (0, _r4_cap - y.size), mode="wrap")
        return np.clip(y * 32768.0, -32768, 32767).astype(np.int16)
    except Exception:
        return None

print(f"[fuse] decoding {_r4_N} eval clips (first {CLIP_SEC}s only) ...", flush=True)
_t0 = time.time()
_r4_wav = np.zeros((_r4_N, _r4_cap), dtype=np.int16)
_r4_ok = np.zeros(_r4_N, dtype=bool)
with ThreadPoolExecutor(max_workers=(os.cpu_count() or 2) * 3) as _pool:
    for _k, _a in enumerate(_pool.map(_r4_decode, _r4_paths)):
        if _a is not None:
            _r4_wav[_k] = _a; _r4_ok[_k] = True
print(f"[fuse] decoded {int(_r4_ok.sum())}/{_r4_N} in {time.time()-_t0:.0f}s")
assert _r4_ok.mean() > 0.98, "too many decode failures to trust the comparison"

# ── 2. ECAPA embeddings from the saved checkpoint ─────────────────────────────
_r4_ck = torch.load(PROBE4_CKPT, map_location=device)
print(f"[fuse] checkpoint tag={_r4_ck.get('tag')} epoch={_r4_ck.get('epoch')} "
      f"metrics={_r4_ck.get('metrics')}")
_r4_net = ECAPA_TDNN(C, use_film=False).to(device)
_r4_net.load_state_dict(_r4_ck["model"])
_r4_net.eval()

with torch.no_grad():
    _r4_e = []
    for _s in range(0, _r4_N, PROBE4_BATCH):
        _x = torch.from_numpy(
            _r4_wav[_s:_s + PROBE4_BATCH].astype(np.float32) / 32768.0).to(device)
        with torch.autocast("cuda", dtype=torch.float16):
            _r4_e.append(_r4_net(_x).float())
    _r4_emb_audio = F.normalize(torch.cat(_r4_e), dim=1)
del _r4_net, _r4_e, _r4_ck
torch.cuda.empty_cache()

# ── 3. Fingerprint-probe embeddings (linear head — it transferred best in #3) ──
def _r4_fit_probe(hidden=None, epochs=PROBE3_EPOCHS):
    torch.manual_seed(PROBE3_SEED)
    net = _R3Head(_r3_Xtr.shape[1], int(_r3_ytr.max()) + 1, PROBE3_EMBED, hidden).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    n = _r3_Xtr.shape[0]; rng = np.random.default_rng(PROBE3_SEED)
    for _ in range(epochs):
        net.train()
        perm = rng.permutation(n)
        for s in range(0, n - PROBE3_BATCH + 1, PROBE3_BATCH):
            idx = perm[s:s + PROBE3_BATCH]
            xb = (_r3_Xtr[idx].to(device).float() - _r3_mu) / _r3_sd
            loss = net(xb, _r3_ytr[idx].to(device))
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        sch.step()
    net.eval()
    with torch.no_grad():
        emb = torch.cat([net.embed(_r3_Xev[i:i + 2048]) for i in range(0, _r4_N, 2048)])
    return F.normalize(emb.float(), dim=1)

print("[fuse] training the fingerprint probe ...", flush=True)
_t0 = time.time()
_r4_emb_fp = _r4_fit_probe()
print(f"[fuse] probe trained in {time.time()-_t0:.0f}s")

# ── 4. Score matrices, redundancy, fusion sweep ───────────────────────────────
_r4_S_audio = _r4_emb_audio @ _r4_emb_audio.t()
_r4_S_fp    = _r4_emb_fp    @ _r4_emb_fp.t()

_va = _r4_S_audio[_r3_valid]; _vf = _r4_S_fp[_r3_valid]
_r4_corr = float(((_va - _va.mean()) @ (_vf - _vf.mean())) /
                 ((_va - _va.mean()).norm() * (_vf - _vf.mean()).norm()).clamp(min=1e-12))
print(f"[fuse] correlation between the two systems' pair scores: {_r4_corr:+.4f}")
print("       (near 0 = they judge pairs differently -> room to help each other;")
print("        near 1 = they are measuring the same thing -> nothing to add)")
del _va, _vf


def _r4_eval_scores(S, block=512):
    ranks = torch.arange(1, _r4_N + 1, device=device, dtype=torch.float32).view(1, -1)
    r1 = r5 = 0; ap_sum = 0.0; n_ok = 0; s_parts, y_parts = [], []
    for s in range(0, _r4_N, block):
        sc = S[s:s + block].masked_fill(_r3_excl[s:s + block], -float("inf"))
        sm, vl = _r3_same[s:s + block], _r3_valid[s:s + block]
        order = torch.argsort(sc, dim=1, descending=True)
        sm_s = torch.gather(sm, 1, order).float()
        r1 += sm_s[:, 0].sum().item()
        r5 += (sm_s[:, :5].sum(dim=1) > 0).sum().item()
        rel = sm.sum(dim=1); ok = rel > 0
        ap = ((torch.cumsum(sm_s, dim=1) / ranks) * sm_s).sum(dim=1) / rel.clamp(min=1)
        ap_sum += float(ap[ok].sum()); n_ok += int(ok.sum())
        s_parts.append(sc[vl]); y_parts.append(sm[vl])
    sc_all = torch.cat(s_parts); y_all = torch.cat(y_parts).float()
    o = torch.argsort(sc_all, descending=True); y = y_all[o]
    tp = torch.cumsum(y, 0); fp = torch.cumsum(1.0 - y, 0)
    frr = 1.0 - tp / tp[-1].clamp(min=1); far = fp / fp[-1].clamp(min=1)
    k = int(torch.argmin((frr - far).abs()))
    out = dict(eer=float((frr[k] + far[k]) / 2), rank1=r1 / max(n_ok, 1),
               rank5=r5 / max(n_ok, 1), mAP=ap_sum / max(n_ok, 1))
    del sc_all, y_all, o, y, tp, fp, frr, far
    torch.cuda.empty_cache()
    return out


print(f"\n{'system':>22s} | {'EER':>7s} {'R@1':>7s} {'R@5':>7s} {'mAP':>7s}")
print("-" * 60)
_m = _r4_eval_scores(_r4_S_fp)
print(f"{'fingerprint alone':>22s} | {_m['eer']:>7.4f} {_m['rank1']:>7.4f} "
      f"{_m['rank5']:>7.4f} {_m['mAP']:>7.4f}")
print("-" * 60)
_r4_base = None
for _w in PROBE4_WEIGHTS:
    _m = _r4_eval_scores(_r4_S_audio + _w * _r4_S_fp)
    if _w == 0.0:
        _r4_base = _m["eer"]
        _tag = "ECAPA alone (w=0.00)"
    else:
        _d = _r4_base - _m["eer"]
        _tag = f"+ fingerprint w={_w:<5.2f}"
    _extra = "" if _w == 0.0 else f"   {'better' if _d > 0 else 'worse '} by {abs(_d):.4f}"
    print(f"{_tag:>22s} | {_m['eer']:>7.4f} {_m['rank1']:>7.4f} {_m['rank5']:>7.4f} "
          f"{_m['mAP']:>7.4f}{_extra}")
print("-" * 60)
print(f"Reference: this ECAPA scored EER 0.1328 on the full 22496-clip gallery; the")
print(f"w=0.00 row above is the same model on this {_r4_N}-clip subsample and is THE")
print("baseline to compare against — every other row is measured on identical pairs.")
print("If no w beats w=0.00, the fingerprint adds nothing the audio did not already")
print("have, and that conclusion is solid because w was tuned on the test set itself.")

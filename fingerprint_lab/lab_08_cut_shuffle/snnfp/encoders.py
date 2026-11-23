"""encoders.py — audio -> input current for the two network families.

Both encoders split into a variant-independent FEATURE step (slow: decode + gammatone
filterbank, ~0.2 s per 5 s clip) and a cheap CURRENT step (gains + noise). Features can be
cached once per clip and reused by every variant of the family.

gamma   (family A, "old tonotopic"): src/utils/spike_encoding.compute_spike_input_current
        64 ERB gammatone channels -> one global 99th-percentile scale, clip to +-1 ->
        E = log1p|x| (sustained), dE = rectified dE/dt (onset), phase = max(-x, 0),
        all at 16 kHz, then block-averaged to 1 ms. Neuron layout band-major:
        n = n_types * channel + type, types ordered (sust, onset[, phase]).
        Noise: 0.01 N(0,1) per 16 kHz sample in the original = 0.0025 N(0,1) at 1 ms
        after the block mean (same distribution, drawn at 1 ms here).

zca20   (family B): cochleagram_zca20/zca20_core.py, generalised to any clip length.
        64 gammatone channels -> 25 ms / 10 ms frame power -> pool to 20 bands -> dB minus
        the clip's 99th percentile -> ZCA across bands (training-clip statistics) ->
        ON/OFF (|z| = 3 -> drive 1) -> 1 ms -> per channel a sustained and an onset neuron.
        Layout band-major with 4 types: (sust ON, onset ON, sust OFF, onset OFF).
        Calibration (ZCA + rate-matched sust/onset gains) is done on 2 s crops exactly as in
        zca20_core.calibrate, then applied to clips of any length.
"""
import numpy as np
from gammatone.filters import centre_freqs, make_erb_filters, erb_filterbank

SR = 16000
DEC = 16                      # 16 kHz -> 1 ms
N_CH = 64
F_MIN = 50.0
_ERB = make_erb_filters(SR, centre_freqs(SR, N_CH, F_MIN))
NOISE_1MS = 0.01 / np.sqrt(DEC)

GAMMA_TYPES = ("sust", "onset", "phase")


def filterbank(sig):
    """(64, N) gammatone outputs, low -> high."""
    return erb_filterbank(np.asarray(sig, dtype=np.float64), _ERB)[::-1]

# ═══════════════════════════════════════════════════════════════════════════════
# Family A: gammatone sustained / onset / phase
# ═══════════════════════════════════════════════════════════════════════════════

def gamma_features(sig, fb=None, types=GAMMA_TYPES):
    """-> (3, 64, T) float32 block means at 1 ms of (E, dE, phase); a type not in `types`
    is left at zero (skips its cost)."""
    fb = filterbank(sig) if fb is None else fb
    scale = np.percentile(np.abs(fb), 99.0)
    x = np.clip(fb / (scale + 1e-6), -1.0, 1.0)
    T = fb.shape[1] // DEC
    out = np.zeros((3, N_CH, T), dtype=np.float32)
    E = np.log1p(np.abs(x))
    if "sust" in types:
        out[0] = E[:, :T * DEC].reshape(N_CH, T, DEC).mean(axis=2)
    if "onset" in types:
        dE = np.diff(E, axis=1, prepend=E[:, :1])
        dE[dE < 0] = 0
        out[1] = dE[:, :T * DEC].reshape(N_CH, T, DEC).mean(axis=2)
    if "phase" in types:
        out[2] = np.maximum(-x[:, :T * DEC], 0).reshape(N_CH, T, DEC).mean(axis=2)
    return out


def gamma_current(feat, gains, rng):
    """feat (3, 64, T) -> current (64 * n_types, T); gains = dict over GAMMA_TYPES in order
    (a type with no gain key is not part of the layout)."""
    types = [t for t in GAMMA_TYPES if t in gains]
    T = feat.shape[2]
    I = np.empty((N_CH, len(types), T), dtype=np.float32)
    for k, t in enumerate(types):
        I[:, k] = gains[t] * feat[GAMMA_TYPES.index(t)]
    I = I.reshape(N_CH * len(types), T)
    I += NOISE_1MS * rng.standard_normal(I.shape, dtype=np.float32)
    return I

# ═══════════════════════════════════════════════════════════════════════════════
# Family B: cochleagram_zca20
# ═══════════════════════════════════════════════════════════════════════════════

WIN, HOP = 400, 160
N_POOL = 20
_POOL = np.array_split(np.arange(N_CH), N_POOL)
ZCA_EPS = 1e-3
Z_CLIP = 3.0
CAL_MS = 2000                 # calibration crops, as zca20_core


def _frame_power(fb):
    n_frames = 1 + fb.shape[1] // HOP
    pad = WIN // 2
    x = np.pad(fb, ((0, 0), (pad, pad)))
    idx = np.arange(WIN)[None, :] + HOP * np.arange(n_frames)[:, None]
    return (x[:, idx] ** 2).mean(axis=-1)


def coch20_dbn(fb):
    P = _frame_power(fb)
    db = 10.0 * np.log10(np.stack([P[g].mean(axis=0) for g in _POOL]) + 1e-10)
    return db - np.percentile(db, 99.0)


def _upsample(Fm, T):
    n_frames = Fm.shape[1]
    pos = np.arange(T) * (SR / 1000) / HOP
    i0 = np.floor(pos).astype(np.int64)
    i1 = np.minimum(i0 + 1, n_frames - 1)
    fr = (pos - i0).astype(np.float32)
    return Fm[:, i0] * (1.0 - fr) + Fm[:, i1] * fr


def _onoff(z):
    on = np.clip(z / Z_CLIP, 0.0, 1.0)
    off = np.clip(-z / Z_CLIP, 0.0, 1.0)
    return np.stack([on, off], axis=1).reshape(2 * z.shape[0], -1)


def onset_of(D):
    dD = np.diff(D, axis=-1, prepend=D[..., :1])
    dD[dD < 0] = 0
    return dD


def zca_features(sig, cal, fb=None):
    """-> (40, T) float32 ON/OFF drive at 1 ms."""
    fb = filterbank(sig) if fb is None else fb
    T = fb.shape[1] // DEC
    z = cal["W"] @ (coch20_dbn(fb) - cal["mu"][:, None])
    return _upsample(_onoff(z), T).astype(np.float32)


def zca_current(D, gains, rng):
    I = np.empty((2 * D.shape[0], D.shape[1]), dtype=np.float32)
    I[0::2] = gains["sust"] * D
    I[1::2] = gains["onset"] * onset_of(D)
    I += NOISE_1MS * rng.standard_normal(I.shape, dtype=np.float32)
    return I


def _lif_rates(drive, gains, rng):
    """Mean rate (Hz) of the Round 1 input LIF for each gain in `gains` (vectorised)."""
    from .network import DEFAULTS as D0
    G, (Mn, T) = len(gains), drive.shape
    g = np.asarray(gains)[:, None]
    v = np.zeros((G, Mn)); a = np.zeros((G, Mn))
    last = np.full((G, Mn), -10 ** 9); cnt = np.zeros((G, Mn))
    for t in range(T):
        I = g * drive[None, :, t] + NOISE_1MS * rng.standard_normal((G, Mn))
        v = v + (-v - a) / D0["tau_m"] + I / D0["tau_current"]
        a = a - a / D0["tau_a"]
        s = (v > D0["v_th_in"]) & ((t - last) >= D0["refrac"])
        v[s] = 0.0; a[s] += D0["beta"]; last[s] = t; cnt[s] += 1
    return cnt.mean(axis=1) * 1000.0 / T


def _calibrate_gain(drive, target_hz, seed):
    rng = np.random.default_rng(seed)
    g1 = np.geomspace(1e-3, 1e3, 19)
    r1 = np.maximum.accumulate(_lif_rates(drive, g1, rng))
    k = int(np.searchsorted(r1, target_hz))
    if k == 0 or k >= len(g1):
        return float(g1[min(k, len(g1) - 1)])
    g2 = np.geomspace(g1[k - 1], g1[k], 17)
    r2 = np.maximum.accumulate(_lif_rates(drive, g2, rng))
    return float(np.exp(np.interp(target_hz, r2, np.log(g2))))


def calibrate_zca(sigs, seed=0, log=print):
    """zca20_core.calibrate on 2 s crops: ZCA stats + gains that make the sust / onset neurons
    fire at the Round 1 gammatone encoder's sust / onset rates on the same clips."""
    n = SR * CAL_MS // 1000
    sigs = [s[:n] for s in sigs if len(s) >= n]
    assert sigs, "no calibration clip is 2 s long"
    rng = np.random.default_rng(seed)
    fbs = [filterbank(s) for s in sigs]
    from .network import Network, make_params
    # Round 1 target rates: input layer of the Round 1 network on gamma (sust .3, onset 2.25)
    g_r1 = dict(sust=0.3, onset=2.25, phase=0.45)
    net = Network(make_params(n_epochs=1))
    hz = np.stack([net.run(gamma_current(gamma_features(None, fb), g_r1, rng), 0)["in_counts"]
                   for fb in fbs]) * 1000.0 / (CAL_MS)
    target = {t: float(hz[:, k::3].mean()) for k, t in enumerate(GAMMA_TYPES)}
    raws = [coch20_dbn(fb) for fb in fbs]
    allf = np.concatenate(raws, axis=1)
    mu = allf.mean(axis=1)
    lam, U = np.linalg.eigh(np.cov(allf))
    W = (U / np.sqrt(np.maximum(lam, 0.0) + ZCA_EPS * lam.mean())) @ U.T
    W /= (W @ (allf - mu[:, None])).std(axis=1)[:, None]
    T = n // DEC
    D = np.concatenate([_upsample(_onoff(W @ (r - mu[:, None])), T).astype(np.float32)
                        for r in raws], axis=0)
    gs = _calibrate_gain(D, target["sust"], seed)
    go = _calibrate_gain(onset_of(D), target["onset"], seed + 1)
    log(f"[zca cal] {len(sigs)} clips | target Hz sust {target['sust']:.2f} onset "
        f"{target['onset']:.2f} | gains sust {gs:.4f} onset {go:.4f}")
    return dict(mu=mu, W=W, gains=dict(sust=gs, onset=go), target_hz=target)

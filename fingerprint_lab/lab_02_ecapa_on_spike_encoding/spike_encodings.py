"""spike_encodings.py — input-layer spikes of each candidate encoding (no STDP, no hidden layer).

lif_counts: the lab_02 network's input layer (adaptive LIF, network.DEFAULTS) on a current I,
            numba-compiled, same update order and float64 arithmetic as the lab_02 kernel ->
            spike counts per bin (bit-identical, test_encodings.py).
pack4 / unpack4: 10 ms counts clipped to 0..15, two neurons per byte (neuron 2j low nibble).

Encodings (DESIGN.md), 80 neurons each, rows in neuron order, band / channel major:
  zca20_4t    the SNN's input (B_hz20_in20): 20 zca bands x (sust ON, onset ON, sust OFF, onset OFF),
              current = encoders.zca_current with the shipped gains (bit-identical to lab_02)
  zca40_sust  40 zca bands x (sust ON, sust OFF)
  zca40_on    40 zca bands x (sust ON, onset ON)
  gamma40     40 ERB channels x (sustained log-energy, onset) (family A features, 40 channels)
  mel80_rate  80 log-mel bands, dB rel. the clip's 99th percentile, floored at -60 dB -> 0..1
  delta40     40 ERB channels x (up, down), send-on-delta on the 1 ms log-energy (no LIF)
Every LIF current = gain[type] x drive + encoders.NOISE_1MS N(0, 1) (rng default_rng(seed)).
cal = dict(zca20=dict(mu, W, gains), zca40=dict(mu, W), gains={name: {type: g}}, delta40 {step}).
"""
import numpy as np
from gammatone.filters import centre_freqs, erb_filterbank, make_erb_filters
from numba import njit

from snnfp import encoders as E

ENCODINGS = ("zca20_4t", "zca40_sust", "zca40_on", "gamma40", "mel80_rate", "delta40")
ROW_TYPES = {"zca20_4t": ("sust", "onset") * 40, "zca40_sust": ("sust",) * 80,
             "zca40_on": ("sust", "onset") * 40, "gamma40": ("sust", "onset") * 40,
             "mel80_rate": ("sust",) * 80}
_POOL40 = np.array_split(np.arange(E.N_CH), 40)
_ERB40 = make_erb_filters(E.SR, centre_freqs(E.SR, 40, E.F_MIN))
MEL_FLOOR_DB = -60.0
MQ, M0 = 0.15, -14.0                        # = lab_02_ceiling features.py
_MEL = {}

# = lab_02 snnfp/network.DEFAULTS, input layer
TAU_M, TAU_A, TAU_CURRENT, BETA, V_TH_IN, REFRAC = 40.0, 100.0, 1.0, 1.0, 1.0, 2


@njit(cache=True)
def _lif(I, bin_ms, dm, da, kc, beta, vth, refrac):
    N, T = I.shape
    out = np.zeros((N, (T + bin_ms - 1) // bin_ms), np.uint16)
    for i in range(N):
        v, a, last = 0.0, 0.0, -10 ** 9
        for t in range(T):
            v = v + dm * (-v - a) + kc * I[i, t]
            a -= da * a
            if v > vth and t - last >= refrac:
                v = 0.0
                a += beta
                last = t
                out[i, t // bin_ms] += 1
    return out


def lif_counts(I, bin_ms=10):
    """I: (N, T) float32 current at 1 ms (noise already in it) -> (N, ceil(T / bin_ms)) uint16."""
    return _lif(np.ascontiguousarray(I, np.float32), bin_ms, 1.0 / TAU_M, 1.0 / TAU_A, 1.0 / TAU_CURRENT,
                BETA, V_TH_IN, REFRAC)


def pack4(c):
    """(F, 80) counts -> (F, 40) uint8, clipped to 15."""
    c = np.minimum(np.asarray(c), 15).astype(np.uint8)
    return c[:, 0::2] | (c[:, 1::2] << 4)


def unpack4(p):
    """(F, 40) uint8 -> (F, 80) uint8."""
    out = np.empty((p.shape[0], 2 * p.shape[1]), np.uint8)
    out[:, 0::2], out[:, 1::2] = p & 15, p >> 4
    return out


# ── zca with 40 bands ──

def coch40_dbn(fb):
    """(40, frames) dB of the 64-channel frame power pooled to 40 bands, minus the clip's 99th pct."""
    P = E._frame_power(fb)
    db = 10.0 * np.log10(np.stack([P[g].mean(axis=0) for g in _POOL40]) + 1e-10)
    return db - np.percentile(db, 99.0)


def fit_zca40(sigs):
    """ZCA of coch40_dbn on 2 s crops, as encoders.calibrate_zca (no gains) -> dict(mu, W)."""
    n = E.SR * E.CAL_MS // 1000
    raws = [coch40_dbn(E.filterbank(s[:n])) for s in sigs if len(s) >= n]
    assert raws, "no calibration clip is 2 s long"
    allf = np.concatenate(raws, axis=1)
    mu = allf.mean(axis=1)
    lam, U = np.linalg.eigh(np.cov(allf))
    W = (U / np.sqrt(np.maximum(lam, 0.0) + E.ZCA_EPS * lam.mean())) @ U.T
    W /= (W @ (allf - mu[:, None])).std(axis=1)[:, None]
    return dict(mu=mu, W=W)


# ── gammatone, 40 channels (family A features) ──

def gamma40(sig):
    """(40, T) sustained log-energy and (40, T) onset at 1 ms, as encoders.gamma_features."""
    fb = erb_filterbank(np.asarray(sig, np.float64), _ERB40)[::-1]
    x = np.clip(fb / (np.percentile(np.abs(fb), 99.0) + 1e-6), -1.0, 1.0)
    T = fb.shape[1] // E.DEC
    En = np.log1p(np.abs(x))
    dE = np.diff(En, axis=1, prepend=En[:, :1])
    dE[dE < 0] = 0
    bm = lambda a: a[:, :T * E.DEC].reshape(40, T, E.DEC).mean(axis=2).astype(np.float32)  # noqa: E731
    return bm(En), bm(dE)


# ── log-mel ──

def logmel(sig):
    """(F, 80) natural-log mel, = lab_02_ceiling features.logmel (ECAPA front-end, no mean norm)."""
    import torch
    import torchaudio
    if "fb" not in _MEL:
        torch.set_num_threads(1)
        _MEL["fb"] = torchaudio.transforms.MelSpectrogram(
            sample_rate=16000, n_fft=512, win_length=400, hop_length=160, f_min=20, f_max=7600,
            window_fn=torch.hamming_window, n_mels=80)
    x = torch.from_numpy(sig.astype(np.float32))[None]
    x = torch.cat([x[:, :1], x[:, 1:] - 0.97 * x[:, :-1]], 1)
    with torch.no_grad():
        m = _MEL["fb"](x)[0] + 1e-6
    return m.log().T.numpy()


def mel80(sig):
    """(F, 80) uint8 quantised log-mel (logmel = q * MQ + M0), the mel80 reference input."""
    return np.clip(np.rint((logmel(sig) - M0) / MQ), 0, 255).astype(np.uint8)


# ── drives and spikes ──

def _interleave(a, b):
    out = np.empty((a.shape[0] + b.shape[0], a.shape[1]), np.float32)
    out[0::2], out[1::2] = a, b
    return out


def drives(sig, cal, fb=None):
    """{name: (80, T) float32 noiseless 1 ms drive}; delta40: the (40, T) log-energy it codes."""
    fb = E.filterbank(sig) if fb is None else fb
    T = fb.shape[1] // E.DEC
    out = {}
    D20 = E.zca_features(sig, cal["zca20"], fb=fb)                    # (40, T) ON/OFF, band-major
    out["zca20_4t"] = _interleave(D20, E.onset_of(D20))
    z40 = cal["zca40"]["W"] @ (coch40_dbn(fb) - cal["zca40"]["mu"][:, None])
    out["zca40_sust"] = E._upsample(E._onoff(z40), T).astype(np.float32)
    on = E._upsample(np.clip(z40 / E.Z_CLIP, 0.0, 1.0), T).astype(np.float32)
    out["zca40_on"] = _interleave(on, E.onset_of(on))
    sust, ons = gamma40(sig)
    out["gamma40"] = _interleave(sust[:, :T], ons[:, :T])
    db = logmel(sig).T * (10.0 / np.log(10.0))
    db = np.clip((db - np.percentile(db, 99.0) - MEL_FLOOR_DB) / -MEL_FLOOR_DB, 0.0, 1.0)
    out["mel80_rate"] = E._upsample(db, T).astype(np.float32)
    out["delta40"] = sust[:, :T]
    return out


@njit(cache=True)
def _delta(x, step, bin_ms):
    C, T = x.shape
    out = np.zeros((2 * C, (T + bin_ms - 1) // bin_ms), np.uint16)
    for c in range(C):
        ref = np.float64(x[c, 0])
        for t in range(T):
            d = np.float64(x[c, t]) - ref
            up = np.floor(max(d, 0.0) / step)
            dn = np.floor(max(-d, 0.0) / step)
            ref += (up - dn) * step
            out[2 * c, t // bin_ms] += np.uint16(up)
            out[2 * c + 1, t // bin_ms] += np.uint16(dn)
    return out


def delta_counts(x, step, bin_ms=10):
    """Send-on-delta: (C, T) signal -> (2C, ceil(T / bin_ms)) uint16, rows (up_c, down_c).
    A neuron spikes each time x moves one step above / below its reference; the reference moves
    one step per spike (several spikes in one ms when x jumps several steps). numba-compiled."""
    return _delta(np.ascontiguousarray(x, np.float32), float(step), bin_ms)


def current(name, D, gains, rng):
    """LIF current of one encoding: gain per row type x drive + the SNN's 1 ms input noise."""
    I = np.empty_like(D)
    types = np.array(ROW_TYPES[name])
    for t in set(ROW_TYPES[name]):
        I[types == t] = gains[t] * D[types == t]
    I += E.NOISE_1MS * rng.standard_normal(I.shape, dtype=np.float32)
    return I


def spikes(sig, cal, seed, fb=None, names=ENCODINGS):
    """{name: (80, ceil(T / 10)) uint16 spike counts per 10 ms}."""
    d = drives(sig, cal, fb)
    out = {}
    for name in names:
        if name == "delta40":
            out[name] = delta_counts(d[name], cal["gains"]["delta40"]["step"])
            continue
        gains = cal["zca20"]["gains"] if name == "zca20_4t" else cal["gains"][name]
        out[name] = lif_counts(current(name, d[name], gains, np.random.default_rng(seed)), 10)
    return out

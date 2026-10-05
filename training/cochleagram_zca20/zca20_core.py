"""zca20_core.py — the `cochleagram_zca20` input encoding, standalone, with spike times kept.

Extracted from `../fingerprint_arch_search/encode_spikes.ipynb` (enc_core.py), Round 5 winner.
Same math, same constants, same calibration; only the parts this variant needs are kept, and
the input layer records *when* each neuron fires instead of only how often.

Pipeline (one 2 s clip):
    64 ERB gammatone filters -> 25 ms / 10 ms frame energy -> pool into 20 neighbouring bands
    -> log (dB), minus the clip's 99th percentile -> ZCA across the 20 bands (training-clip stats)
    -> ON/OFF split (|z| = 3 -> drive 1) -> 40 channels, upsampled to 1 ms
    -> per channel: sustained neuron (drive) + onset neuron (positive change) = 80 neurons
    -> adaptive LIF input layer (Round 1: tau_m 40 ms, tau_a 100 ms, beta 1, v_th 1, 2 ms refrac)

Neuron layout (as in enc_core): channel-major [sust, onset] per channel, channels
[band0 ON, band0 OFF, band1 ON, ...]. So neuron n -> channel n // 2, type n % 2,
band (n // 2) // 2, polarity (n // 2) % 2.

Exactness: `encode_clip(..., match_sweep=True)` burns the noise the sweep drew for the 11
variants encoded before this one, so with the same split + calibration the spike counts equal
`enc_out/spikes_vox1_2s.npz["cochleagram_zca20__counts"]`.
"""
import shutil
import subprocess
import zlib

import numpy as np
from gammatone.filters import centre_freqs, make_erb_filters, erb_filterbank

# ═══════════════════════════════════════════════════════════════════════════════
# Constants (verbatim from enc_core.py)
# ═══════════════════════════════════════════════════════════════════════════════

SR      = 16000
SIM_SR  = 1000                  # 1 ms simulation step
DEC     = SR // SIM_SR
CLIP_MS = 2000
N_SAMP  = SR * CLIP_MS // 1000
T_SIM   = CLIP_MS * SIM_SR // 1000

TAU_M     = 40.0                # ms
TAU_A     = 100.0               # ms
TAU_CUR   = 1.0                 # ms
BETA      = 1.0
V_TH      = 1.0
REFRAC_MS = 2.0
DT_MS     = 1000.0 / SIM_SR

N_CH   = 64
F_MIN  = 50.0
WIN    = 400                    # 25 ms
HOP    = 160                    # 10 ms
CEPS_Z_CLIP = 3.0               # |z| = 3 -> drive 1

GAMMA_GAINS = dict(sust=0.3, onset=2.25, phase=0.45)
GAMMA_NOISE = 0.01
FRAME_NOISE = GAMMA_NOISE / np.sqrt(DEC)

N_POOL  = 20                    # pooled bands -> 80 neurons
_POOL   = np.array_split(np.arange(N_CH), N_POOL)   # neighbouring gammatone channels, 3-4 each
ZCA_EPS = 1e-3
N_NEURONS = 2 * 2 * N_POOL      # bands x ON/OFF x {sust, onset}
TYPES = ("sust", "onset")
GAMMA_TYPES = ("sust", "onset", "phase")

_CF  = centre_freqs(SR, N_CH, F_MIN)
_ERB = make_erb_filters(SR, _CF)
CF_LOW_HIGH = _CF[::-1]                                       # filterbank rows are flipped to low->high
BAND_LO = np.array([CF_LOW_HIGH[g[0]] for g in _POOL])        # lowest filter CF in each pooled band
BAND_HI = np.array([CF_LOW_HIGH[g[-1]] for g in _POOL])
BAND_CF = np.sqrt(BAND_LO * BAND_HI)                          # geometric centre, Hz

_N_FRAMES = 1 + N_SAMP // HOP
_POS = np.arange(T_SIM) * (SR / SIM_SR) / HOP
_I0  = np.floor(_POS).astype(np.int64)
_I1  = np.minimum(_I0 + 1, _N_FRAMES - 1)
_FR  = (_POS - _I0).astype(np.float32)

# Noise the sweep drew per clip before reaching cochleagram_zca20 (enc_core VARIANTS order):
# gamma_phase at 16 kHz, then the 9 earlier frame variants' currents at 1 kHz.
_SWEEP_NOISE_BEFORE = [(N_CH * 3, N_SAMP)] + [(n, T_SIM) for n in
                      (128, 128, 128, 80, 80, 256, 256, 256, 256)]

# ═══════════════════════════════════════════════════════════════════════════════
# Audio and features
# ═══════════════════════════════════════════════════════════════════════════════

def load_clip(path):
    """First CLIP_MS of `path` as mono float32 at SR, or None if shorter / undecodable."""
    proc = subprocess.run(
        [shutil.which("ffmpeg"), "-nostdin", "-loglevel", "error", "-i", path,
         "-t", f"{CLIP_MS / 1000:.3f}", "-ac", "1", "-ar", str(SR), "-f", "f32le",
         "-acodec", "pcm_f32le", "-"],
        capture_output=True)
    if proc.returncode != 0:
        return None
    y = np.frombuffer(proc.stdout, dtype="<f4")
    if len(y) < N_SAMP:
        return None
    return np.ascontiguousarray(y[:N_SAMP], dtype=np.float32)


def filterbank(sig):
    """64 gammatone channels, (64, N) low->high."""
    return erb_filterbank(sig.astype(np.float64), _ERB)[::-1]


def _db(P):
    return 10.0 * np.log10(P + 1e-10)


def _frame_power(fb):
    pad = WIN // 2
    x = np.pad(fb, ((0, 0), (pad, pad)))
    idx = np.arange(WIN)[None, :] + HOP * np.arange(_N_FRAMES)[:, None]
    return (x[:, idx] ** 2).mean(axis=-1)                    # (64, F)


def coch20_dbn(fb):
    """Pooled log cochleagram, (20, F) frames, 0 dB = the clip's 99th percentile."""
    P = _frame_power(fb)
    db = _db(np.stack([P[g].mean(axis=0) for g in _POOL]))
    return db - np.percentile(db, 99.0)


def _upsample(Fm):
    return Fm[:, _I0] * (1.0 - _FR) + Fm[:, _I1] * _FR       # (C, T_SIM)


def _onoff(z):
    on = np.clip(z / CEPS_Z_CLIP, 0.0, 1.0)
    off = np.clip(-z / CEPS_Z_CLIP, 0.0, 1.0)
    return np.stack([on, off], axis=1).reshape(2 * z.shape[0], -1)       # [b0+, b0-, b1+, ...]


def onset_of(D):
    dD = np.diff(D, axis=-1, prepend=D[..., :1])
    dD[dD < 0] = 0
    return dD


def gamma_currents(fb, rng):
    """Round 1 encoder (gamma_phase) — only used for the calibration target rates."""
    scale = np.percentile(np.abs(fb), 99.0)
    sig_n = np.clip(fb / (scale + 1e-6), -1.0, 1.0)
    E = np.log1p(np.abs(sig_n))
    dE = np.diff(E, axis=1, prepend=E[:, :1])
    dE[dE < 0] = 0
    ph = np.maximum(-sig_n, 0)
    I = np.empty((N_CH * 3, fb.shape[1]), dtype=np.float32)
    I[0::3] = GAMMA_GAINS["sust"] * E
    I[1::3] = GAMMA_GAINS["onset"] * dE
    I[2::3] = GAMMA_GAINS["phase"] * ph
    I += GAMMA_NOISE * rng.standard_normal(I.shape, dtype=np.float32)
    T = (I.shape[1] // DEC) * DEC
    return I[:, :T].reshape(I.shape[0], -1, DEC).mean(axis=2)

# ═══════════════════════════════════════════════════════════════════════════════
# Input layer
# ═══════════════════════════════════════════════════════════════════════════════

def _run_lif(current_at, shape, T, record=False):
    """Euler, dt = 1 ms, Brian2 update order (integrate, threshold, reset).
    Returns counts, plus (t, neuron) spike arrays and the membrane trace if record=True."""
    v = np.zeros(shape)
    a = np.zeros(shape)
    last = np.full(shape, -10 ** 9, dtype=np.int64)
    counts = np.zeros(shape, dtype=np.int32)
    dm, da, kc = DT_MS / TAU_M, DT_MS / TAU_A, DT_MS / TAU_CUR
    ref = int(round(REFRAC_MS / DT_MS))
    ts, ns, vtrace = [], [], []
    for t in range(T):
        v += dm * (-v - a) + kc * current_at(t)
        a -= da * a
        spk = (v > V_TH) & ((t - last) >= ref)
        if record:
            vtrace.append(np.where(spk, 1.5 * V_TH, v))      # mark spikes above threshold
        if spk.any():
            v[spk] = 0.0
            a[spk] += BETA
            last[spk] = t
            counts[spk] += 1
            if record:
                idx = np.flatnonzero(spk)
                ts.append(np.full(len(idx), t))
                ns.append(idx)
    if not record:
        return counts
    cat = lambda xs: np.concatenate(xs) if xs else np.zeros(0, dtype=np.int64)
    return counts, cat(ts), cat(ns), np.stack(vtrace, axis=1)


def simulate(I):
    return _run_lif(lambda t: I[:, t], (I.shape[0],), I.shape[1])


def _rates_for_gains(drive, gains, noise_std, rng):
    G, (M, T) = len(gains), drive.shape
    g = np.asarray(gains)[:, None]
    counts = _run_lif(
        lambda t: g * drive[None, :, t] + noise_std * rng.standard_normal((G, M), dtype=np.float32),
        (G, M), T)
    return counts.mean(axis=1) * (1000.0 / (T * DT_MS))


def calibrate_gain(drive, target_hz, noise_std, seed):
    rng = np.random.default_rng(seed)
    g1 = np.geomspace(1e-3, 1e3, 19)
    r1 = np.maximum.accumulate(_rates_for_gains(drive, g1, noise_std, rng))
    k = int(np.searchsorted(r1, target_hz))
    if k == 0:
        return float(g1[0]), float(r1[0])
    if k >= len(g1):
        return float(g1[-1]), float(r1[-1])
    g2 = np.geomspace(g1[k - 1], g1[k], 17)
    r2 = np.maximum.accumulate(_rates_for_gains(drive, g2, noise_std, rng))
    gain = float(np.exp(np.interp(target_hz, r2, np.log(g2))))
    achieved = float(_rates_for_gains(drive, np.array([gain]), noise_std, rng)[0])
    return gain, achieved

# ═══════════════════════════════════════════════════════════════════════════════
# Calibration and encoding
# ═══════════════════════════════════════════════════════════════════════════════

def calibrate(paths, seed=0, log=print):
    """Same three steps as enc_core.calibrate, for this variant only:
    gamma_phase target rates -> ZCA statistics -> rate-matched sust/onset gains."""
    sigs = [s for s in (load_clip(p) for p in paths) if s is not None]
    assert sigs, "no calibration clip could be decoded"
    rng = np.random.default_rng(seed)
    fbs = [filterbank(s) for s in sigs]

    hz = np.stack([simulate(gamma_currents(fb, rng)) for fb in fbs]) * (1000.0 / CLIP_MS)
    target = {t: float(hz[:, k::3].mean()) for k, t in enumerate(GAMMA_TYPES)}
    log(f"[cal] {len(sigs)} clips | gamma_phase target rates (Hz): "
        + "  ".join(f"{t} {r:.2f}" for t, r in target.items()))

    raws = [coch20_dbn(fb) for fb in fbs]
    allf = np.concatenate(raws, axis=1)
    mu = allf.mean(axis=1)
    lam, U = np.linalg.eigh(np.cov(allf))
    W = (U / np.sqrt(np.maximum(lam, 0.0) + ZCA_EPS * lam.mean())) @ U.T
    W /= (W @ (allf - mu[:, None])).std(axis=1)[:, None]
    own = int((np.abs(W).argmax(axis=1) == np.arange(len(W))).sum())
    log(f"[cal] ZCA filter peaks on its own band for {own}/{len(W)} channels")

    D = np.concatenate([_upsample(_onoff(W @ (r - mu[:, None]))).astype(np.float32)
                        for r in raws], axis=0)
    gs, rs = calibrate_gain(D, target["sust"], FRAME_NOISE, seed)
    go, ro = calibrate_gain(onset_of(D), target["onset"], FRAME_NOISE, seed + 1)
    log(f"[cal] gain sust {gs:.4f} -> {rs:.2f} Hz | onset {go:.4f} -> {ro:.2f} Hz")
    return dict(target_hz=target, mu=mu, W=W, own_band=own,
                gains=dict(sust=gs, onset=go), achieved_hz=dict(sust=rs, onset=ro))


def encode_clip(sig, label, cal, match_sweep=True):
    """One clip -> every intermediate stage plus the spike raster.
    Noise is seeded from `label` exactly as in the sweep."""
    rng = np.random.default_rng(zlib.crc32(label.encode()))
    if match_sweep:
        for shape in _SWEEP_NOISE_BEFORE:
            rng.standard_normal(shape, dtype=np.float32)
    fb = filterbank(sig)
    dbn = coch20_dbn(fb)                                      # (20, F)
    z = cal["W"] @ (dbn - cal["mu"][:, None])                 # (20, F) whitened
    D = _upsample(_onoff(z)).astype(np.float32)               # (40, T_SIM)
    g = cal["gains"]
    I = np.empty((2 * D.shape[0], T_SIM), dtype=np.float32)
    I[0::2] = g["sust"] * D
    I[1::2] = g["onset"] * onset_of(D)
    I += FRAME_NOISE * rng.standard_normal(I.shape, dtype=np.float32)
    counts, t_spk, n_spk, vtrace = _run_lif(lambda t: I[:, t], (I.shape[0],), T_SIM, record=True)
    return dict(sig=sig, coch20_dbn=dbn, z=z, drive=D, current=I, v=vtrace,
                counts=counts, t_spk=t_spk, n_spk=n_spk)


def neuron(band, polarity, typ):
    """Index of the neuron for band 0..19, polarity 0=ON/1=OFF, typ 0=sust/1=onset."""
    return 2 * (2 * band + polarity) + typ


def display_order():
    """Neuron order for plotting: four blocks (sust ON, sust OFF, onset ON, onset OFF),
    bands low -> high inside each. Returns (order, block names)."""
    blocks = [("sust ON", 0, 0), ("sust OFF", 1, 0), ("onset ON", 0, 1), ("onset OFF", 1, 1)]
    order = np.array([neuron(b, p, t) for _, p, t in blocks for b in range(N_POOL)])
    return order, [name for name, _, _ in blocks]

"""audio.py — decoding and waveform augmentation.

VoxCeleb1 and VoxCeleb2 are both .m4a, so every decode goes through ffmpeg.

Augmentation works on the waveform, before the encoder: the SNN is the front-end, so an
augmented copy of a clip is a separate run of the network. Nothing here needs an external
noise / RIR corpus; if MUSAN or an RIR set is available, pass file lists to `Augmenter`.
"""
import shutil
import subprocess

import numpy as np
from scipy.signal import fftconvolve

SR = 16000
_FFMPEG = shutil.which("ffmpeg")


def load(path, max_ms=None, sr=SR):
    """Mono float32 at `sr`, truncated to max_ms; None if undecodable or empty."""
    cmd = [_FFMPEG, "-nostdin", "-loglevel", "error", "-i", path]
    if max_ms:
        cmd += ["-t", f"{max_ms / 1000:.3f}"]
    cmd += ["-ac", "1", "-ar", str(sr), "-f", "f32le", "-acodec", "pcm_f32le", "-"]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0:
        return None
    y = np.frombuffer(proc.stdout, dtype="<f4")
    if len(y) < sr // 2:
        return None
    return np.ascontiguousarray(y, dtype=np.float32)

# ═══════════════════════════════════════════════════════════════════════════════
# Augmentation
# ═══════════════════════════════════════════════════════════════════════════════

def _pink(n, rng):
    """1/f noise via spectral shaping."""
    X = np.fft.rfft(rng.standard_normal(n))
    f = np.arange(len(X)); f[0] = 1
    return np.fft.irfft(X / np.sqrt(f), n)


def _mix_snr(y, noise, snr_db):
    py = np.mean(y ** 2) + 1e-12
    pn = np.mean(noise ** 2) + 1e-12
    return y + noise * np.sqrt(py / (pn * 10 ** (snr_db / 10)))


def synth_rir(rng, rt60, sr=SR):
    """Exponentially decaying noise tail + direct path (a crude but standard room model)."""
    n = int(sr * rt60 * 1.2)
    t = np.arange(n) / sr
    tail = rng.standard_normal(n) * np.exp(-6.9078 * t / rt60)      # -60 dB at rt60
    pre = int(sr * rng.uniform(0.002, 0.01))                         # direct -> first echo
    tail[:pre] = 0
    h = tail * rng.uniform(0.2, 0.6) / (np.abs(tail).max() + 1e-9)
    h[0] = 1.0
    return h / np.sqrt(np.sum(h ** 2))


class Augmenter:
    """One random corruption per call, ECAPA-recipe style:
    additive noise (white / pink / babble from other clips / MUSAN if given) at 0-15 dB SNR,
    reverberation (synthetic RIR, or real RIRs if given), or both.
    `babble_pool`: list of waveforms of OTHER speakers to build babble from."""

    KINDS = ("noise", "babble", "reverb", "reverb+noise")

    def __init__(self, babble_pool=None, noise_files=None, rir_files=None):
        self.babble_pool = babble_pool or []
        self.noise_files = noise_files or []
        self.rir_files = rir_files or []

    def _noise(self, n, rng):
        if self.noise_files and rng.random() < 0.5:
            z = load(self.noise_files[rng.integers(len(self.noise_files))])
            if z is not None:
                return np.resize(z, n)
        return _pink(n, rng) if rng.random() < 0.5 else rng.standard_normal(n)

    def _babble(self, n, rng):
        if not self.babble_pool:
            return self._noise(n, rng)
        k = int(rng.integers(3, 6))
        out = np.zeros(n)
        for _ in range(k):
            z = self.babble_pool[rng.integers(len(self.babble_pool))]
            z = np.resize(z, n)
            out += z / (np.std(z) + 1e-9)
        return out

    def _rir(self, rng):
        if self.rir_files and rng.random() < 0.5:
            h = load(self.rir_files[rng.integers(len(self.rir_files))])
            if h is not None:
                return h / np.sqrt(np.sum(h ** 2) + 1e-12)
        return synth_rir(rng, rng.uniform(0.2, 0.8))

    def __call__(self, y, rng, kind=None):
        kind = kind or self.KINDS[rng.integers(len(self.KINDS))]
        y = y.astype(np.float64)
        n = len(y)
        if "reverb" in kind:
            y = fftconvolve(y, self._rir(rng))[:n]
        if kind in ("noise", "reverb+noise"):
            y = _mix_snr(y, self._noise(n, rng), rng.uniform(0, 15))
        elif kind == "babble":
            y = _mix_snr(y, self._babble(n, rng), rng.uniform(13, 20))
        return y.astype(np.float32), kind

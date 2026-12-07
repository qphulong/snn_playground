"""cochlea_fast.py — lab_10 option A: the SAME cochlea + zca20 encoder as snnfp/encoders.py, faster code.

snnfp/ is left untouched (it must stay byte-identical to lab_09). This module recomputes
encoders.zca_features(sig, cal) with:
  1. the 64-channel gammatone filterbank as one numba loop over samples, all channels and the 4 cascaded biquads
     per sample, in the same direct-form-II-transposed arithmetic and order as scipy.signal.lfilter (which
     gammatone.filters.erb_filterbank calls 4 x 64 times), float64;
  2. frame power (25 ms window, 10 ms hop) accumulated inside that loop as sums of squares over 2.5 ms blocks
     (window = 10 blocks, hop = 4, front padding = 5), so the (64, N) filter output and the (64, frames, 400) gather in
     encoders._frame_power are never built;
  3. everything after frame power (20 bands, dB, ZCA, ON/OFF, 1 ms) = encoders' own functions.
Differences vs encoders: summation order of the 400 squares per frame only (float64 rounding).

  checked + timed by complexity.py (drive and the 3 networks' fingerprints vs the original, every window)
"""
import numpy as np
from numba import njit

from snnfp import encoders as E

BLK = int(np.gcd.reduce([E.WIN, E.HOP, E.WIN // 2]))   # 40 samples: divides window 400, hop 160, padding 200


def _coefs():
    c = E._ERB
    num = np.stack([c[:, (0, 1, 5)], c[:, (0, 2, 5)], c[:, (0, 3, 5)], c[:, (0, 4, 5)]], 0)   # (4 stages, ch, 3)
    den = np.broadcast_to(c[:, 6:9], num.shape).copy()
    a0 = den[..., :1].copy()
    if np.any(a0 != 1.0):                 # lfilter normalises by a[0] when it is not 1
        num, den = num / a0, den / a0
    # erb_filterbank returns y4 / gain, reversed (low -> high) by encoders.filterbank
    return (np.ascontiguousarray(num[:, ::-1]), np.ascontiguousarray(den[:, ::-1]),
            np.ascontiguousarray(c[::-1, 9]))


_NUM, _DEN, _GAIN = _coefs()


@njit(cache=True)
def _fb_blocks(x, num, den, gain, n_blk, pad_blk, out_fb):
    """Filter x through all channels; return (ch, n_blk) sums of squares over BLK-sample blocks of the
    zero-padded output (pad_blk zero blocks in front). If out_fb has columns, also store the filter output.
    Channels are the innermost loop (contiguous arrays, SIMD across channels); each channel's arithmetic is
    lfilter's, in its order."""
    S, C = num.shape[0], num.shape[1]
    b0, b1, b2 = num[:, :, 0].copy(), num[:, :, 1].copy(), num[:, :, 2].copy()
    a1, a2 = den[:, :, 1].copy(), den[:, :, 2].copy()
    z0 = np.zeros((S, C))
    z1 = np.zeros((S, C))
    v = np.empty(C)
    blk = np.zeros((n_blk, C))
    keep = out_fb.shape[1] > 0
    for t in range(x.shape[0]):
        b = pad_blk + t // BLK
        xt = x[t]
        for c in range(C):
            v[c] = xt
        for s in range(S):
            for c in range(C):
                vi = v[c]
                y = z0[s, c] + b0[s, c] * vi
                z0[s, c] = z1[s, c] + vi * b1[s, c] - y * a1[s, c]
                z1[s, c] = vi * b2[s, c] - y * a2[s, c]
                v[c] = y
        for c in range(C):
            o = v[c] / gain[c]
            if keep:
                out_fb[c, t] = o
            blk[b, c] += o * o
    return blk.T.copy()


def filterbank(sig):
    """(64, N) gammatone outputs, low -> high (= encoders.filterbank)."""
    x = np.asarray(sig, dtype=np.float64)
    out = np.empty((_NUM.shape[1], x.shape[0]))
    _fb_blocks(x, _NUM, _DEN, _GAIN, -(-x.shape[0] // BLK), 0, out)
    return out


def frame_power(sig):
    """= encoders._frame_power(encoders.filterbank(sig)) without building either array."""
    x = np.asarray(sig, dtype=np.float64)
    N = x.shape[0]
    n_frames = 1 + N // E.HOP
    pad_blk = (E.WIN // 2) // BLK
    need = (E.HOP // BLK) * (n_frames - 1) + E.WIN // BLK          # blocks used by the last frame
    blk = _fb_blocks(x, _NUM, _DEN, _GAIN, max(need, pad_blk + -(-N // BLK)), pad_blk, np.empty((0, 0)))
    w, h = E.WIN // BLK, E.HOP // BLK
    P = np.zeros((blk.shape[0], n_frames))
    for k in range(w):
        P += blk[:, k: k + h * (n_frames - 1) + 1: h]
    return P / E.WIN


def zca_features(sig, cal):
    """= encoders.zca_features(sig, cal): (40, T) float32 ON/OFF drive at 1 ms."""
    P = frame_power(sig)
    db = 10.0 * np.log10(np.stack([P[g].mean(axis=0) for g in E._POOL]) + 1e-10)
    db = db - np.percentile(db, 99.0)
    T = len(sig) // E.DEC
    z = cal["W"] @ (db - cal["mu"][:, None])
    return E._upsample(E._onoff(z), T).astype(np.float32)

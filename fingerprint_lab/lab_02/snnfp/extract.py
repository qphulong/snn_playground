"""extract.py — clip -> fingerprint, for one version. Shared by the screen and full scale.

Per clip the fingerprint is (all over the FINAL epoch / final weights):
  weights      (n_types, 2R+1, H) float16  input->hidden weights as an image: row t = input
               type, column o = band offset from the hidden neuron's band, then hidden neuron.
               Cells with no synapse, or whose pre or post neuron never fired, are 0
               (same convention as every earlier pipeline).
  in_counts    (n_in,)  uint16  spikes per input neuron
  hid_counts   (H,)     uint16  spikes per hidden neuron
  in_frames    (n_in, F) uint8  spikes per input neuron per FRAME_MS bin   -> attention backend
  hid_frames   (H, F)    uint8  same for hidden neurons
"""
import zlib

import numpy as np

from . import encoders as E
from .network import Network, make_params, calibrate_exc_scale

FRAME_MS = 50


def label_seed(label, replicate=0):
    return (zlib.crc32(label.encode()) + 7919 * replicate) & 0x7FFFFFFF


class Extractor:
    def __init__(self, spec, cal=None, exc_scale=1.0, frame_ms=FRAME_MS):
        self.spec = spec
        self.cal = cal                      # zca20 calibration (dict) or None
        self.frame_ms = frame_ms
        self.P = make_params(**{**spec["net"], "exc_scale": exc_scale})
        self.net = Network(self.P)
        g = self.net.g
        self.in_idx = g.in_idx
        self.j_row = g.j_row

    # -- encoder --
    def features(self, sig):
        if self.spec["encoder"] == "gamma":
            return E.gamma_features(sig, types=tuple(self.spec["gains"]))
        return E.zca_features(sig, self.cal)

    def current(self, feat, seed):
        rng = np.random.default_rng(seed)
        if self.spec["encoder"] == "gamma":
            return E.gamma_current(feat.astype(np.float32), self.spec["gains"], rng)
        k = self.spec.get("in_gain", 1.0)          # input-rate knob: scales both encoder gains
        gains = {t: g * k for t, g in self.cal["gains"].items()}
        return E.zca_current(feat.astype(np.float32), gains, rng)

    # -- network --
    def fingerprint(self, I, seed):
        r = self.net.run(I, seed, frame_ms=self.frame_ms)
        W = self.net.dense(r["w"])
        Wp = np.vstack([W, np.zeros((1, W.shape[1]), np.float32)])
        img = Wp[self.in_idx, self.j_row]
        in_sil = np.append(r["in_counts"] == 0, True)
        img[in_sil[self.in_idx] | (r["hid_counts"] == 0)[None, None, :]] = 0.0
        sat = lambda a, hi: np.minimum(a, hi)
        return dict(weights=img.astype(np.float16),
                    in_counts=sat(r["in_counts"], 65535).astype(np.uint16),
                    hid_counts=sat(r["hid_counts"], 65535).astype(np.uint16),
                    in_frames=sat(r["in_frames"], 255).astype(np.uint8),
                    hid_frames=sat(r["hid_frames"], 255).astype(np.uint8),
                    T=r["T"])

    def __call__(self, sig_or_feat, label, replicate=0, is_feat=False):
        feat = sig_or_feat if is_feat else self.features(sig_or_feat)
        s = label_seed(label, replicate)
        return self.fingerprint(self.current(feat, s), s)


def calibrate_in_gain(spec, cal, feats, target_hz, lo=0.1, hi=10.0, iters=8, seed=0, log=print):
    """Multiplier on both zca20 encoder gains so the mean input-layer rate over `feats` hits
    target_hz (geometric bisection, as screen.calibrate_in_gain). Returns (in_gain, achieved_hz)."""
    import math

    def rate(k):
        ex = Extractor({**spec, "in_gain": k}, cal)
        return float(np.mean([ex.net.run(ex.current(f, seed + n), seed + n)["in_counts"].mean()
                              * 1000.0 / f.shape[1] for n, f in enumerate(feats)]))

    r_lo, r_hi = rate(lo), rate(hi)
    if not r_lo < target_hz < r_hi:
        k = lo if target_hz <= r_lo else hi
        log(f"[in] target {target_hz} Hz outside [{r_lo:.2f}, {r_hi:.2f}] -> in_gain {k}")
        return k, (r_lo if k == lo else r_hi)
    for _ in range(iters):
        mid = math.sqrt(lo * hi)
        if rate(mid) < target_hz:
            lo = mid
        else:
            hi = mid
    k = math.sqrt(lo * hi)
    r = rate(k)
    log(f"[in] in_gain {k:.3f} -> input {r:.2f} Hz (target {target_hz})")
    return k, r


def calibrate_version(spec, train_sigs, n_drive=8, seed=0, log=print):
    """Encoder calibration (zca20), input-rate calibration (in_hz: the gain is folded into
    cal["gains"]) and hidden-drive calibration (rate_match), on training clips only.
    Returns (cal, exc_scale, achieved_hz)."""
    cal = E.calibrate_zca(train_sigs, seed=seed, log=log) if spec["encoder"] == "zca20" else None
    if spec.get("in_hz"):
        ex = Extractor(spec, cal)
        feats = [ex.features(s) for s in train_sigs[:n_drive]]
        k, hz = calibrate_in_gain(spec, cal, feats, spec["in_hz"], seed=seed, log=log)
        cal = dict(cal, gains={t: g * k for t, g in cal["gains"].items()}, in_gain=k, in_hz=hz)
    if not spec.get("rate_match"):
        return cal, 1.0, None
    ex = Extractor(spec, cal)
    drive = [ex.current(ex.features(s), seed + k) for k, s in enumerate(train_sigs[:n_drive])]
    k, hz = calibrate_exc_scale(spec["net"], drive, spec["rate_match"], seed=seed, log=log)
    return cal, k, hz

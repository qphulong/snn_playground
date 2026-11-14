"""extract.py — clip -> fingerprint, for one version. Shared by the screen and full scale.

Per clip the fingerprint is (all over the FINAL epoch / final weights):
  weights      (n_types, 2R+1, H) float16  input->hidden weights as an image: row t = input
               type, column o = band offset from the hidden neuron's band, then hidden neuron.
               Cells with no synapse, or whose pre or post neuron never fired, are 0
               (same convention as every earlier pipeline).
               With delay taps (net delays, D taps): (D * n_types, 2R+1, H), row k * n_types + t
               = tap k, type t.
  in_counts    (n_in,)  uint16  spikes per input neuron
  hid_counts   (H,)     uint16  spikes per hidden neuron
  in_frames    (n_in, F) uint8  spikes per input neuron per FRAME_MS bin   -> attention backend
  hid_frames   (H, F)    uint8  same for hidden neurons

Versions with spec["l2"] (lab_02) add a second STDP layer per head h: after L1's passes, L1 is
frozen with its final weights and run once more (fresh state) to record its spike raster; head h
is trained on that raster, replayed for the same passes. Extra keys per head:
  weights_<h>    (n_slots, win, H2) float16  same image layout; source = L1 slot in the band
  hid_counts_<h> (H2,) uint16                head's spikes in its final pass
  l1rec_counts   (H,)  uint16                L1 spikes in the recording pass (L2's input)
"""
import zlib

import numpy as np

from . import encoders as E
from .network import Network, make_params, calibrate_exc_scale

REC_SEED = 0x2545F491          # seed offsets: L1 recording pass, then one per head
HEAD_SEED = 0x1B873593

FRAME_MS = 50


def label_seed(label, replicate=0):
    return (zlib.crc32(label.encode()) + 7919 * replicate) & 0x7FFFFFFF


class Extractor:
    def __init__(self, spec, cal=None, exc_scale=1.0, frame_ms=FRAME_MS):
        self.spec = spec
        self.cal = cal                      # zca20 calibration (dict) or None
        self.frame_ms = frame_ms
        if spec.get("full"):                # lab_03: fully connected soft-WTA (fullwta.py)
            from .fullwta import net_from_spec
            self.net = net_from_spec(spec, exc_scale)
            self.P = self.net.P
        else:
            self.P = make_params(**{**spec["net"], "exc_scale": exc_scale})
            self.net = Network(self.P)
        g = self.net.g
        self.in_idx = g.in_idx
        self.j_row = g.j_row
        # stacked heads: {name: Network}; scales come from cal["l2_scales"]
        self.heads = {h["name"]: Network(l2_params(spec, h, (cal or {}).get("l2_scales", {}).get(h["name"], 1.0)))
                      for h in spec.get("l2", [])}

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
        sat = lambda a, hi: np.minimum(a, hi)
        out = dict(weights=weight_image(self.net, r["w"], r["in_counts"], r["hid_counts"]),
                   in_counts=sat(r["in_counts"], 65535).astype(np.uint16),
                   hid_counts=sat(r["hid_counts"], 65535).astype(np.uint16),
                   in_frames=sat(r["in_frames"], 255).astype(np.uint8),
                   hid_frames=sat(r["hid_frames"], 255).astype(np.uint8),
                   T=r["T"])
        if self.heads:
            rec = record_l1(self.net, I, r, seed)
            out["l1rec_counts"] = sat(rec["hid_counts"], 65535).astype(np.uint16)
            for k, (name, net2) in enumerate(self.heads.items()):
                r2 = net2.run(None, seed + HEAD_SEED * (k + 1), raster=rec["raster"])
                out[f"weights_{name}"] = weight_image(net2, r2["w"], rec["hid_counts"], r2["hid_counts"])
                out[f"hid_counts_{name}"] = sat(r2["hid_counts"], 65535).astype(np.uint16)
        return out

    def __call__(self, sig_or_feat, label, replicate=0, is_feat=False):
        feat = sig_or_feat if is_feat else self.features(sig_or_feat)
        s = label_seed(label, replicate)
        return self.fingerprint(self.current(feat, s), s)


def weight_image(net, w, pre_counts, post_counts):
    """(n_taps * n_types, win, H) float16; 0 where there is no synapse or the pre / post neuron
    was silent. pre_counts: spikes per (real) source neuron, shared by its taps."""
    W = net.dense(w)
    Wp = np.vstack([W, np.zeros((1, W.shape[1]), np.float32)])
    g = net.g
    img = Wp[g.in_idx, g.j_row]
    pre_sil = np.append(np.tile(pre_counts == 0, net.P.n_taps), True)
    img[pre_sil[g.in_idx] | (post_counts == 0)[None, None, :]] = 0.0
    return img.astype(np.float16)


def record_l1(net, I, r, seed):
    """One more pass of L1, frozen at its final weights, fresh state: its spike raster."""
    return net.run(I, seed + REC_SEED, w_init=r["w_last"], w_inh_init=r["w_inh"], plastic=False,
                   record=True, n_epochs=1)


def l2_params(spec, head, exc_scale):
    """A head = L1's neuron model and schedule; its source is L1 (src_bands, n_types = L1's
    bands and neurons per band); head["net"] sets its own bands / hpb / R."""
    l1 = make_params(**spec["net"])
    return make_params(**{**spec["net"], "src_bands": l1.n_bands, "n_types": l1.hpb, "delays": (0,),
                          **head["net"], "exc_scale": exc_scale})


def calibrate_l2(spec, cal, exc_scale, drive, seed=0, log=print):
    """Per head: exc_scale so its final-pass rate on the L1 rasters of `drive` (training clips;
    L1 trained then recorded, as in fingerprint) hits head["rate_match"]. -> {name: scale}."""
    ex = Extractor({k: v for k, v in spec.items() if k != "l2"}, cal, exc_scale)
    rasters = []
    for n, I in enumerate(drive):
        r = ex.net.run(I, seed + n)
        rasters.append(record_l1(ex.net, I, r, seed + n)["raster"])
    scales = {}
    for h in spec["l2"]:
        kw = vars(l2_params(spec, h, 1.0)).copy()
        for k in ("n_in", "n_hidden", "cap_exc", "n_taps", "n_pre"):
            kw.pop(k)
        k, hz = calibrate_exc_scale(kw, rasters, h["rate_match"], seed=seed,
                                    log=lambda m, n=h["name"]: log(f"[l2 {n}] {m}"))
        scales[h["name"]] = k
    return scales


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
    if spec.get("full"):
        k, hz = calibrate_exc_scale_full(spec, drive, spec["rate_match"], seed=seed, log=log)
    else:
        k, hz = calibrate_exc_scale(spec["net"], drive, spec["rate_match"], seed=seed, log=log)
    return cal, k, hz


def calibrate_exc_scale_full(spec, currents, target_hz, seed=0, lo=0.05, hi=64.0, iters=9, log=print):
    """exc_scale for a fully connected version: mean final-epoch hidden rate over `currents` hits
    target_hz (geometric bisection, as lab_03_sound_types/wta_probe.calibrate)."""
    import math
    from .fullwta import net_from_spec

    def rate(k):
        net = net_from_spec(spec, k)
        return float(np.mean([net.run(I, seed + n)["hid_counts"].mean() * 1000.0 / I.shape[1]
                              for n, I in enumerate(currents)]))
    r_lo, r_hi = rate(lo), rate(hi)
    assert r_lo < target_hz < r_hi, (r_lo, r_hi, target_hz)
    for _ in range(iters):
        mid = math.sqrt(lo * hi)
        lo, hi = (mid, hi) if rate(mid) < target_hz else (lo, mid)
    k = math.sqrt(lo * hi)
    hz = rate(k)
    log(f"[full] exc_scale {k:.4f} -> hidden {hz:.2f} Hz (target {target_hz})")
    return k, hz

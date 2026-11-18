"""fullwta.py — lab_03 experiment 4: a fully connected input->hidden layer with strong, fixed,
all-to-all lateral inhibition (soft winner-take-all), on the unchanged numba kernel.

Same neuron and STDP equations as network.py (triplet STDP, adaptive threshold, soft refractory,
L1 column normalisation, snapmean readout). Only the geometry changes:
  in->hid : every input neuron -> every hidden neuron, topo = 1 (no tonotopic window, no scaling)
  hid->hid: every hidden neuron -> every other hidden neuron, fixed weight `inh` (no inhibitory
            STDP: apre_inh = apost_inh = 0, no inhibitory normalisation). When a hidden neuron
            spikes, every other hidden neuron's membrane drops by inh (gated by its refractory trace).
  start   : excitatory weights uniform(0, 1) from a FIXED seed (the same start for every clip, so
            hidden neuron k can claim the same input pattern in every clip), columns scaled to the
            cap; or any given start w0 (K = n_in * H, row-major input i, hidden j: s = i * H + j).
"""
from types import SimpleNamespace

import numpy as np

from .network import Network, make_params, _csr


def make_full_params(n_in=80, n_hidden=40, inh=1.0, **over):
    """n_in = 20 bands x 4 types (zca20); any n_hidden (the band layout is not used)."""
    assert n_in == 80
    # lab_06: over may switch on hidden->hidden STDP (apre_inh, apost_inh; w_inh_center = upper bound).
    # The start stays at `inh` for every pair.
    base = dict(apre_inh=0.0, apost_inh=0.0, w_inh_center=float(inh), norm_limit_inh=1e9)
    P = make_params(n_bands=20, n_types=4, hpb=1, R=5, wrap=False, **{**base, **over})
    P.n_hidden = int(n_hidden)
    P.inh = float(inh)
    return P


def sparse_start(H, n_in=80, k=8, weak=0.05, seed=0):
    """each hidden neuron: k random inputs at 1, the rest at `weak` (fixed seed: shared by every clip).
    Same draw as lab_03_sound_types/wta_probe.sparse_start (v_sparse: k 8, weak 0.05, seed 0)."""
    rng = np.random.RandomState(seed)
    w = np.full((n_in, H), weak)
    for j in range(H):
        w[rng.choice(n_in, k, replace=False), j] = 1.0
    return w.ravel()


def net_from_spec(spec, exc_scale):
    """spec["full"] = dict(H, inh, alpha, fixed="sparse", k, weak, seed) (+ spec["net"] overrides)."""
    f = spec["full"]
    assert f["fixed"] == "sparse", f
    fixed = sparse_start(f["H"], k=f["k"], weak=f["weak"], seed=f["seed"])
    P = make_full_params(n_hidden=f["H"], inh=f["inh"], exc_scale=exc_scale, **spec["net"])
    return FullWTANetwork(P, w0=fixed, fixed=fixed, alpha=f["alpha"])


class FullWTANetwork(Network):
    def __init__(self, P, init_seed=0, w0=None, fixed=None, alpha=0.0):
        """fixed: (K,) non-plastic prototype weights (e.g. an STDP-learned start); alpha: its share of
        the excitatory budget. Each pair then has a fixed synapse alpha * cap * fixed (column-
        normalised, never changes) next to the plastic STDP synapse, whose budget is (1 - alpha) * cap
        and whose start is w0 (default: the same prototype). The fixed part decides which hidden
        neuron wins which input pattern, the same in every clip; the plastic part is the fingerprint."""
        if fixed is not None and alpha > 0:
            P.cap_exc_total = P.cap_exc
            P.cap_exc = P.cap_exc * (1.0 - alpha)
            w0 = fixed if w0 is None else w0
        self.P = P
        N, H = P.n_in, P.n_hidden
        pre, post = np.divmod(np.arange(N * H), H)
        g = SimpleNamespace(pre=pre.astype(np.int32), post=post.astype(np.int32),
                            topo=np.ones(N * H, np.float64))
        if w0 is None:
            w0 = np.random.RandomState(init_seed).uniform(0.0, 1.0, N * H) * P.wmax
        w0 = np.asarray(w0, np.float64)
        col = np.bincount(g.post, weights=w0, minlength=H)
        g.w_init = w0 * np.where(col > 0, P.cap_exc / np.maximum(col, 1e-300), 1.0)[g.post]
        g.pre_ptr, g.pre_ids = _csr(g.pre, N)
        g.post_ptr, g.post_ids = _csr(g.post, H)
        hp, hq = np.where(~np.eye(H, dtype=bool))
        g.hpre, g.hpost = hp.astype(np.int32), hq.astype(np.int32)
        g.jac = np.ones(len(hp), np.float64)
        g.w_inh_init = np.full(len(hp), P.inh, np.float64)
        g.hpre_ptr, g.hpre_ids = _csr(g.hpre, H)
        g.hpost_ptr, g.hpost_ids = _csr(g.hpost, H)
        # weight-image gather (extract.weight_image / ann_backend tokens): every hidden neuron sees
        # every band, so offset o = band o itself: in_idx[t, o, j] = o * n_types + t, win = 20
        NT = 4
        g.in_idx = np.ascontiguousarray(np.broadcast_to(
            (np.arange(N // NT)[None, :] * NT + np.arange(NT)[:, None])[:, :, None], (NT, N // NT, H)))
        g.j_row = np.ascontiguousarray(np.broadcast_to(np.arange(H), g.in_idx.shape))
        g.win = N // NT
        if fixed is not None and alpha > 0:
            fx = np.asarray(fixed, np.float64)
            colf = np.bincount(g.post, weights=fx, minlength=H)
            g.w_fixed = fx * (alpha * P.cap_exc_total / np.maximum(colf, 1e-300))[g.post]
        if getattr(P, "ashape", 0):
            # lab_07 idea 1 follow-up: anchor a = the whole budget, deviation w starts at 0, champion update shape
            assert fixed is not None and alpha == 1.0, "anchor mode needs the fixed part at alpha 1"
            g.w_hi = P.wmax * np.ones(N * H)
            g.w_lo = -P.dev * g.w_fixed
            g.w_init = np.zeros(N * H, np.float64)
            P.cap_exc = P.dev_cap * P.cap_exc_total
        elif getattr(P, "dev", 0.0) > 0:
            # lab_07 idea 1, anchor mode: the fixed part is the anchor a (alpha 1 = the whole budget), the plastic w is the
            # deviation around it, start 0, bounds +-dev*a (dev_mean=1: +-dev * the hidden neuron's mean anchor)
            assert fixed is not None and alpha == 1.0, "anchor mode needs the fixed part at alpha 1"
            a = g.w_fixed
            if getattr(P, "dev_mean", 0):
                a = (np.bincount(g.post, weights=a, minlength=H) / N)[g.post]
            g.w_hi = P.dev * a
            g.w_lo = -P.dev * a
            g.w_init = np.zeros(N * H, np.float64)
        self.g = g

    def dense(self, w):
        return np.asarray(w, np.float32).reshape(self.P.n_in, self.P.n_hidden)

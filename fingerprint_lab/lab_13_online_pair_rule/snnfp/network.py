"""network.py — the tonotopic triplet-STDP fingerprint network, as a numba kernel.

One parameterised network covers every extractor this repo has used:
  * be_ann_w_fingerprints/prepare_fingerprints.ipynb  (Round 1 / 2026-08-02 train.py)
  * fingerprint_sweep/_fp_sweep_core.py               (champion, continuous state)
  * cochleagram_zca20/fp_core.py                      (zca20 variants, rate-matched)

Model (identical equations to the Brian2 versions):
  input   : adaptive LIF   dv = (-v - a)/tau_m + I/tau_current,  da = -a/tau_a,
            spike v > v_th_in (2 ms refractory, v keeps integrating), reset v=0, a+=beta
  hidden  : adaptive-threshold LIF with membrane noise and a soft-refractory trace
            dv = -v/tau_h + sigma*xi,  dvth = -(vth - vth_rest)/tau_vth,  dtr = -tr/tau_r,
            spike v > vth, reset v=0, vth += vth_jump, tr = 1
  in->hid : triplet STDP (Pfister-Gerstner), every per-synapse constant scaled by the
            tonotopic kernel topo = max(0, 1 - (d/R)^p), d = band distance, cut at d = R.
            on_pre : v_post += w (1 - tr_post);  w += (apost + A3post o1 r2)(w - wmin)
            on_post: w += (apre + A3pre r1 o2)(wmax - w)
  hid->hid: inhibitory STDP, Jaccard-scaled, gated:  v_post -= w_inh (1 - tr_post)
  L1 column normalisation every norm_dt ms (scale columns whose sum exceeds the cap).
  (lab_06 norm_fixed=1: scale every column to the cap, up as well as down.)

Brian2 schedule reproduced per 1 ms step: state update (Euler / Euler-Maruyama) ->
thresholds -> ALL on_pre pathways -> ALL on_post pathways -> resets -> normalisation
(network_operation when='end', at clock times that are multiples of norm_dt).
Event-driven traces are exact exponentials. Because every per-synapse STDP amplitude is
`constant * topo_ij`, the synaptic traces factor into per-neuron traces:
  apre_ij = APRE topo_ij X_i,  r1_ij = X_i,  r2_ij = R2_i  (pre side)
  apost_ij = APOST topo_ij Y_j, o1_ij = Y_j, o2_ij = O2_j (post side)
so the kernel keeps O(neurons) traces instead of O(synapses). validate_brian2.py checks
the port against Brian2.

Two training schedules:
  mode="continuous" : restore once, play the clip n_epochs times back to back, state persists
                      (sweep champion, tonotopic_plasticity_bound/train.py since 2026-08-31)
  mode="reset"      : before every epoch restore neurons/traces/clock, carry only the weights
                      (Round 1 prepare_fingerprints.ipynb, zca20 fp_core)
Weight readout:
  readout="final"   : weights at the end of the run
  readout="snapmean": mean of the weights at every normalisation tick of epochs >= snap_from

Stacked layers (lab_02): a network whose input is a recorded spike raster instead of a current.
  src_bands         : bands of the source layer (default n_bands = the input layer itself). With
                      src_bands != n_bands, n_types is the source layer's neurons per band and the
                      band distance is centre to centre in source bands.
  run(raster=...)   : the raster's spikes replace the input LIF layer (same pathways after that)
  run(plastic=False): frozen weights (no STDP, no normalisation)
  run(record=True)  : also returns the hidden layer's spike raster (ptr, ids, T)

Delay taps (lab_02 experiment 3): delays=(d0, d1, ...) ms gives every input->hidden pair one
synapse per tap; tap k's spike arrives d_k ms after the input spike (Brian2 on_pre delay: the
whole on_pre pathway, weight change and pre traces included, runs at arrival). Implemented as
virtual pre neurons v = k * n_in + i, fed from a ring buffer of the last max(d)+1 steps of input
spikes, so the traces still factor per (virtual) neuron. All taps share topo, wmax, the STDP
constants and ONE column cap (the taps compete for the weight budget). delays=(0,) (default)
is the network without taps, step for step.
"""
import math
from types import SimpleNamespace

import numpy as np
from numba import njit

# ═══════════════════════════════════════════════════════════════════════════════
# Parameters
# ═══════════════════════════════════════════════════════════════════════════════

# Every knob. Values = Round 1 / 2026-08-02 train.py (the network behind the paper's
# +0.021 weight result); variants.py overrides per version.
DEFAULTS = dict(
    # -- geometry --
    n_bands=64, n_types=3, hpb=3, R=11, p_exc=3, wrap=True, type_split=False,
    inhibition=True, src_bands=None, delays=(0,),
    # -- schedule / readout --
    mode="reset", n_epochs=8, readout="snapmean", snap_from=4,
    # -- input layer --
    tau_m=40.0, tau_a=100.0, tau_current=1.0, beta=1.0, v_th_in=1.0, refrac=2,
    # -- hidden layer --
    tau_h=50.0, tau_vth=100.0, vth_rest=0.8, vth_jump=0.3, tau_r=10.0, sigma_noise=0.03,
    # -- excitatory STDP --
    apre=0.004, apost=-0.0048, taupre=20.0, taupost=20.0,
    a3pre=0.004, a3post=-0.002, tau_x=100.0, tau_y=125.0, wmax=1.0, wmin=0.0,
    # -- inhibitory STDP --
    apre_inh=0.004, apost_inh=-0.0048, w_inh_center=1.0,
    # -- normalisation --
    norm_limit_exc=1.0455, norm_limit_inh=0.4656, norm_dt=100, exc_scale=1.0,
    # lab_06: 1 = every excitatory column is scaled to the cap at each tick (up AND down), 0 = cap only
    norm_fixed=0,
    # lab_07 STDP-rule ideas (defaults = the rule above, unchanged):
    #  mu      : weight-dependence exponent: on_post factor (hi - w)^mu, on_pre factor (w - lo)^mu (1 = as before)
    #  dev     : > 0 = anchor mode (fullwta.py, alpha 1): the fixed part a is the anchor, the plastic w is the deviation,
    #            bounds -dev*a <= w <= +dev*a (soft, through the multiplicative factors); dev_mean=1: bounds +-dev*mean(a)
    #            of the hidden neuron instead of each synapse's own a
    #  norm_fixed 2 = zero-sum: every tick each column's sum(w) is removed in proportion to the anchor (sum stays 0);
    #             3 = no normalisation at all
    mu=1.0, dev=0.0, dev_mean=0,
    #  ashape=1: anchor mode with the champion's update shape: upper bound wmax (potentiation ~additive), lower bound
    #            -dev*a (dev 0 = deviation kept >= 0), so depression is multiplicative on the total a + w;
    #            dev_cap = down-only L1 cap on each column's deviation sum, as a fraction of the total budget
    ashape=0, dev_cap=0.25,
    # lab_07 data side: what each pass plays (pass 0 always plays the clip as it is):
    #  "same" = the clip every pass (as before); "perm3" = the clip's three equal thirds in a random order;
    #  "rot" = cut at a random point and swap the two parts; "crop" = a random contiguous window of crop_frac of the clip.
    #  The random draws are seeded by the clip's seed and the pass index (a function of the clip).
    pass_order="same", crop_frac=0.6,
    # lab_08_cut_shuffle: "cutshuf" = before EVERY pass (pass 0 included) cut the clip at n_cut-1 random points and
    #  play the n_cut pieces in a random order (same length as the clip); n_cut 1 = the clip as it is.
    n_cut=1,
    # lab_08_pass_protocol: snap_pass=1 also returns w_pass (n_epochs, n_syn) = the mean of the weights over each pass's
    #  normalisation ticks (every pass, from pass 0); the snapmean readout "w" is then the sum of the per-pass sums from
    #  snap_from on (same ticks, summed per pass first: equal up to float rounding).
    snap_pass=0,
    # lab_12 idea 1: snap_seg=n also returns w_seg (n, n_syn) = the snapshot mean over each of n equal time pieces of the
    # LAST pass (piece ends on multiples of norm_dt); the last pass is then simulated in n calls (same state, same result)
    snap_seg=0,
    # lab_12 centred STDP: cen=1 replaces the pre trace X_i in potentiation by X_i - Xbar_i and the post trace Y_j in
    #  depression by Y_j - Ybar_j (Xbar, Ybar = running means of the traces, time constant tau_bar ms, kept across passes,
    #  start 0). A negative potentiation term then depresses (factor w - lo), a positive depression term potentiates
    #  (factor hi - w): the covariance version of the rule (the analogue of C2's centring). cen=0 = the rule above, unchanged.
    cen=0, tau_bar=1000.0,
)


def make_params(**over):
    bad = set(over) - set(DEFAULTS)
    if bad:
        raise KeyError(f"unknown network parameter(s) {sorted(bad)}")
    P = SimpleNamespace(**{**DEFAULTS, **over})
    assert P.mode in ("continuous", "reset") and P.readout in ("final", "snapmean")
    P.src_bands = P.src_bands or P.n_bands
    assert P.src_bands == P.n_bands or not P.wrap, "wrap is defined for equal band counts only"
    P.n_in = P.src_bands * P.n_types
    P.n_hidden = P.n_bands * P.hpb
    P.delays = tuple(int(d) for d in P.delays)
    assert len(P.delays) >= 1 and min(P.delays) >= 0 and len(set(P.delays)) == len(P.delays), P.delays
    P.n_taps = len(P.delays)
    P.n_pre = P.n_in * P.n_taps             # virtual pre neurons (input neuron, tap)
    P.cap_exc = P.norm_limit_exc * P.exc_scale
    return P

# ═══════════════════════════════════════════════════════════════════════════════
# Geometry
# ═══════════════════════════════════════════════════════════════════════════════

def _band_dist(a, b, wrap, n):
    d = np.abs(a - b)
    return np.minimum(d, n - d) if wrap else d


def _csr(keys, n):
    """Synapse ids grouped by key: (ptr[n+1], ids)."""
    order = np.argsort(keys, kind="stable").astype(np.int32)
    ptr = np.zeros(n + 1, dtype=np.int32)
    np.add.at(ptr, keys + 1, 1)
    return np.cumsum(ptr).astype(np.int32), order


def build_geometry(P):
    """Connectivity, per-synapse scale factors, initial weights, fingerprint gather map."""
    N, H, B, NT, hpb, R = P.n_in, P.n_hidden, P.n_bands, P.n_types, P.hpb, P.R
    SB = P.src_bands
    in_band, in_type = np.arange(N) // NT, np.arange(N) % NT
    h_band, h_slot = np.arange(H) // hpb, np.arange(H) % hpb

    if SB == B:
        d = _band_dist(in_band[:, None], h_band[None, :], P.wrap, B)
    else:   # stacked layer: centre-to-centre distance in source bands
        d = np.round(np.abs((in_band[:, None] + .5) / SB - (h_band[None, :] + .5) / B) * SB, 9)
    topo = np.maximum(0.0, 1.0 - (d / R) ** P.p_exc)
    mask = d <= R
    # window = source bands one hidden band can reach (2R+1 when the band counts are equal)
    win = 2 * R + 1 if SB == B else int(max(np.unique(in_band[mask[:, j]]).size for j in range(H)))
    g_win = win
    if P.type_split:
        mask &= in_type[:, None] == (h_slot[None, :] % NT)
    pre, post = np.where(mask)
    D = P.n_taps                                          # synapses tap-major: tap k = block k
    g = SimpleNamespace(pre=np.concatenate([pre + k * N for k in range(D)]).astype(np.int32),
                        post=np.tile(post, D).astype(np.int32),
                        topo=np.tile(topo[pre, post], D).astype(np.float64))

    w0 = P.wmax * g.topo
    col = np.bincount(g.post, weights=w0, minlength=H)
    g.w_init = w0 * np.where(col > 0, P.cap_exc / np.maximum(col, 1e-300), 1.0)[g.post]
    g.pre_ptr, g.pre_ids = _csr(g.pre, N * D)
    g.post_ptr, g.post_ids = _csr(g.post, H)

    if P.inhibition:
        dh = _band_dist(h_band[:, None], h_band[None, :], P.wrap, B) * (SB / B)
        overlap = np.maximum(0, win - dh)
        jac = np.where(overlap > 0, overlap / (win + dh), 0.0)
        mh = (overlap > 0) & ~np.eye(H, dtype=bool)
        hp, hq = np.where(mh)
        w_hh = np.zeros((H, H))
        w_hh[hp, hq] = np.random.RandomState(42).uniform(0.01, 0.02, size=len(hp))
    else:
        hp = hq = np.zeros(0, dtype=np.int64)
        jac = np.zeros((H, H))
        w_hh = np.zeros((H, H))
    g.hpre, g.hpost = hp.astype(np.int32), hq.astype(np.int32)
    g.jac = jac[hp, hq].astype(np.float64)
    g.w_inh_init = w_hh[hp, hq].astype(np.float64)
    g.hpre_ptr, g.hpre_ids = _csr(g.hpre, H)
    g.hpost_ptr, g.hpost_ids = _csr(g.hpost, H)

    # Fingerprint image gather: in_idx[k * NT + t, o, j] = virtual pre neuron (tap k, type t) at
    # band offset o of hidden j's band; N * D (-> 0) where there is no synapse (off the edge, or
    # type_split). Without taps: (NT, win, H) as before.
    if SB == B:
        offs = np.arange(-R, R + 1)
        src_band = h_band[None, :] + offs[:, None]
    else:   # offset o = o-th source band of the window, window centred on the hidden band
        src_band = np.rint(np.arange(win)[:, None] - (win - 1) / 2
                           + (h_band[None, :] + .5) * SB / B - .5).astype(np.int64)
    if P.wrap:
        src_band = src_band % B
    ok = (src_band >= 0) & (src_band < SB)
    in_idx = np.stack([np.where(ok, k * N + src_band * NT + t, N * D)
                       for k in range(D) for t in range(NT)])
    conn = np.zeros((N * D + 1, H), dtype=bool)
    conn[g.pre, g.post] = True
    j_row = np.broadcast_to(np.arange(H), in_idx.shape)
    g.in_idx = np.where(conn[in_idx, j_row], in_idx, N * D).astype(np.int64)
    g.j_row = np.ascontiguousarray(j_row)
    g.win = g_win
    return g

# ═══════════════════════════════════════════════════════════════════════════════
# Kernel
# ═══════════════════════════════════════════════════════════════════════════════

@njit(cache=True, nogil=True)
def _segment(I, T, g0, snap_on, use_rast, rast_ptr, rast_ids, plastic, rec_rast, out_ptr, out_ids,
             delays,
             v_in, a_in, last_in, v_h, vth, tr, buf_ids, buf_n,
             X, R2, Y, O2, Xh, Yh, w, w_inh, wf,
             pre_ptr, pre_ids, post_ptr, post_ids, syn_pre, syn_post, topo,
             hpre_ptr, hpre_ids, hpost_ptr, hpost_ids, ih_pre, ih_post, jac,
             cin, chid, fin, fhid, frame_ms, rec,
             snap_sum, snap_n, snap_sq, snap_isum,
             dm, da, kc, beta, vth_in, refrac,
             dh_, dvth, vth_rest, vth_jump, dtr, noise_sd,
             dX, dR2, dY, dO2, apre, apost, a3pre, a3post, wmax, wmin,
             apre_i, apost_i, wimax, cap_e, cap_i, norm_dt, norm_fixed, wlo, whi, mu, Xbar, Ybar, dbar, cen):
    """Simulate T steps of input I (N, T); clock = g0 + t. Mutates every state array.
    If rec: per-neuron counts into cin/chid and frame counts into fin/fhid.
    use_rast: input spikes at step t are rast_ids[rast_ptr[t]:rast_ptr[t+1]] (the input LIF
    layer is skipped). wlo / whi: per-synapse weight bounds (= wmin / wmax*topo unless anchor mode); mu: exponent of
    the soft-bound factors. plastic=False: no weight change. rec_rast: hidden spikes -> out_ptr/out_ids.
    delays: tap delays (steps); the input spikes of step t - delays[k] act at step t as the
    virtual pre neurons k * N + i (buf_ids / buf_n: ring buffer of the last len(buf_n) steps)."""
    N = v_in.shape[0]
    NV = X.shape[0]
    D = delays.shape[0]
    L = buf_n.shape[0]
    H = v_h.shape[0]
    K = w.shape[0]
    M = w_inh.shape[0]
    spk_in = np.empty(N, dtype=np.int32)
    spk_v = np.empty(NV, dtype=np.int32)
    spk_h = np.empty(H, dtype=np.int32)
    colsum = np.empty(H)
    anc = np.empty(H)
    for t in range(T):
        g = g0 + t
        # -- event-driven traces: exact decay to this step --
        for i in range(NV):
            X[i] *= dX
            R2[i] *= dR2
        for j in range(H):
            Y[j] *= dY
            O2[j] *= dO2
            Xh[j] *= dX
            Yh[j] *= dY
        if cen != 0:
            for i in range(NV):
                Xbar[i] += dbar * (X[i] - Xbar[i])
            for j in range(H):
                Ybar[j] += dbar * (Y[j] - Ybar[j])
        # -- state update (Euler; Euler-Maruyama for the hidden noise) --
        if not use_rast:
            for i in range(N):
                vi = v_in[i]
                v_in[i] = vi + dm * (-vi - a_in[i]) + kc * I[i, t]
                a_in[i] -= da * a_in[i]
        for j in range(H):
            v_h[j] += -dh_ * v_h[j] + noise_sd * np.random.standard_normal()
            vth[j] -= dvth * (vth[j] - vth_rest)
            tr[j] -= dtr * tr[j]
        # -- thresholds --
        ns = 0
        if use_rast:
            for p in range(rast_ptr[t], rast_ptr[t + 1]):
                spk_in[ns] = rast_ids[p]
                ns += 1
        else:
            for i in range(N):
                if v_in[i] > vth_in and (g - last_in[i]) >= refrac:
                    spk_in[ns] = i
                    ns += 1
        # -- delay taps: this step's input spikes into the ring buffer, then the arrivals --
        sl = g % L
        for q in range(ns):
            buf_ids[sl, q] = spk_in[q]
        buf_n[sl] = ns
        nv = 0
        for k in range(D):
            sk = (g - delays[k]) % L
            for q in range(buf_n[sk]):
                spk_v[nv] = k * N + buf_ids[sk, q]
                nv += 1
        nh = 0
        for j in range(H):
            if v_h[j] > vth[j]:
                spk_h[nh] = j
                nh += 1
        # -- on_pre pathways (excitatory, then inhibitory: they commute) --
        for q in range(nv):
            i = spk_v[q]
            for p in range(pre_ptr[i], pre_ptr[i + 1]):
                s = pre_ids[p]
                j = syn_post[s]
                v_h[j] += (w[s] + wf[s]) * (1.0 - tr[j])      # wf: fixed part (0 unless set)
                if plastic and cen == 0:
                    lo = wlo[s]
                    fd = w[s] - lo
                    if mu != 1.0:
                        fd = fd ** mu
                    nw = w[s] + topo[s] * (apost * Y[j] + a3post * Y[j] * R2[i]) * fd
                    hi = whi[s]
                    w[s] = lo if nw < lo else (hi if nw > hi else nw)
                elif plastic:
                    lo = wlo[s]
                    hi = whi[s]
                    yc = Y[j] - Ybar[j]
                    dw = topo[s] * (apost * yc + a3post * yc * R2[i])
                    f = (w[s] - lo) if dw < 0.0 else (hi - w[s])
                    if mu != 1.0:
                        f = max(f, 0.0) ** mu
                    nw = w[s] + dw * f
                    w[s] = lo if nw < lo else (hi if nw > hi else nw)
            X[i] += 1.0
            R2[i] += 1.0
        for q in range(nh):
            h = spk_h[q]
            for p in range(hpre_ptr[h], hpre_ptr[h + 1]):
                m = hpre_ids[p]
                k = ih_post[m]
                v_h[k] -= w_inh[m] * (1.0 - tr[k])
                if plastic:
                    nw = w_inh[m] + apost_i * jac[m] * Yh[k] * w_inh[m]
                    hi = wimax * jac[m]
                    w_inh[m] = 0.0 if nw < 0.0 else (hi if nw > hi else nw)
            Xh[h] += 1.0
        # -- on_post pathways --
        for q in range(nh):
            j = spk_h[q]
            if plastic:
                for p in range(post_ptr[j], post_ptr[j + 1]):
                    s = post_ids[p]
                    i = syn_pre[s]
                    hi = whi[s]
                    lo = wlo[s]
                    if cen == 0:
                        fp = hi - w[s]
                        if mu != 1.0:
                            fp = fp ** mu
                        nw = w[s] + topo[s] * (apre * X[i] + a3pre * X[i] * O2[j]) * fp
                    else:
                        xc = X[i] - Xbar[i]
                        dw = topo[s] * (apre * xc + a3pre * xc * O2[j])
                        f = (hi - w[s]) if dw > 0.0 else (w[s] - lo)
                        if mu != 1.0:
                            f = max(f, 0.0) ** mu
                        nw = w[s] + dw * f
                    w[s] = lo if nw < lo else (hi if nw > hi else nw)
            Y[j] += 1.0
            O2[j] += 1.0
            if plastic:
                for p in range(hpost_ptr[j], hpost_ptr[j + 1]):
                    m = hpost_ids[p]
                    h = ih_pre[m]
                    hi = wimax * jac[m]
                    nw = w_inh[m] + apre_i * jac[m] * Xh[h] * (hi - w_inh[m])
                    w_inh[m] = 0.0 if nw < 0.0 else (hi if nw > hi else nw)
            Yh[j] += 1.0
        # -- resets --
        if not use_rast:
            for q in range(ns):
                i = spk_in[q]
                v_in[i] = 0.0
                a_in[i] += beta
                last_in[i] = g
        for q in range(nh):
            j = spk_h[q]
            v_h[j] = 0.0
            vth[j] += vth_jump
            tr[j] = 1.0
        if rec_rast:
            for q in range(nh):
                out_ids[out_ptr[t] + q] = spk_h[q]
            out_ptr[t + 1] = out_ptr[t] + nh
        if rec:
            b = t // frame_ms
            for q in range(ns):
                cin[spk_in[q]] += 1
                fin[spk_in[q], b] += 1
            for q in range(nh):
                chid[spk_h[q]] += 1
                fhid[spk_h[q], b] += 1
        # -- normalisation (when='end'), then snapshot --
        if plastic and g % norm_dt == 0 and norm_fixed == 2:     # zero-sum around the anchor
            for j in range(H):
                colsum[j] = 0.0
                anc[j] = 0.0
            for s in range(K):
                colsum[syn_post[s]] += w[s]
                anc[syn_post[s]] += wf[s]
            for s in range(K):
                j = syn_post[s]
                nw = w[s] - wf[s] * colsum[j] / anc[j]
                lo, hi = wlo[s], whi[s]
                w[s] = lo if nw < lo else (hi if nw > hi else nw)
        elif plastic and g % norm_dt == 0 and norm_fixed != 3:
            for j in range(H):
                colsum[j] = 0.0
            for s in range(K):
                colsum[syn_post[s]] += w[s]
            for s in range(K):
                c = colsum[syn_post[s]]
                if c > cap_e or (norm_fixed != 0 and c > 0.0):
                    nw = w[s] * cap_e / c
                    lo, hi = wlo[s], whi[s]
                    w[s] = lo if nw < lo else (hi if nw > hi else nw)
            if M > 0:
                for j in range(H):
                    colsum[j] = 0.0
                for m in range(M):
                    colsum[ih_post[m]] += w_inh[m]
                for m in range(M):
                    c = colsum[ih_post[m]]
                    if c > cap_i:
                        nw = w_inh[m] * cap_i / c
                        hi = wimax * jac[m]
                        w_inh[m] = 0.0 if nw < 0.0 else (hi if nw > hi else nw)
        if snap_on and g % norm_dt == 0:
            for s in range(K):
                snap_sum[s] += w[s]
                snap_sq[s] += w[s] * w[s]
            for m in range(M):
                snap_isum[m] += w_inh[m]
            snap_n[0] += 1


@njit(cache=True)
def _seed(s):
    np.random.seed(s)

# ═══════════════════════════════════════════════════════════════════════════════
# Driver
# ═══════════════════════════════════════════════════════════════════════════════

class Network:
    """Build once per (variant, process); call run(I, seed) per clip."""

    def __init__(self, P):
        self.P = P
        self.g = build_geometry(P)

    def run(self, I, seed, frame_ms=50, w_init=None, w_inh_init=None, raster=None, plastic=True,
            record=False, n_epochs=None):
        """I: (n_in, T) float input current for ONE pass of the clip, or None with
        raster=(ptr, ids, T): the source layer's recorded spikes, replayed every pass.
        Returns dict(w (K,), w_last (K,), w_inh (M,), in_counts, hid_counts, in_frames,
        hid_frames[, raster]) with counts / frames / raster over the FINAL epoch only."""
        P, g = self.P, self.g
        if raster is None:
            I = np.ascontiguousarray(I, dtype=np.float32)
            N, T = I.shape
            rp, ri = np.zeros(1, np.int64), np.zeros(1, np.int32)
        else:
            rp, ri, T = raster
            rp, ri, N = np.ascontiguousarray(rp, np.int64), np.ascontiguousarray(ri, np.int32), P.n_in
            I = np.zeros((N, 1), np.float32)
        assert N == P.n_in, f"input has {N} rows, network expects {P.n_in}"
        H = P.n_hidden
        n_epochs = P.n_epochs if n_epochs is None else n_epochs
        _seed(int(seed) & 0x7FFFFFFF)

        w = (g.w_init if w_init is None else w_init).astype(np.float64).copy()
        w_inh = (g.w_inh_init if w_inh_init is None else w_inh_init).astype(np.float64).copy()
        op = np.zeros(T + 1, np.int64)
        oi = np.zeros(T * H if record else 1, np.int32)
        nb = -(-T // frame_ms)
        cin = np.zeros(N, np.int64); chid = np.zeros(H, np.int64)
        fin = np.zeros((N, nb), np.int32); fhid = np.zeros((H, nb), np.int32)
        snap_sum = np.zeros_like(w); snap_n = np.zeros(1, np.int64); snap_sq = np.zeros_like(w)
        snap_isum = np.zeros_like(w_inh)
        wf = getattr(g, "w_fixed", None)         # lab_03: optional non-plastic synapse per pair
        wf = np.zeros_like(w) if wf is None else np.ascontiguousarray(wf, np.float64)

        NV, L = P.n_pre, max(P.delays) + 1
        delays = np.array(P.delays, np.int64)

        def fresh():
            return (np.zeros(N), np.zeros(N), np.full(N, -10 ** 9, np.int64),
                    np.zeros(H), np.full(H, P.vth_rest), np.zeros(H),
                    np.zeros((L, N), np.int32), np.zeros(L, np.int64),
                    np.zeros(NV), np.zeros(NV), np.zeros(H), np.zeros(H),
                    np.zeros(H), np.zeros(H))

        consts = (1.0 / P.tau_m, 1.0 / P.tau_a, 1.0 / P.tau_current, P.beta, P.v_th_in,
                  int(P.refrac), 1.0 / P.tau_h, 1.0 / P.tau_vth, P.vth_rest, P.vth_jump,
                  1.0 / P.tau_r, P.sigma_noise * math.sqrt(1e-3),
                  math.exp(-1.0 / P.taupre), math.exp(-1.0 / P.tau_x),
                  math.exp(-1.0 / P.taupost), math.exp(-1.0 / P.tau_y),
                  P.apre, P.apost, P.a3pre, P.a3post, P.wmax, P.wmin,
                  P.apre_inh, P.apost_inh, P.w_inh_center, P.cap_exc, P.norm_limit_inh,
                  int(P.norm_dt), int(P.norm_fixed))
        whi = getattr(g, "w_hi", None)
        whi = P.wmax * g.topo if whi is None else whi
        wlo = getattr(g, "w_lo", None)
        wlo = np.full(len(g.topo), float(P.wmin)) if wlo is None else wlo
        Xbar, Ybar = np.zeros(NV), np.zeros(H)      # lab_12: running trace means, kept across passes
        consts = consts + (np.ascontiguousarray(wlo, np.float64), np.ascontiguousarray(whi, np.float64),
                           float(P.mu), Xbar, Ybar, 1.0 - math.exp(-1.0 / P.tau_bar), int(P.cen))
        syn = (g.pre_ptr, g.pre_ids, g.post_ptr, g.post_ids, g.pre, g.post, g.topo,
               g.hpre_ptr, g.hpre_ids, g.hpost_ptr, g.hpost_ids, g.hpre, g.hpost, g.jac)

        def play(e):
            if P.pass_order == "cutshuf" and raster is None:
                n = int(P.n_cut)
                if n <= 1:
                    return I, T
                rng = np.random.default_rng([int(seed) & 0x7FFFFFFF, e, 11])
                cuts = np.sort(rng.choice(np.arange(1, T), size=min(n - 1, T - 1), replace=False))
                bounds = np.concatenate([[0], cuts, [T]])
                order = rng.permutation(len(bounds) - 1)
                return np.ascontiguousarray(np.concatenate([I[:, bounds[k]:bounds[k + 1]] for k in order], 1)), T
            if P.pass_order in ("same", "cutshuf") or e == 0 or raster is not None:
                return I, T
            rng = np.random.default_rng([int(seed) & 0x7FFFFFFF, e, 7])
            if P.pass_order == "perm3":
                cut = [0, T // 3, 2 * T // 3, T]
                return np.ascontiguousarray(np.concatenate([I[:, cut[k]:cut[k + 1]] for k in rng.permutation(3)], 1)), T
            if P.pass_order == "rot":
                c = int(rng.integers(1, T))
                return np.ascontiguousarray(np.concatenate([I[:, c:], I[:, :c]], 1)), T
            if P.pass_order == "crop":
                L = max(1, int(round(P.crop_frac * T)))
                s0 = int(rng.integers(0, T - L + 1))
                return np.ascontiguousarray(I[:, s0:s0 + L]), L
            raise ValueError(P.pass_order)

        state = fresh()
        w_pass = np.zeros((n_epochs, len(w)), np.float32) if P.snap_pass else None
        for e in range(n_epochs):
            if P.mode == "reset" and e > 0:
                state = fresh()
            g0 = 0 if P.mode == "reset" else e * T
            last = e == n_epochs - 1
            snap_on = plastic and P.readout == "snapmean" and e >= P.snap_from
            I_e, T_e = play(e)
            if P.mode != "reset":
                assert T_e == T, "crop needs reset mode"
            if P.snap_pass and plastic:
                ps = (np.zeros_like(w), np.zeros(1, np.int64), np.zeros_like(w), np.zeros_like(w_inh))
                _segment(I_e, T_e, g0, True, raster is not None, rp, ri, plastic, record and last, op, oi,
                         delays, *state, w, w_inh, wf, *syn,
                         cin, chid, fin, fhid, frame_ms, last, *ps, *consts)
                w_pass[e] = ps[0] / max(int(ps[1][0]), 1)
                if snap_on:
                    snap_sum += ps[0]; snap_n += ps[1]; snap_sq += ps[2]; snap_isum += ps[3]
                continue
            if int(P.snap_seg) > 0 and last and snap_on and raster is None and not record:
                ns_ = int(P.snap_seg)
                nd = int(P.norm_dt)
                cuts = [0] + [int(round(T_e * k / ns_ / nd)) * nd for k in range(1, ns_)] + [T_e]
                w_seg = np.zeros((ns_, len(w)), np.float32)
                for k in range(ns_):
                    a, b = cuts[k], cuts[k + 1]
                    ps = (np.zeros_like(w), np.zeros(1, np.int64), np.zeros_like(w), np.zeros_like(w_inh))
                    fin_c = np.zeros((N, -(-(b - a) // frame_ms)), np.int32)
                    fhid_c = np.zeros((H, fin_c.shape[1]), np.int32)
                    _segment(np.ascontiguousarray(I_e[:, a:b]), b - a, g0 + a, True, False, rp, ri, plastic, False,
                             op, oi, delays, *state, w, w_inh, wf, *syn,
                             cin, chid, fin_c, fhid_c, frame_ms, last, *ps, *consts)
                    o = a // frame_ms
                    fin[:, o:o + fin_c.shape[1]] += fin_c[:, :fin.shape[1] - o]
                    fhid[:, o:o + fhid_c.shape[1]] += fhid_c[:, :fhid.shape[1] - o]
                    w_seg[k] = ps[0] / max(int(ps[1][0]), 1)
                    snap_sum += ps[0]; snap_n += ps[1]; snap_sq += ps[2]; snap_isum += ps[3]
                continue
            _segment(I_e, T_e, g0, snap_on, raster is not None, rp, ri, plastic, record and last, op, oi,
                     delays, *state, w, w_inh, wf, *syn,
                     cin, chid, fin, fhid, frame_ms, last, snap_sum, snap_n, snap_sq, snap_isum, *consts)

        w_out = snap_sum / snap_n[0] if (P.readout == "snapmean" and snap_n[0] > 0) else w
        if P.readout == "snapmean" and snap_n[0] > 0:     # lab_05 idea 3: spread of the snapshots
            w_std = np.sqrt(np.maximum(snap_sq / snap_n[0] - w_out * w_out, 0.0))
        else:
            w_std = np.zeros_like(w)
        # lab_06: hidden->hidden weights averaged over the same snapshots (= w_inh when not snapmean)
        w_inh_mean = snap_isum / snap_n[0] if (P.readout == "snapmean" and snap_n[0] > 0) else w_inh
        out = dict(w=w_out, w_last=w, w_std=w_std, w_inh=w_inh, w_inh_mean=w_inh_mean, in_counts=cin, hid_counts=chid,
                   in_frames=fin, hid_frames=fhid, T=T_e)      # T_e: length of the last pass (= T unless crop)
        if w_pass is not None:
            out["w_pass"] = w_pass
        if int(P.snap_seg) > 0 and plastic and raster is None and not record:
            out["w_seg"] = w_seg
        if record:
            out["raster"] = (op, oi[:op[-1]].copy(), T)
        return out

    def dense(self, w):
        """(n_pre, H): rows k * n_in + i = tap k of input neuron i."""
        out = np.zeros((self.P.n_pre, self.P.n_hidden), dtype=np.float32)
        out[self.g.pre, self.g.post] = w
        return out


def calibrate_exc_scale(P_kwargs, currents, target_hz, seed=0, lo=0.25, hi=32.0, iters=7,
                        log=print):
    """exc_scale so the mean final-epoch hidden rate over `currents` hits target_hz
    (geometric bisection, as cochleagram_zca20/fp_core.calibrate_drive). An entry of `currents`
    may also be a recorded raster (ptr, ids, T) for a stacked layer."""
    step = [0]

    def rate(k):
        net = Network(make_params(**{**P_kwargs, "exc_scale": k}))
        hz = [(net.run(None, seed + n, raster=I) if isinstance(I, tuple) else net.run(I, seed + n))
              ["hid_counts"].mean() * 1000.0 / (I[2] if isinstance(I, tuple) else I.shape[1])
              for n, I in enumerate(currents)]
        step[0] += 1
        log(f"[drive] step {step[0]}: exc_scale {k:.4f} -> {np.mean(hz):.2f} Hz")
        return float(np.mean(hz))

    r_lo, r_hi = rate(lo), rate(hi)
    if not r_lo < target_hz < r_hi:
        k = lo if target_hz <= r_lo else hi
        log(f"[drive] target {target_hz} Hz outside [{r_lo:.2f}, {r_hi:.2f}] -> exc_scale {k}")
        return k, (r_lo if k == lo else r_hi)
    for _ in range(iters):
        mid = math.sqrt(lo * hi)
        r = rate(mid)
        if r < target_hz:
            lo, r_lo = mid, r
        else:
            hi, r_hi = mid, r
    f = (target_hz - r_lo) / max(r_hi - r_lo, 1e-9)
    k = math.exp(math.log(lo) + f * (math.log(hi) - math.log(lo)))
    r = rate(k)
    log(f"[drive] exc_scale {k:.3f} -> hidden {r:.2f} Hz (target {target_hz})")
    return k, r

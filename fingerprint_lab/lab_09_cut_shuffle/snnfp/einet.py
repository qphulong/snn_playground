"""einet.py — lab_07: one kernel for experiments B and C.

B: per-neuron hidden parameters (membrane tau_h, resting threshold, ...), drawn once from a fixed seed.
C: a recurrent hidden population of excitatory (E) and inhibitory (I) neurons with random connectivity;
   input reaches only some hidden neurons; EVERY synapse = fixed part + plastic part (STDP on the plastic part).

Same input layer, neuron model, schedule and readout as network.py (Brian2 step order: state update ->
thresholds -> on_pre (input synapses, then recurrent) -> on_post (input, then recurrent; traces read before
their increment) -> resets -> normalisation -> snapshot).

Synapses
  input -> hidden j : plastic w (triplet STDP, as network.py with topo 1) + fixed wf; v_j += (w + wf)(1 - tr_j)
  hidden h -> k     : plastic wr + fixed wfr, sign s_m = +1 (h excitatory) or -1 (h inhibitory);
                      v_k += s_m (wr + wfr)(1 - tr_k)
     rule per synapse (rcls): 0 = fixed only (no plasticity)
                              1 = excitatory triplet STDP (pre traces of h; amplitudes P.rec_apre ... if set,
                                  else the input synapses' P.apre ...):  on_pre  wr += (apost Y_k + a3post Y_k R2h_h)(wr - wmin)
                                                                              on_post wr += (apre Xh_h + a3pre Xh_h O2_k)(rmax - wr)
                              2 = inhibitory STDP (lab_06 lateral rule):     on_pre  wr += apost_i Y_k wr
                                                                              on_post wr += apre_i Xh_h (rmax - wr)
     rmax_m = upper bound per synapse.
Normalisation every norm_dt ms (plastic parts only): per post neuron, the plastic input weights are scaled down
to cap_in[j] when their sum exceeds it; recurrent plastic weights per (post neuron, class 1 / 2) to cap_r1[k],
cap_r2[k] in the same way.
Per-neuron hidden arrays: tau_h, tau_vth, vth_rest, vth_jump.

Readout (snapmean from snap_from): w (input plastic), wr (recurrent plastic); counts / frames of the final pass.
EINetwork.from_fullwta(net) builds the exact F_sparse24 network (all-to-all fixed inhibition = class-0 synapses
with sign -1); test_einet.py checks it reproduces fullwta.FullWTANetwork bit for bit.
"""
import math
from types import SimpleNamespace

import numpy as np
from numba import njit

from .network import _csr, _seed


@njit(cache=True, nogil=True)
def _segment(I, T, g0, snap_on, plastic, rec, frame_ms,
             v_in, a_in, last_in, v_h, vth, tr, X, R2, Y, O2, Xh, R2h,
             w, wf, pre_ptr, pre_ids, post_ptr, post_ids, syn_pre, syn_post, cap_in,
             wr, wfr, rsign, rcls, rmax, rpre_ptr, rpre_ids, rpost_ptr, rpost_ids, r_pre, r_post, cap_r1, cap_r2,
             dh, dvth, vrest, vjump,
             cin, chid, fin, fhid, snap_w, snap_r, snap_n,
             dm, da, kc, beta, vth_in, refrac, dtr, noise_sd,
             dX, dR2, dY, dO2, apre, apost, a3pre, a3post, wmax, wmin, apre_i, apost_i, norm_dt,
             apre_r, apost_r, a3pre_r, a3post_r):
    N = v_in.shape[0]
    H = v_h.shape[0]
    K = w.shape[0]
    M = wr.shape[0]
    spk_in = np.empty(N, dtype=np.int32)
    spk_h = np.empty(H, dtype=np.int32)
    cs = np.empty(H)
    cs2 = np.empty(H)
    for t in range(T):
        g = g0 + t
        for i in range(N):
            X[i] *= dX
            R2[i] *= dR2
        for j in range(H):
            Y[j] *= dY
            O2[j] *= dO2
            Xh[j] *= dX
            R2h[j] *= dR2
        for i in range(N):
            vi = v_in[i]
            v_in[i] = vi + dm * (-vi - a_in[i]) + kc * I[i, t]
            a_in[i] -= da * a_in[i]
        for j in range(H):
            v_h[j] += -dh[j] * v_h[j] + noise_sd * np.random.standard_normal()
            vth[j] -= dvth[j] * (vth[j] - vrest[j])
            tr[j] -= dtr * tr[j]
        ns = 0
        for i in range(N):
            if v_in[i] > vth_in and (g - last_in[i]) >= refrac:
                spk_in[ns] = i
                ns += 1
        nh = 0
        for j in range(H):
            if v_h[j] > vth[j]:
                spk_h[nh] = j
                nh += 1
        # -- on_pre: input synapses --
        for q in range(ns):
            i = spk_in[q]
            for p in range(pre_ptr[i], pre_ptr[i + 1]):
                s = pre_ids[p]
                j = syn_post[s]
                v_h[j] += (w[s] + wf[s]) * (1.0 - tr[j])
                if plastic:
                    nw = w[s] + 1.0 * (apost * Y[j] + a3post * Y[j] * R2[i]) * (w[s] - wmin)
                    hi = wmax * 1.0
                    w[s] = wmin if nw < wmin else (hi if nw > hi else nw)
            X[i] += 1.0
            R2[i] += 1.0
        # -- on_pre: recurrent synapses --
        for q in range(nh):
            h = spk_h[q]
            for p in range(rpre_ptr[h], rpre_ptr[h + 1]):
                m = rpre_ids[p]
                k = r_post[m]
                v_h[k] += rsign[m] * (wr[m] + wfr[m]) * (1.0 - tr[k])
                if plastic:
                    c = rcls[m]
                    if c == 1:
                        nw = wr[m] + (apost_r * Y[k] + a3post_r * Y[k] * R2h[h]) * (wr[m] - wmin)
                        wr[m] = wmin if nw < wmin else (rmax[m] if nw > rmax[m] else nw)
                    elif c == 2:
                        nw = wr[m] + apost_i * Y[k] * wr[m]
                        wr[m] = 0.0 if nw < 0.0 else (rmax[m] if nw > rmax[m] else nw)
            Xh[h] += 1.0
            R2h[h] += 1.0
        # -- on_post --
        for q in range(nh):
            j = spk_h[q]
            if plastic:
                for p in range(post_ptr[j], post_ptr[j + 1]):
                    s = post_ids[p]
                    i = syn_pre[s]
                    hi = wmax * 1.0
                    nw = w[s] + 1.0 * (apre * X[i] + a3pre * X[i] * O2[j]) * (hi - w[s])
                    w[s] = wmin if nw < wmin else (hi if nw > hi else nw)
                for p in range(rpost_ptr[j], rpost_ptr[j + 1]):
                    m = rpost_ids[p]
                    c = rcls[m]
                    h = r_pre[m]
                    if c == 1:
                        nw = wr[m] + (apre_r * Xh[h] + a3pre_r * Xh[h] * O2[j]) * (rmax[m] - wr[m])
                        wr[m] = wmin if nw < wmin else (rmax[m] if nw > rmax[m] else nw)
                    elif c == 2:
                        nw = wr[m] + apre_i * Xh[h] * (rmax[m] - wr[m])
                        wr[m] = 0.0 if nw < 0.0 else (rmax[m] if nw > rmax[m] else nw)
            Y[j] += 1.0
            O2[j] += 1.0
        # -- resets --
        for q in range(ns):
            i = spk_in[q]
            v_in[i] = 0.0
            a_in[i] += beta
            last_in[i] = g
        for q in range(nh):
            j = spk_h[q]
            v_h[j] = 0.0
            vth[j] += vjump[j]
            tr[j] = 1.0
        if rec:
            b = t // frame_ms
            for q in range(ns):
                cin[spk_in[q]] += 1
                fin[spk_in[q], b] += 1
            for q in range(nh):
                chid[spk_h[q]] += 1
                fhid[spk_h[q], b] += 1
        # -- normalisation of the plastic parts --
        if plastic and g % norm_dt == 0:
            for j in range(H):
                cs[j] = 0.0
            for s in range(K):
                cs[syn_post[s]] += w[s]
            for s in range(K):
                c = cs[syn_post[s]]
                cap = cap_in[syn_post[s]]
                if c > cap:
                    nw = w[s] * cap / c
                    hi = wmax * 1.0
                    w[s] = wmin if nw < wmin else (hi if nw > hi else nw)
            if M > 0:
                for j in range(H):
                    cs[j] = 0.0
                    cs2[j] = 0.0
                for m in range(M):
                    if rcls[m] == 1:
                        cs[r_post[m]] += wr[m]
                    elif rcls[m] == 2:
                        cs2[r_post[m]] += wr[m]
                for m in range(M):
                    k = r_post[m]
                    if rcls[m] == 1 and cs[k] > cap_r1[k]:
                        wr[m] = wr[m] * cap_r1[k] / cs[k]
                    elif rcls[m] == 2 and cs2[k] > cap_r2[k]:
                        wr[m] = wr[m] * cap_r2[k] / cs2[k]
        if snap_on and g % norm_dt == 0:
            for s in range(K):
                snap_w[s] += w[s]
            for m in range(M):
                snap_r[m] += wr[m]
            snap_n[0] += 1


class EINetwork:
    """P: the params namespace of make_full_params (input layer, STDP constants, schedule).
    g: SimpleNamespace with
       pre, post (K,) input synapses; w_init (K,) plastic start; w_fixed (K,); cap_in (H,)
       r_pre, r_post (M,) recurrent synapses; rsign, rcls (M,); wr_init, wr_fixed, rmax (M,); cap_r1, cap_r2 (H,)
       tau_h, tau_vth, vth_rest, vth_jump (H,); is_inh (H,) bool."""

    def __init__(self, P, g):
        self.P, self.g = P, g
        H = len(g.tau_h)
        g.pre_ptr, g.pre_ids = _csr(g.pre, P.n_in)
        g.post_ptr, g.post_ids = _csr(g.post, H)
        g.rpre_ptr, g.rpre_ids = _csr(g.r_pre, H)
        g.rpost_ptr, g.rpost_ids = _csr(g.r_post, H)
        P.n_hidden = H

    @classmethod
    def from_fullwta(cls, net, tau_h=None, vth_rest=None):
        """The exact network of fullwta.FullWTANetwork `net` (optionally with per-neuron tau_h / vth_rest = B)."""
        P, f = net.P, net.g
        H = P.n_hidden
        assert P.mode == "reset" and P.norm_fixed == 0 and P.apre_inh == 0.0 and P.apost_inh == 0.0
        g = SimpleNamespace(
            pre=f.pre.astype(np.int32), post=f.post.astype(np.int32), w_init=f.w_init.astype(np.float64),
            w_fixed=getattr(f, "w_fixed", np.zeros_like(f.w_init)).astype(np.float64),
            cap_in=np.full(H, P.cap_exc),
            r_pre=f.hpre.astype(np.int32), r_post=f.hpost.astype(np.int32),
            rsign=np.full(len(f.hpre), -1.0), rcls=np.zeros(len(f.hpre), np.int32),
            wr_init=np.zeros(len(f.hpre)), wr_fixed=f.w_inh_init.astype(np.float64), rmax=np.zeros(len(f.hpre)),
            cap_r1=np.zeros(H), cap_r2=np.zeros(H),
            tau_h=np.full(H, P.tau_h) if tau_h is None else np.asarray(tau_h, np.float64),
            tau_vth=np.full(H, P.tau_vth), vth_rest=np.full(H, P.vth_rest) if vth_rest is None
            else np.asarray(vth_rest, np.float64),
            vth_jump=np.full(H, P.vth_jump), is_inh=np.zeros(H, bool))
        return cls(P, g)

    def run(self, I, seed, frame_ms=50, plastic=True, n_epochs=None):
        P, g = self.P, self.g
        I = np.ascontiguousarray(I, dtype=np.float32)
        N, T = I.shape
        assert N == P.n_in
        H = P.n_hidden
        n_epochs = P.n_epochs if n_epochs is None else n_epochs
        _seed(int(seed) & 0x7FFFFFFF)
        w = g.w_init.astype(np.float64).copy()
        wr = g.wr_init.astype(np.float64).copy()
        nb = -(-T // frame_ms)
        cin = np.zeros(N, np.int64); chid = np.zeros(H, np.int64)
        fin = np.zeros((N, nb), np.int32); fhid = np.zeros((H, nb), np.int32)
        snap_w = np.zeros_like(w); snap_r = np.zeros_like(wr); snap_n = np.zeros(1, np.int64)
        dh = 1.0 / g.tau_h; dvth = 1.0 / g.tau_vth
        vrest = g.vth_rest.astype(np.float64); vjump = g.vth_jump.astype(np.float64)

        def fresh():
            return (np.zeros(N), np.zeros(N), np.full(N, -10 ** 9, np.int64),
                    np.zeros(H), vrest.copy(), np.zeros(H),
                    np.zeros(N), np.zeros(N), np.zeros(H), np.zeros(H), np.zeros(H), np.zeros(H))

        consts = (1.0 / P.tau_m, 1.0 / P.tau_a, 1.0 / P.tau_current, P.beta, P.v_th_in, int(P.refrac),
                  1.0 / P.tau_r, P.sigma_noise * math.sqrt(1e-3),
                  math.exp(-1.0 / P.taupre), math.exp(-1.0 / P.tau_x),
                  math.exp(-1.0 / P.taupost), math.exp(-1.0 / P.tau_y),
                  P.apre, P.apost, P.a3pre, P.a3post, P.wmax, P.wmin, P.apre_inh, P.apost_inh, int(P.norm_dt),
                  *(getattr(P, 'rec_' + k, getattr(P, k)) for k in ('apre', 'apost', 'a3pre', 'a3post')))
        syn = (g.w_fixed, g.pre_ptr, g.pre_ids, g.post_ptr, g.post_ids, g.pre, g.post, g.cap_in)
        rsyn = (g.wr_fixed, g.rsign.astype(np.float64), g.rcls.astype(np.int32), g.rmax.astype(np.float64),
                g.rpre_ptr, g.rpre_ids, g.rpost_ptr, g.rpost_ids, g.r_pre, g.r_post,
                g.cap_r1.astype(np.float64), g.cap_r2.astype(np.float64))
        state = fresh()
        for e in range(n_epochs):
            if P.mode == "reset" and e > 0:
                state = fresh()
            g0 = 0 if P.mode == "reset" else e * T
            last = e == n_epochs - 1
            snap_on = plastic and P.readout == "snapmean" and e >= P.snap_from
            _segment(I, T, g0, snap_on, plastic, last, frame_ms, *state, w, *syn, wr, *rsyn,
                     dh, dvth, vrest, vjump, cin, chid, fin, fhid, snap_w, snap_r, snap_n, *consts)
        snap = P.readout == "snapmean" and snap_n[0] > 0
        return dict(w=snap_w / snap_n[0] if snap else w, w_last=w, wr=snap_r / snap_n[0] if snap else wr,
                    wr_last=wr, in_counts=cin, hid_counts=chid, in_frames=fin, hid_frames=fhid, T=T)

    def dense(self, w):
        out = np.zeros((self.P.n_in, self.P.n_hidden), np.float32)
        out[self.g.pre, self.g.post] = w
        return out

    def dense_r(self, wr):
        H = self.P.n_hidden
        out = np.zeros((H, H), np.float32)
        out[self.g.r_pre, self.g.r_post] = wr
        return out


# ═══════════════════════════════════════════════════════════════════════════════
# Experiment C: E/I recurrent network builder
# ═══════════════════════════════════════════════════════════════════════════════

def build_ei(P, n_e=96, n_i=24, in_frac=0.5, in_to_i=False, k=8, weak=0.05, alpha=0.75,
             p_ee=0.1, p_ei=0.2, p_ie=0.4, p_ii=0.4, r_ee=1.0, r_ei=1.0, j_ie=12.0, j_ii=12.0,
             plastic_rec=True, seed=0, n_in=80):
    """C network on the params P (make_full_params; P.cap_exc = full input budget per neuron, before the split).
    Hidden 0..n_e-1 excitatory, n_e..n_e+n_i-1 inhibitory. A random in_frac of the E neurons (and all I neurons
    if in_to_i) get input with the F_sparse pattern (k strong inputs at 1, the rest at weak). Recurrent pairs
    (pre != post) connected with probability p_<pre><post> (e/i), every synapse value 1 before normalisation.
    Budgets per post neuron (fixed + plastic, split alpha / 1 - alpha, each column-normalised):
      input    : cap_exc (as F_sparse24);
      E -> post: r_ee * cap_exc (post E) or r_ei * cap_exc (post I);
      I -> post: j_ie (post E) or j_ii (post I), absolute.
    Plastic rule: E-pre synapses class 1 (excitatory triplet), I-pre class 2 (inhibitory); plastic_rec=False makes
    every recurrent synapse fixed only (the whole budget fixed). Upper bound of a plastic synapse = its class's
    plastic budget at that post neuron (only the budget binds, as for the input synapses)."""
    rng = np.random.RandomState(seed)
    H = n_e + n_i
    is_inh = np.zeros(H, bool); is_inh[n_e:] = True
    cap = P.cap_exc
    # -- input synapses --
    n_rx = int(round(in_frac * n_e))
    recv = np.sort(rng.choice(n_e, n_rx, replace=False))
    if in_to_i:
        recv = np.concatenate([recv, np.arange(n_e, H)])
    pre, post, pat = [], [], []
    for j in recv:
        strong = rng.choice(n_in, k, replace=False)
        v = np.full(n_in, weak); v[strong] = 1.0
        pre.append(np.arange(n_in)); post.append(np.full(n_in, j)); pat.append(v)
    pre, post, pat = np.concatenate(pre), np.concatenate(post), np.concatenate(pat)
    col = np.bincount(post, weights=pat, minlength=H)
    w_init = pat * ((1 - alpha) * cap / col[post])
    w_fixed = pat * (alpha * cap / col[post])
    cap_in = np.where(np.bincount(post, minlength=H) > 0, (1 - alpha) * cap, 0.0)
    # -- recurrent synapses --
    prob = np.empty((H, H))
    prob[np.ix_(~is_inh, ~is_inh)] = p_ee
    prob[np.ix_(~is_inh, is_inh)] = p_ei
    prob[np.ix_(is_inh, ~is_inh)] = p_ie
    prob[np.ix_(is_inh, is_inh)] = p_ii
    np.fill_diagonal(prob, 0.0)
    conn = rng.uniform(size=(H, H)) < prob
    r_pre, r_post = np.where(conn)
    pre_inh = is_inh[r_pre]
    rsign = np.where(pre_inh, -1.0, 1.0)
    budget = np.where(pre_inh, np.where(is_inh[r_post], j_ii, j_ie),
                      np.where(is_inh[r_post], r_ei * cap, r_ee * cap))
    key = r_post * 2 + pre_inh                                   # (post, class)
    n_key = np.bincount(key, minlength=2 * H)[key]
    share = budget / n_key                                       # equal start per synapse in a (post, class)
    a = alpha if plastic_rec else 1.0
    wr_fixed = a * share
    wr_init = (1 - a) * share
    rcls = np.where(plastic_rec, np.where(pre_inh, 2, 1), 0).astype(np.int32)
    tot_e = np.zeros(H); tot_i = np.zeros(H)
    np.add.at(tot_e, r_post[~pre_inh], (1 - a) * share[~pre_inh])
    np.add.at(tot_i, r_post[pre_inh], (1 - a) * share[pre_inh])
    rmax = np.where(pre_inh, tot_i[r_post], tot_e[r_post])
    g = SimpleNamespace(pre=pre.astype(np.int32), post=post.astype(np.int32), w_init=w_init, w_fixed=w_fixed,
                        cap_in=cap_in, r_pre=r_pre.astype(np.int32), r_post=r_post.astype(np.int32),
                        rsign=rsign, rcls=rcls, wr_init=wr_init, wr_fixed=wr_fixed, rmax=rmax,
                        cap_r1=tot_e, cap_r2=tot_i,
                        tau_h=np.full(H, P.tau_h), tau_vth=np.full(H, P.tau_vth),
                        vth_rest=np.full(H, P.vth_rest), vth_jump=np.full(H, P.vth_jump), is_inh=is_inh,
                        receives=np.isin(np.arange(H), recv))
    return EINetwork(P, g)


def het_params(H, tau_h=None, vth_rest=None, seed=100):
    """Experiment B: per-neuron values from a fixed seed. tau_h=(lo, hi) log-uniform ms; vth_rest=(lo, hi) uniform."""
    rng = np.random.RandomState(seed)
    th = None if tau_h is None else np.exp(rng.uniform(np.log(tau_h[0]), np.log(tau_h[1]), H))
    vr = None if vth_rest is None else rng.uniform(vth_rest[0], vth_rest[1], H)
    return th, vr

"""validate_brian2.py — check the numba network against a Brian2 build of the same equations.

For each version in variants.VERSIONS_TO_VALIDATE it encodes one real clip, runs the numba
kernel and the Brian2 reference on the identical input current with the hidden noise
switched off (sigma_noise = 0, so both are deterministic), and compares spike counts and
learned weights. Also times both. Writes results/validate_brian2.json.

Usage (repo root or this dir):  python validate_brian2.py
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from snnfp import audio, encoders as E, network as NW, variants as V   # noqa: E402

from brian2 import (NeuronGroup, Synapses, SpikeMonitor, TimedArray, Network,   # noqa: E402
                    network_operation, defaultclock, prefs, ms, second, BrianLogger)

prefs.codegen.target = "cython"
BrianLogger.suppress_name("method_choice")
prefs.logging.console_log_level = "ERROR"

CLIP = os.path.join(HERE, "..", "..", "datasets/vox1/dev_06/id11185/qvtO6iHq_Ko/00006.m4a")
CLIP_MS = 2000


def brian2_run(P, g, I):
    """Same model in Brian2 (namespaces as fingerprint_sweep/_fp_sweep_core.py)."""
    defaultclock.dt = 1 * ms
    N, H, T = P.n_in, P.n_hidden, I.shape[1]
    G_in = NeuronGroup(N, """dv/dt = (-v - a) / tau_m + I_timed(t, i) / tau_current : 1
                             da/dt = -a / tau_a : 1""",
                       threshold="v > v_th_in", reset="v=0; a+=beta",
                       refractory=P.refrac * ms, method="euler",
                       namespace=dict(tau_m=P.tau_m * ms, tau_a=P.tau_a * ms,
                                      tau_current=P.tau_current * ms, v_th_in=P.v_th_in,
                                      beta=P.beta))
    G_h = NeuronGroup(H, """dv/dt = -v / tau_h + sigma_noise * xi : 1
                            dvth/dt = -(vth - vth_rest) / tau_vth : 1
                            dtrace_r/dt = -trace_r / tau_r : 1""",
                      threshold="v > vth", reset="v=0; vth=vth+vth_jump; trace_r=1",
                      method="euler",
                      namespace=dict(tau_h=P.tau_h * ms, tau_vth=P.tau_vth * ms,
                                     tau_r=P.tau_r * ms, vth_rest=P.vth_rest,
                                     vth_jump=P.vth_jump,
                                     sigma_noise=P.sigma_noise * second ** -0.5))
    S = Synapses(G_in, G_h, model="""w : 1
        dapre/dt = -apre / taupre : 1 (event-driven)
        dapost/dt = -apost / taupost : 1 (event-driven)
        dr1/dt = -r1 / taupre : 1 (event-driven)
        dr2/dt = -r2 / tau_x : 1 (event-driven)
        do1/dt = -o1 / taupost : 1 (event-driven)
        do2/dt = -o2 / tau_y : 1 (event-driven)
        wmax_syn : 1
        Apre_syn : 1
        Apost_syn : 1
        A3pre_syn : 1
        A3post_syn : 1""",
        on_pre="""v_post += w * (1 - trace_r_post)
        apre += Apre_syn
        w = clip(w + apost*(w-wmin) + A3post_syn*o1*r2*(w-wmin), wmin, wmax_syn)
        r1 += 1
        r2 += 1""",
        on_post="""apost += Apost_syn
        w = clip(w + apre*(wmax_syn-w) + A3pre_syn*r1*o2*(wmax_syn-w), wmin, wmax_syn)
        o1 += 1
        o2 += 1""",
        namespace=dict(taupre=P.taupre * ms, taupost=P.taupost * ms, tau_x=P.tau_x * ms,
                       tau_y=P.tau_y * ms, wmin=P.wmin))
    S.connect(i=g.pre, j=g.post)
    si, sj = np.array(S.i), np.array(S.j)
    assert (si == g.pre).all() and (sj == g.post).all()
    S.wmax_syn = P.wmax * g.topo
    S.Apre_syn = P.apre * g.topo
    S.Apost_syn = P.apost * g.topo
    S.A3pre_syn = P.a3pre * g.topo
    S.A3post_syn = P.a3post * g.topo
    objs = [G_in, G_h, S]
    Sh = None
    if P.inhibition:
        Sh = Synapses(G_h, G_h, model="""w_inh : 1
            dapre_inh/dt = -apre_inh / taupre : 1 (event-driven)
            dapost_inh/dt = -apost_inh / taupost : 1 (event-driven)
            wmax_inh_syn : 1
            Apre_inh_syn : 1
            Apost_inh_syn : 1""",
            on_pre="""v_post -= w_inh * (1 - trace_r_post)
            apre_inh += Apre_inh_syn
            w_inh = clip(w_inh + apost_inh*(w_inh-0), 0, wmax_inh_syn)""",
            on_post="""apost_inh += Apost_inh_syn
            w_inh = clip(w_inh + apre_inh*(wmax_inh_syn-w_inh), 0, wmax_inh_syn)""",
            namespace=dict(taupre=P.taupre * ms, taupost=P.taupost * ms))
        Sh.connect(i=g.hpre, j=g.hpost)
        Sh.wmax_inh_syn = P.w_inh_center * g.jac
        Sh.Apre_inh_syn = P.apre_inh * g.jac
        Sh.Apost_inh_syn = P.apost_inh * g.jac
        objs.append(Sh)
    mi, mh = SpikeMonitor(G_in), SpikeMonitor(G_h)
    wmax_a = P.wmax * g.topo
    state = {"snap": [], "on": False}

    @network_operation(dt=P.norm_dt * ms, when="end")
    def norm():
        w = np.array(S.w)
        cs = np.bincount(sj, weights=w, minlength=H)
        S.w[:] = np.clip(w * np.where(cs > P.cap_exc, P.cap_exc / cs, 1.0)[sj], P.wmin, wmax_a)
        if Sh is not None:
            hj = np.array(Sh.j)
            wi = np.array(Sh.w_inh)
            ci = np.bincount(hj, weights=wi, minlength=H)
            Sh.w_inh[:] = np.clip(wi * np.where(ci > P.norm_limit_inh, P.norm_limit_inh / ci,
                                                1.0)[hj], 0, P.w_inh_center * g.jac)
        if state["on"]:
            state["snap"].append(np.array(S.w))

    net = Network(*objs, mi, mh, norm)
    G_h.vth = P.vth_rest
    net.store("init")
    w_cur, w_inh_cur = g.w_init.copy(), g.w_inh_init.copy()
    if P.mode == "continuous":
        net.restore("init")
        G_in.namespace["I_timed"] = TimedArray(np.tile(I, (1, P.n_epochs)).T.astype(float),
                                               dt=1 * ms)
        S.w = w_cur
        if Sh is not None:
            Sh.w_inh = w_inh_cur
        state["on"] = P.readout == "snapmean"            # not used by any continuous version
        net.run(P.n_epochs * T * ms)
        t0 = (P.n_epochs - 1) * T
        ic = np.bincount(np.array(mi.i)[np.array(mi.t / ms) >= t0], minlength=N)
        hc = np.bincount(np.array(mh.i)[np.array(mh.t / ms) >= t0], minlength=H)
        w_out = np.array(S.w)
    else:
        for e in range(P.n_epochs):
            net.restore("init")
            G_in.namespace["I_timed"] = TimedArray(I.T.astype(float), dt=1 * ms)
            S.w = w_cur
            if Sh is not None:
                Sh.w_inh = w_inh_cur
            state["on"] = P.readout == "snapmean" and e >= P.snap_from
            net.run(T * ms)
            w_cur = np.array(S.w)
            if Sh is not None:
                w_inh_cur = np.array(Sh.w_inh)
        ic, hc = np.array(mi.count), np.array(mh.count)
        w_out = np.mean(state["snap"], axis=0) if state["snap"] else w_cur
    return w_out, ic, hc


def main():
    sig = audio.load(CLIP, max_ms=CLIP_MS)
    fb = E.filterbank(sig)
    out = {}
    for name in V.VERSIONS_TO_VALIDATE:
        spec = V.get(name)
        P = NW.make_params(**{**spec["net"], "sigma_noise": 0.0})
        if spec["encoder"] == "gamma":
            I = E.gamma_current(E.gamma_features(sig, fb), spec["gains"],
                                np.random.default_rng(0))
        else:   # zca20: a quick calibration on this one clip is enough for an equivalence test
            cal = E.calibrate_zca([sig], log=lambda *a: None)
            I = E.zca_current(E.zca_features(sig, cal, fb), cal["gains"],
                              np.random.default_rng(0))
            P = NW.make_params(**{**spec["net"], "sigma_noise": 0.0, "exc_scale": 2.77})
        net = NW.Network(P)
        net.run(I, 0)                                   # JIT warm-up
        t0 = time.time(); r = net.run(I, 0); t_nb = time.time() - t0
        t0 = time.time(); wb, icb, hcb = brian2_run(P, net.g, I); t_b2 = time.time() - t0
        wn = r["w"]
        res = dict(
            in_counts_equal=bool((icb == r["in_counts"]).all()),
            in_spikes=int(icb.sum()),
            hid_spikes_brian2=int(hcb.sum()), hid_spikes_numba=int(r["hid_counts"].sum()),
            hid_count_corr=float(np.corrcoef(hcb, r["hid_counts"])[0, 1]),
            w_max_abs_diff=float(np.abs(wb - wn).max()),
            w_corr=float(np.corrcoef(wb, wn)[0, 1]),
            w_rel_diff=float(np.linalg.norm(wb - wn) / np.linalg.norm(wb)),
            sec_numba=t_nb, sec_brian2=t_b2, speedup=t_b2 / max(t_nb, 1e-9))
        out[name] = res
        print(name, json.dumps(res, indent=1), flush=True)
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    json.dump(out, open(os.path.join(HERE, "results", "validate_brian2.json"), "w"), indent=1)


if __name__ == "__main__":
    main()

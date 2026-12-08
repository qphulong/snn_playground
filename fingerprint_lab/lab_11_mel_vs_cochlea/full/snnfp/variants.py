"""variants.py — every network version screened here, and the two picked for full scale.

A version = encoder + encoder gains + network parameters (+ optional hidden-rate matching).
Family A ("old tonotopic"): gammatone encoder, 64 channels.
Family B: cochleagram_zca20 encoder, 20 bands x ON/OFF.
"""

# ── Family A anchors ──────────────────────────────────────────────────────────
# Round 1 network (be_ann_w_fingerprints/prepare_fingerprints.ipynb == train.py @ 2ea4702):
# the extractor behind the paper's +0.021 weight result. network.DEFAULTS already equal it.
A_R1REF = dict(family="A", encoder="gamma",
               gains=dict(sust=0.3, onset=2.25, phase=0.45),
               net=dict(), rate_match=None)

# fingerprint_sweep champion (closed 2026-09-03, EER 0.4042 -> 0.3330 on its probe).
_SWEEP_DYN = dict(tau_a=40.0, beta=3.5, tau_h=150.0, tau_vth=60.0, vth_jump=1.0,
                  apre=0.008, apost=-0.0096, norm_limit_inh=0.40, norm_dt=25)
A_CHAMP = dict(family="A", encoder="gamma",
               gains=dict(sust=1.0, onset=3.0),
               net=dict(n_types=2, hpb=2, R=5, wrap=True, mode="continuous", n_epochs=2,
                        readout="final", vth_rest=0.45, **_SWEEP_DYN),
               rate_match=None)

# ── Family B anchor ───────────────────────────────────────────────────────────
# cochleagram_zca20 `r5` (Round 4b: most identity in the weights), Round 1 dynamics,
# hidden drive calibrated to 5 Hz.
B_R5 = dict(family="B", encoder="zca20", gains=None,
            net=dict(n_bands=20, n_types=4, hpb=4, R=5, wrap=False),
            rate_match=5.0)


def _over(base, gains=None, rate_match="keep", **net):
    out = dict(base)
    out["net"] = {**base["net"], **net}
    if gains is not None:
        out["gains"] = gains
    if rate_match != "keep":
        out["rate_match"] = rate_match
    return out


VERSIONS = {
    # ── anchors ──
    "A_r1ref": A_R1REF,
    "A_champ": A_CHAMP,
    "B_r5": B_R5,

    # ── Family A, one factor vs A_champ ──
    # the sweep's statistical tie, better on every secondary metric (its promotion pick)
    "A_nexc": _over(A_CHAMP, vth_rest=0.35, norm_limit_exc=1.5),
    # low and high channels are not neighbours: drop the circular wrap
    "A_nowrap": _over(A_CHAMP, wrap=False),
    # receptive-field width (zca20 Round 4b: wider -> more identity in the weights)
    "A_r3": _over(A_CHAMP, R=3),
    "A_r8": _over(A_CHAMP, R=8),
    "A_r11": _over(A_CHAMP, R=11),
    # more exposure (structural learning finishes by epoch 3-4 on train.py)
    "A_e4": _over(A_CHAMP, n_epochs=4),
    # read the weights as the mean over the final epoch instead of one end-point draw
    "A_snap": _over(A_CHAMP, readout="snapmean", snap_from=1),
    # the two independent wins combined
    "A_nexc_nowrap": _over(A_CHAMP, vth_rest=0.35, norm_limit_exc=1.5, wrap=False),
    # nexc + the weight-averaging readout (A_snap: best weights-only EER, same cost)
    "A_nexc_snap": _over(A_CHAMP, vth_rest=0.35, norm_limit_exc=1.5, readout="snapmean",
                         snap_from=1),
    # attribution: Round 1 network with the champion's radius
    "A_r1ref_r5": _over(A_R1REF, R=5),

    # ── Family B, one factor vs B_r5 ──
    "B_r3": _over(B_R5, R=3),
    "B_r7": _over(B_R5, R=7),
    "B_r10": _over(B_R5, R=10),
    # the gammatone sweep's tuned dynamics + continuous 2-epoch schedule, on zca20 input
    "B_r5_dyn": _over(B_R5, mode="continuous", n_epochs=2, readout="final", vth_rest=0.45,
                      **_SWEEP_DYN),
    # B_r5_dyn read as the mean over its final epoch (the A_snap readout)
    "B_r5_dyn_snap": _over(B_R5, mode="continuous", n_epochs=2, readout="snapmean", snap_from=1,
                           vth_rest=0.45, **_SWEEP_DYN),
    # half the hidden cells (cell count did not matter in Round 4b) -> cheaper
    "B_r5_h40": _over(B_R5, hpb=2),
    # half the epochs of the reset schedule -> 2x cheaper
    "B_r5_e4": _over(B_R5, n_epochs=4, snap_from=2),
}

# ── The two picks for full scale (DIARY.md Entry 1) ──────────────────────────
# A: champion + lower resting threshold / larger excitatory budget + weights averaged over the
#    final epoch. Best on every reader; its weights alone beat its rates under the MLP reader.
VERSIONS["A_final"] = VERSIONS["A_nexc_snap"]
# B: zca20 r5 with half the hidden cells. Best under the attention frame reader (the planned
#    backend) and the MLP reader; 2x cheaper than B_r5.
VERSIONS["B_final"] = VERSIONS["B_r5_h40"]

# ── lab_01 experiment 1: hidden firing rate (B_final, only the rate target changes) ──
# B_hz5 == B_final (reproduction check). The target is hit by scaling the excitatory drive.
for _hz in (1, 2, 3, 5, 7, 10, 14, 20, 28, 40):
    VERSIONS[f"B_hz{_hz}"] = _over(VERSIONS["B_final"], rate_match=float(_hz))

# wave 2 (after wave 1: peak at 14-20 Hz hidden)
VERSIONS["B_hz17"] = _over(VERSIONS["B_final"], rate_match=17.0)
VERSIONS["B_hz24"] = _over(VERSIONS["B_final"], rate_match=24.0)
# input-layer rate (B_final: 5.3 Hz) at 14 Hz hidden; the hidden drive is recalibrated after it
for _in in (2.5, 10, 20):
    VERSIONS[f"B_hz14_in{_in:g}"] = dict(_over(VERSIONS["B_final"], rate_match=14.0), in_hz=float(_in))
# wave 3 (input 20 Hz best so far, at the top of the range): extend input, vary hidden at input 20
for _in in (30, 40):
    VERSIONS[f"B_hz14_in{_in}"] = dict(_over(VERSIONS["B_final"], rate_match=14.0), in_hz=float(_in))
for _hz in (10, 20):
    VERSIONS[f"B_hz{_hz}_in20"] = dict(_over(VERSIONS["B_final"], rate_match=float(_hz)), in_hz=20.0)
# learning amount: every STDP rate scaled, so 5 Hz learns ~as much as 14 Hz (x14/5) and back
_LR = ("apre", "apost", "a3pre", "a3post", "apre_inh", "apost_inh")
_D = dict(apre=0.004, apost=-0.0048, a3pre=0.004, a3post=-0.002, apre_inh=0.004, apost_inh=-0.0048)
VERSIONS["B_hz5_lrx2.8"] = _over(VERSIONS["B_final"], **{k: _D[k] * 2.8 for k in _LR})
VERSIONS["B_hz14_lrx0.36"] = _over(VERSIONS["B_hz14"], **{k: _D[k] / 2.8 for k in _LR})
# rate vs weight budget: 14 Hz reached by the resting threshold at B_final's exc_scale (2.605)
VERSIONS["B_hz14_vth"] = dict(_over(VERSIONS["B_final"], rate_match=14.0), rate_via="vth_rest",
                              exc_scale_fixed=2.6051131554907054)

# wave 3b: rate reached via the threshold (wave 2: >= the budget route) + 20 Hz input
VERSIONS["B_hz14_in20_vth"] = dict(VERSIONS["B_hz14_vth"], in_hz=20.0)

VERSIONS_TO_VALIDATE = ["A_r1ref", "A_champ", "B_r5"]


def get(name):
    return VERSIONS[name]

# ── lab_02 experiment 2: a second STDP layer on top of B_hz20_in20 ──
# L1 = B_hz20_in20 unchanged. Heads on the frozen L1's recorded spikes, 10 bands, radius 3 L1 bands,
# each calibrated to 20 Hz on its own. Both heads come out of the same run (same L1, same raster).
_L2 = [dict(name="l2x4", net=dict(n_bands=10, hpb=4, R=3), rate_match=20.0),
       dict(name="l2x2", net=dict(n_bands=10, hpb=2, R=3), rate_match=20.0)]
VERSIONS["B2_hz20"] = dict(VERSIONS["B_hz20_in20"], l2=_L2)
# control: one layer reaching about as many input bands as L2 (radius 8 -> 15 bands), no depth
VERSIONS["B_hz20_in20_r8"] = dict(_over(VERSIONS["B_final"], rate_match=20.0, R=8), in_hz=20.0)

# ── lab_02 experiment 3: delay taps on L1 (B_hz20_in20 otherwise unchanged) ──
# Every input->hidden pair gets one synapse per tap; tap k arrives d_k ms after the input spike.
# The zca20 input is framed at 25 ms / 10 ms, so the taps span the frame scale, not pitch periods.
# Input and hidden rates recalibrated to 20 / 20 Hz (the taps share one weight budget per neuron).
VERSIONS["B_dly4_hz20"] = dict(_over(VERSIONS["B_final"], rate_match=20.0, delays=(0, 20, 40, 80)),
                               in_hz=20.0)

# ── lab_03: fully connected soft-WTA with data-free sparse fixed routing (lab_03_sound_types v_sparse) ──
# 80 inputs -> 24 hidden, every pair = fixed synapse (75% of the excitatory budget; per hidden neuron
# 8 random inputs strong, 72 weak; seed 0) + plastic triplet-STDP synapse (25%, start = the same
# pattern; the fingerprint). Fixed all-to-all inhibition 1.0, no inhibitory STDP. Slow threshold
# (tau 2 s, jump 0.05). Excitatory STDP amplitudes x0.25, 16 passes, snapmean from pass 8.
# Input 20 Hz (zca20 + in_gain, as B_hz20_in20), hidden 20 Hz (exc_scale).
from .network import DEFAULTS as _D   # noqa: E402
VERSIONS["F_sparse24"] = dict(
    family="F", encoder="zca20", gains=None, in_hz=20.0, rate_match=20.0,
    net=dict(tau_vth=2000.0, vth_jump=0.05, n_epochs=16, snap_from=8,
             **{k: _D[k] * 0.25 for k in ("apre", "apost", "a3pre", "a3post")}),
    full=dict(H=24, inh=1.0, alpha=0.75, fixed="sparse", k=8, weak=0.05, seed=0))

# ── lab_04: three independent F_sparse24 networks (F_sparse24x3 = F_sparse24 + the two below, inhibition only inside each) ──
# Each is F_sparse24 with another random routing draw; the fingerprints are joined in ann_backend.py --join.
# Seed 0 is the existing F_sparse24 run. Same input, same labels, own exc_scale.
for _s in (1, 2):
    VERSIONS[f"F_sparse24_s{_s}"] = dict(VERSIONS["F_sparse24"],
                                         full=dict(VERSIONS["F_sparse24"]["full"], seed=_s))

# ── lab_05: one network of 120 hidden neurons (screen run sp120, routing seed 0). Total inhibition held at about 23
# (inh = 23 / (H - 1) = 0.1933, as 1.0 x 23 for F_sparse24). Everything else = F_sparse24. Fingerprint 120 x 80.
VERSIONS["F_sparse120"] = dict(VERSIONS["F_sparse24"],
                               full=dict(VERSIONS["F_sparse24"]["full"], H=120, inh=0.1933))

# ── lab_09: the 2-pass fingerprint (lab_08_pass_protocol: 2 passes, snapmean over pass 2 = n_epochs 2, snap_from 1, tied
# 16 passes on the screen trio). P2_s0/1/2 = F_sparse24 / _s1 / _s2 with only the pass count changed; exc_scale fixed at
# lab_08's 30 s values (passes 1-2 are then identical to lab_08's first two passes).
for _s, _src in ((0, "F_sparse24"), (1, "F_sparse24_s1"), (2, "F_sparse24_s2")):
    VERSIONS[f"P2_s{_s}"] = dict(VERSIONS[_src], net=dict(VERSIONS[_src]["net"], n_epochs=2, snap_from=1))

# ── lab_11: the 2-pass fingerprint on the mel20 front end. P2M_s0/1/2 = P2_s0/1/2 exactly (network, passes, routing);
# the front end comes from the calibration json (zca.front = "mel20"), exc_scale / in_gain calibrated for mel.
for _s in range(3):
    VERSIONS[f"P2M_s{_s}"] = dict(VERSIONS[f"P2_s{_s}"])

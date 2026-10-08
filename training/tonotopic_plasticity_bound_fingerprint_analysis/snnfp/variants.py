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

VERSIONS_TO_VALIDATE = ["A_r1ref", "A_champ", "B_r5"]


def get(name):
    return VERSIONS[name]

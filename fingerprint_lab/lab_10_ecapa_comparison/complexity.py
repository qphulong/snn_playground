"""complexity.py — lab_10 step 1 (local): size, operations and wall time of S (lab_09 B) vs ECAPA (E1 / E3).

  python complexity.py [--n 8]      -> results/complexity.json + printed table

Option A (2026-12-07): also times cochlea_fast.zca_features (same encoder, faster code: numba filterbank with frame
power fused in) and checks on every window that its drive and the 3 networks' fingerprints equal the original's.

Everything on THIS machine's CPU with 1 thread (OMP/MKL/torch), on the same --n VoxCeleb1 30 s windows (dev_07,
lab_09's eval rows: --per-session 2 --window 6; only full 30 s windows are timed).
S per window: decode (ffmpeg / soundfile, joined pieces) -> cochlea (64-channel gammatone filterbank, the cost) ->
  rest of the encoder (frame power, 20 bands, dB, ZCA, ON/OFF, 1 ms) -> current (gains + noise) -> 3 networks x
  2 passes (P2_s0/1/2) -> backend forward (lab_09 v113 AttnNet, 72 tokens).
ECAPA per window: decode -> log-mel (torchaudio, the recipe) -> ECAPA forward on 3000 frames (c1024 = E1, small = E3).
Operations:
  ECAPA encoder / S backend: torch FlopCounterMode (MAC = FLOP / 2) on the real input shape.
  Front ends: analytic counts (stated in the json).
  SNN: counted from the real spikes of these windows: per pass, input spikes x 24 hidden targets (synaptic events
       in->hid), hidden spikes x 23 (inhibition), STDP weight updates (pre spike: 24, post spike: 80), and the
       clock-driven neuron updates (80 input + 24 hidden per network per ms).
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import json
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
torch.set_num_threads(1)
from snnfp import audio, encoders as E, extract as X, variants as V   # noqa: E402
import fullscale as FS                                                # noqa: E402
import ecapa10 as EC                                                  # noqa: E402
import features10 as F10                                              # noqa: E402
import cochlea_fast as CF                                             # noqa: E402

BACKEND_CKPT = os.path.join(HERE, "..", "lab_09_fullscale_2pass", "leak_data", "backend",
                            "v113_best_P2_s0_join3_pse2.pt")
VOX1 = os.path.join(HERE, "..", "..", "datasets", "vox1", "dev_07")


def tic():
    return time.perf_counter()


def macs(model, *x):
    from torch.utils.flop_counter import FlopCounterMode
    with FlopCounterMode(display=False) as fc, torch.no_grad():
        model(*x)
    return fc.get_total_flops() / 2


def load_cal(v):
    c = json.load(open(os.path.join(HERE, "calibration", "exc_p2", f"calibration_{v}.json")))
    return dict(mu=np.array(c["zca"]["mu"]), W=np.array(c["zca"]["W"]), gains=c["zca"]["gains"],
                in_gain=c.get("in_gain")), c["exc_scale"]


def backend():
    from ann_backend import AttnNet
    ck = torch.load(BACKEND_CKPT, map_location="cpu", weights_only=False)
    a = ck["args"]
    ex = X.Extractor(V.get("P2_s0"), load_cal("P2_s0")[0])
    H = 72
    in_idx = np.ascontiguousarray(np.broadcast_to(ex.in_idx[..., :1], (*ex.in_idx.shape[:-1], H)))
    net = AttnNet(in_idx, 80, H, 1, a["d"], a["layers"], a["heads"])
    net.load_state_dict(ck["net"])
    net.eval()
    trainable = sum(p.numel() for p in net.parameters())
    return net, trainable, ck["aam"]["W"].numel()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=8, help="30 s windows to time")
    a = ap.parse_args()
    ents = [e for e in FS.enumerate_shard(VOX1, 2, 6) if len(e["paths"]) == 6]
    sigs, t_dec = [], []
    for e in ents:
        t0 = tic()
        s = FS.load_entry(e, 8000)
        if s is not None and len(s) >= 29.5 * 16000:
            t_dec.append(tic() - t0)
            sigs.append((e, s))
        if len(sigs) == a.n:
            break
    secs = np.array([len(s) / 16000 for _, s in sigs])
    print(f"{len(sigs)} windows, {secs.mean():.2f} s each; decode {np.mean(t_dec):.3f} s per window")

    # ── S: encoder + 3 networks x 2 passes ──
    vers = ["P2_s0", "P2_s1", "P2_s2"]
    exs = [X.Extractor(V.get(v), *load_cal(v)) for v in vers]
    exs[0].fingerprint(exs[0].current(exs[0].features(sigs[0][1][:16000 * 3]), 0), 0)   # JIT warm-up
    for ex in exs[1:]:
        ex.fingerprint(ex.current(exs[0].features(sigs[0][1][:16000 * 3]), 0), 0)
    T = dict(cochlea=[], enc_rest=[], current=[], snn=[], backend=[])
    CF.zca_features(sigs[0][1][:16000 * 3], exs[0].cal)                                  # JIT warm-up
    T_fast, eq = [], dict(drive_max_abs_diff=[], drive_values_differing=[], fingerprints_identical=[])
    spk = dict(in_=[], hid=[])
    net, bw, aam_w = backend()
    fps = []
    for e, s in sigs:
        t0 = tic(); fb = E.filterbank(s); T["cochlea"].append(tic() - t0)
        t0 = tic(); D = E.zca_features(s, exs[0].cal, fb); T["enc_rest"].append(tic() - t0)
        seed = X.label_seed(e["label"])
        t0 = tic(); I = exs[0].current(D, seed); T["current"].append(tic() - t0)
        t0 = tic(); fp = [ex.fingerprint(I, seed) for ex in exs]; T["snn"].append(tic() - t0)
        spk["in_"].append(fp[0]["in_counts"].sum() * 1000.0 / fp[0]["T"])          # input spikes / s (final pass)
        spk["hid"].append(sum(f["hid_counts"].sum() for f in fp) * 1000.0 / fp[0]["T"])   # all 72 hidden, / s
        fps.append(fp)
        t0 = tic(); D2 = CF.zca_features(s, exs[0].cal); T_fast.append(tic() - t0)
        fp2 = [ex.fingerprint(ex.current(D2, seed), seed) for ex in exs]
        eq["drive_max_abs_diff"].append(float(np.abs(D - D2).max()))
        eq["drive_values_differing"].append(int((D != D2).sum()))
        eq["fingerprints_identical"].append(all(np.array_equal(a[k], b[k]) for a, b in zip(fp, fp2)
                                                for k in a if isinstance(a[k], np.ndarray)))
        T_s = fp[0]["T"] / 1000.0
        w = torch.from_numpy(np.concatenate([f["weights"] for f in fp], -1)[None].astype(np.float32))
        ir = torch.from_numpy(np.log1p(fp[0]["in_counts"] / T_s)[None].astype(np.float32))
        hr = torch.from_numpy(np.log1p(np.concatenate([f["hid_counts"] for f in fp]) / T_s)[None].astype(np.float32))
        t0 = tic()
        with torch.no_grad():
            net(w, ir, hr)
        T["backend"].append(tic() - t0)
    b_macs = macs(net, w, ir, hr)
    in_s, hid_s = float(np.mean(spk["in_"])), float(np.mean(spk["hid"]))
    H, NIN, NNET, PASSES = 24, 80, 3, 2
    per_pass = dict(syn_in_to_hid=in_s * H * NNET, syn_inhibition=hid_s * (H - 1),
                    stdp_updates=in_s * H * NNET + hid_s * NIN,
                    neuron_updates=1000.0 * (NIN + H * NNET))       # 1 ms clock; input layer shared by the 3 networks
    snn_ops_s = {k: v * PASSES for k, v in per_pass.items()}
    coch_macs = E.N_CH * 4 * 5 * 16000                              # 4 cascaded biquads (5 MAC) per channel per sample
    enc_rest = E.N_CH * 400 * 100 + 20 * 20 * 100 + 40 * 1000 * 2   # frame power, ZCA, ON/OFF + 1 ms interpolation
    S = dict(
        weights_backprop=bw, weights_aam_training_only=aam_w,
        weights_no_labels=NNET * NIN * H,
        weights_fixed=dict(routing=NNET * NIN * H, inhibition=NNET * H * (H - 1),
                           cochlea_coefficients=E.N_CH * (4 * 5 + 1), zca=20 * 20 + 20, input_gains=2),
        front_end_macs_per_s=dict(cochlea=coch_macs, rest=enc_rest),
        snn_events_per_s=snn_ops_s, snn_events_per_s_total=float(sum(snn_ops_s.values())),
        input_spikes_per_s=in_s, hidden_spikes_per_s_all_72=hid_s,
        backend_macs_per_embedding=b_macs,
        time_s_per_30s_window={"decode": float(np.mean(t_dec)), **{k: float(np.mean(v)) for k, v in T.items()}},
        option_a=dict(module="cochlea_fast.zca_features (replaces cochlea + enc_rest)",
                      time_s_per_30s_window=float(np.mean(T_fast)), check=eq))

    # ── ECAPA: log-mel + forward ──
    out = dict(windows=len(sigs), window_s=float(secs.mean()), threads=1, S=S, ecapa={})
    t_mel = []
    for _, s in sigs:
        t0 = tic(); m = F10.logmel(s); t_mel.append(tic() - t0)
    for arch in ("c1024", "small"):
        kw = EC.ARCH["c1024"] if arch == "c1024" else EC.small_arch()
        m_ = EC.ECAPA_TDNN(**kw).eval()
        x = torch.randn(1, 80, 3000)
        with torch.no_grad():
            m_(x)
            ts = []
            for _ in range(3):
                t0 = tic(); m_(x); ts.append(tic() - t0)
        out["ecapa"][arch] = dict(arch=kw, weights_backprop=EC.n_trainable(m_), weights_aam_training_only=6112 * 192,
                                  weights_no_labels=0, weights_fixed="mel filterbank 80 x 257 (+ Hamming 400)",
                                  encoder_macs_per_s=macs(m_, x) / 30.0, front_end_macs_per_s=EC.mel_front_macs_per_s(),
                                  time_s_per_30s_window=dict(decode=float(np.mean(t_dec)), logmel=float(np.mean(t_mel)),
                                                             encoder=float(np.median(ts))))
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    json.dump(out, open(os.path.join(HERE, "results", "complexity.json"), "w"), indent=1)

    E1, E3 = out["ecapa"]["c1024"], out["ecapa"]["small"]
    f = lambda x: f"{x:,.0f}"   # noqa: E731
    print("\n| | S (SNN + backend) | E1 ECAPA C=1024 | E3 ECAPA small |\n|---|---|---|---|")
    print(f"| backprop weights | {f(S['weights_backprop'])} (backend) | {f(E1['weights_backprop'])} | {f(E3['weights_backprop'])} |")
    print(f"| no-label (STDP) weights | {f(S['weights_no_labels'])} | 0 | 0 |")
    print(f"| AAM classifier (training only) | {f(S['weights_aam_training_only'])} | {f(E1['weights_aam_training_only'])} | {f(E3['weights_aam_training_only'])} |")
    print(f"| front end MAC/s | {f(sum(S['front_end_macs_per_s'].values()))} | {f(E1['front_end_macs_per_s'])} | same |")
    print(f"| encoder ops/s | {f(S['snn_events_per_s_total'])} SNN events (2 passes) | {f(E1['encoder_macs_per_s'])} MAC | {f(E3['encoder_macs_per_s'])} MAC |")
    print(f"| backend MAC per embedding | {f(S['backend_macs_per_embedding'])} | (in encoder) | (in encoder) |")
    tS, t1, t3 = S["time_s_per_30s_window"], E1["time_s_per_30s_window"], E3["time_s_per_30s_window"]
    print(f"| time per 30 s, 1 thread | decode {tS['decode']:.2f} + cochlea {tS['cochlea']:.2f} + enc {tS['enc_rest'] + tS['current']:.2f} "
          f"+ SNN {tS['snn']:.2f} + backend {tS['backend']:.3f} = {sum(tS.values()):.2f} s | decode {t1['decode']:.2f} + mel "
          f"{t1['logmel']:.3f} + ECAPA {t1['encoder']:.2f} = {sum(t1.values()):.2f} s | {sum(t3.values()):.2f} s |")
    tf = tS["decode"] + S["option_a"]["time_s_per_30s_window"] + tS["current"] + tS["snn"] + tS["backend"]
    print(f"\nOption A: cochlea + enc {tS['cochlea'] + tS['enc_rest']:.2f} s -> {S['option_a']['time_s_per_30s_window']:.2f} s; "
          f"S total {sum(tS.values()):.2f} -> {tf:.2f} s per 30 s window | check {json.dumps(eq)}")
    print(f"\nSNN detail per s of audio (2 passes): {json.dumps({k: round(v) for k, v in snn_ops_s.items()})}; "
          f"input {in_s:.0f} spikes/s, hidden (72) {hid_s:.0f} spikes/s")


if __name__ == "__main__":
    main()

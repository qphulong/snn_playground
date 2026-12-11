"""complexity11.py — lab_11: per-30 s-window cost of S-mel next to S (cochlea, option A code) and ECAPA E1 / E3, all
timed in ONE run on the same --n VoxCeleb1 windows (dev_07, lab_09 eval rows), this machine's CPU, 1 thread
(lab_10's complexity.py method). Also counts S-mel's SNN events from its real spikes (same formulas as lab_10).

  python complexity11.py [--n 8]   -> results/complexity11.json + printed lines
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse   # noqa: E402
import json   # noqa: E402
import sys   # noqa: E402
import time   # noqa: E402

import numpy as np   # noqa: E402
import torch   # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
torch.set_num_threads(1)
from snnfp import encoders as E, extract as X, variants as V   # noqa: E402
import fullscale as FS   # noqa: E402
import ecapa10 as EC   # noqa: E402
import features10 as F10   # noqa: E402
import cochlea_fast as CF   # noqa: E402
from complexity import tic, macs   # noqa: E402
VOX1 = os.path.join(HERE, "..", "..", "..", "datasets", "vox1", "dev_07")

CKPT = os.path.join(HERE, "leak_data", "backend", "v5_best_P2M_s0_join3_pse2_s1234.pt")


def load_cal(path):
    c = json.load(open(path))
    z = dict(mu=np.array(c["zca"]["mu"]), W=np.array(c["zca"]["W"]), gains=c["zca"]["gains"], in_gain=c.get("in_gain"))
    if "front" in c["zca"]:
        z["front"] = c["zca"]["front"]
    return z, c["exc_scale"]


def backend(ex):
    from ann_backend import AttnNet
    ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    a = ck["args"]
    H = 72
    in_idx = np.ascontiguousarray(np.broadcast_to(ex.in_idx[..., :1], (*ex.in_idx.shape[:-1], H)))
    net = AttnNet(in_idx, 80, H, 1, a["d"], a["layers"], a["heads"])
    net.load_state_dict(ck["net"])
    net.eval()
    return net, sum(p.numel() for p in net.parameters()), ck["aam"]["W"].numel()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=8)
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
    print(f"{len(sigs)} windows; decode {np.mean(t_dec):.3f} s", flush=True)
    mel = [X.Extractor(V.get(f"P2M_s{i}"), *load_cal(os.path.join(HERE, "calibration", "mel", f"calibration_P2M_s{i}.json")))
           for i in range(3)]
    coch = [X.Extractor(V.get(f"P2_s{i}"), *load_cal(os.path.join(HERE, "calibration", "exc_p2", f"calibration_P2_s{i}.json")))
            for i in range(3)]
    w0 = sigs[0][1][:16000 * 3]
    for ex in mel + coch:                                                   # JIT warm-up
        ex.fingerprint(ex.current(ex.features(w0) if ex in mel else CF.zca_features(w0, ex.cal), 0), 0)
    net, bw, aam_w = backend(mel[0])
    e1 = EC.ECAPA_TDNN(**EC.ARCH["c1024"]).eval()
    e3 = EC.ECAPA_TDNN(**EC.small_arch()).eval()
    T = {k: [] for k in ("mel_front", "mel_current", "mel_snn", "backend", "coch_front", "coch_current", "coch_snn",
                         "logmel", "ecapa_c1024", "ecapa_small")}
    spk = dict(in_=[], hid=[])
    for e, s in sigs:
        seed = X.label_seed(e["label"])
        t0 = tic(); D = mel[0].features(s); T["mel_front"].append(tic() - t0)
        t0 = tic(); I = mel[0].current(D, seed); T["mel_current"].append(tic() - t0)
        t0 = tic(); fp = [ex.fingerprint(I, seed) for ex in mel]; T["mel_snn"].append(tic() - t0)
        spk["in_"].append(fp[0]["in_counts"].sum() * 1000.0 / fp[0]["T"])
        spk["hid"].append(sum(f["hid_counts"].sum() for f in fp) * 1000.0 / fp[0]["T"])
        T_s = fp[0]["T"] / 1000.0
        w = torch.from_numpy(np.concatenate([f["weights"] for f in fp], -1)[None].astype(np.float32))
        ir = torch.from_numpy(np.log1p(fp[0]["in_counts"] / T_s)[None].astype(np.float32))
        hr = torch.from_numpy(np.log1p(np.concatenate([f["hid_counts"] for f in fp]) / T_s)[None].astype(np.float32))
        t0 = tic()
        with torch.no_grad():
            net(w, ir, hr)
        T["backend"].append(tic() - t0)
        t0 = tic(); Dc = CF.zca_features(s, coch[0].cal); T["coch_front"].append(tic() - t0)
        t0 = tic(); Ic = coch[0].current(Dc, seed); T["coch_current"].append(tic() - t0)
        t0 = tic(); [ex.fingerprint(Ic, seed) for ex in coch]; T["coch_snn"].append(tic() - t0)
        t0 = tic(); m = F10.logmel(s); T["logmel"].append(tic() - t0)
        x = torch.as_tensor(np.asarray(m), dtype=torch.float32).T[None].contiguous()   # (1, 80, F)
        for k, net_e in (("ecapa_c1024", e1), ("ecapa_small", e3)):
            t0 = tic()
            with torch.no_grad():
                net_e(x)
            T[k].append(tic() - t0)
        print(f"  {e['label']}: " + " ".join(f"{k} {v[-1]:.3f}" for k, v in T.items()), flush=True)
    t = {k: float(np.mean(v)) for k, v in T.items()}
    dec = float(np.mean(t_dec))
    in_s, hid_s = float(np.mean(spk["in_"])), float(np.mean(spk["hid"]))
    H, NIN, NNET, PASSES = 24, 80, 3, 2
    ev = dict(syn_in_to_hid=in_s * H * NNET, syn_inhibition=hid_s * (H - 1), stdp_updates=in_s * H * NNET + hid_s * NIN,
              neuron_updates=1000.0 * (NIN + H * NNET))
    ev = {k: v * PASSES for k, v in ev.items()}
    mel20_macs = 16000 + 100 * (400 + 2.5 * 512 * 9 + 2 * 257 + 20 * 257 + 20)       # = mel_front_macs_per_s with 20 bands
    rest = 20 * 20 * 100 + 40 * 1000 * 2                                            # ZCA, ON/OFF + 1 ms interpolation
    out = dict(windows=len(sigs), threads=1, decode_s=dec, time_s_per_30s_window=t,
               totals=dict(S_mel=dec + t["mel_front"] + t["mel_current"] + t["mel_snn"] + t["backend"],
                           S_coch_optionA=dec + t["coch_front"] + t["coch_current"] + t["coch_snn"] + t["backend"],
                           E1=dec + t["logmel"] + t["ecapa_c1024"], E3=dec + t["logmel"] + t["ecapa_small"]),
               S_mel=dict(weights_backprop=bw, weights_aam_training_only=aam_w, weights_no_labels=NNET * NIN * H,
                          front_end_macs_per_s=dict(mel20=mel20_macs, rest=rest), snn_events_per_s=ev,
                          snn_events_per_s_total=float(sum(ev.values())), input_spikes_per_s=in_s,
                          hidden_spikes_per_s_all_72=hid_s, backend_macs_per_embedding=macs(net, w, ir, hr)))
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    json.dump(out, open(os.path.join(HERE, "results", "complexity11.json"), "w"), indent=1)
    print(json.dumps(out["totals"]), json.dumps(out["S_mel"], default=float)[:600])


if __name__ == "__main__":
    main()

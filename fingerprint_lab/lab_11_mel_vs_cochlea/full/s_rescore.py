"""s_rescore.py — lab_10: S (lab_09 B, 3 backend seeds) re-scored on the same eval with minDCF added.

Loads lab_09's vox1 fingerprints (dataset v32, s_data/vox1, sizes checked) joined as in training (P2_s0 + P2_s1 + P2_s2),
each seed's best checkpoint (v113 seed 1234, phlongquan v14 1235 / v15 1236), embeds, and runs ann_backend.verify
(EER as on Kaggle + minDCF p 0.01 / 0.05). -> results/s_rescore.json
"""
import glob
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ann_backend as AB   # noqa: E402

CKPT = {1234: "v113", 1235: "v14", 1236: "v15"}


def main():
    D = os.path.join(HERE, "s_data", "vox1")
    files = {v: sorted(glob.glob(os.path.join(D, f"fp_{v}__vox1__*.npz"))) for v in ("P2_s0", "P2_s1", "P2_s2")}
    extra = sum(np.load(files[v][0])["hid_counts"].shape[1] for v in ("P2_s1", "P2_s2"))
    te = AB.load(files["P2_s0"], (), extra)
    AB.append_networks(te, [files["P2_s1"], files["P2_s2"]])
    AB.set_stack(te, ["l1"])
    spk, _ = AB.codes(te["PID"])
    ses, _ = AB.codes(te["SID"])
    dev = torch.device("cpu")
    out = {}
    for seed, v in CKPT.items():
        ck = torch.load(os.path.join(HERE, "s_data", "backend", f"{v}_best_P2_s0_join3_pse2.pt"), map_location="cpu",
                        weights_only=False)
        a = ck["args"]
        net = AB.AttnNet(te["in_idx"], te["IR"].shape[1], te["W"].shape[-1], 1, a["d"], a["layers"], a["heads"])
        net.load_state_dict(ck["net"])
        r = AB.verify(AB.embed(net, te, dev), spk, ses, dev)
        out[seed] = dict(version=v, kaggle_best_eer=ck["row"]["eer"], best_epoch=ck["row"]["epoch"], **r)
        print(seed, v, json.dumps({k: round(x, 4) if isinstance(x, float) else x for k, x in out[seed].items()}), flush=True)
    for k in ("eer", "mindcf01", "mindcf05"):
        x = [out[s][k] for s in CKPT]
        out[f"{k}_mean_sd"] = [float(np.mean(x)), float(np.std(x, ddof=1))]
        print(k, f"{np.mean(x):.4f} ± {np.std(x, ddof=1):.4f}")
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    json.dump(out, open(os.path.join(HERE, "results", "s_rescore.json"), "w"), indent=1)


if __name__ == "__main__":
    main()

"""verify_gpu10.py — check the downloaded lab_10 GPU outputs: code identical to this folder, weights open and are finite,
epochs contiguous, best = min EER of the history, checkpoint history = json history, scores = the session log.

  python verify_gpu10.py outputs_gpu_r1 <folder with <account>.log from watch_sessions.py --tail 3000>
"""
import glob
import json
import os
import re
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
root, logs = sys.argv[1], sys.argv[2]
bad = []


def check(ok, what):
    if not ok:
        bad.append(what)
        print("  FAIL", what)


def finite(sd):
    return all(torch.isfinite(v).all() for v in sd.values() if torch.is_tensor(v) and v.is_floating_point())


n = 0
for acc in sorted(os.listdir(root)):
    d = os.path.join(root, acc)
    log = open(os.path.join(logs, acc + ".log")).read()
    for c in ("ecapa10.py", "ann_backend.py"):
        if os.path.exists(os.path.join(d, c)):
            check(open(os.path.join(d, c)).read().strip() == open(os.path.join(HERE, c)).read().strip(), f"{acc} {c} differs")
    for hp in sorted(glob.glob(d + "/history_*.json")):
        n += 1
        tag = os.path.basename(hp)[8:-5]
        h = json.load(open(hp))
        ep = [r["epoch"] for r in h["history"]]
        eer = [r["eer"] for r in h["history"]]
        check(ep == list(range(len(ep))), f"{tag} epochs not contiguous")
        check(np.isfinite(eer).all(), f"{tag} EER not finite")
        check(abs(min(eer) - h["best"]["eer"]) < 1e-12, f"{tag} best is not min EER")
        seen = [m[1] for m in re.findall(r"^\s*(?:\S+ )?ep +(\d+):? loss.*?EER (0\.\d+)", log, re.M)]
        check(f"{h['best']['eer']:.4f}" in seen and f"{eer[-1]:.4f}" in seen, f"{tag} best / last EER not in log")
        b = torch.load(os.path.join(d, f"best_{tag}.pt"), map_location="cpu", weights_only=False)
        sd = b.get("net") or b.get("model") or b.get("state_dict") or b
        check(finite(sd), f"{tag} best weights not finite")
        if "row" in b:
            check(b["row"]["eer"] == h["best"]["eer"], f"{tag} best.pt row differs")
        msg = ""
        cp = os.path.join(d, f"ckpt_{tag}.pt")
        if os.path.exists(cp):
            c = torch.load(cp, map_location="cpu", weights_only=False)
            check(c["epoch"] == ep[-1] and len(c["hist"]) == len(ep), f"{tag} ckpt epoch")
            check([r["eer"] for r in c["hist"]] == eer, f"{tag} ckpt history")
            check(finite(c["net"]) and finite(c["aam"]), f"{tag} ckpt weights not finite")
            check(all(k in c for k in ("opt", "sched", "scaler", "tf_mean", "tf_std", "spk_names")), f"{tag} ckpt keys")
            check(c["args"]["epochs"] == 40, f"{tag} ckpt epochs setting")
            msg = f"resume at epoch {c['epoch'] + 1}, sched last_epoch {c['sched']['last_epoch']}, {len(c['spk_names'])} speakers"
        mk = {k: round(h["best"][k], 4) for k in ("mindcf01", "mindcf05", "rank1") if k in h["best"]}
        print(f"{acc:14s} {tag:24s} epochs {len(ep):2d} best ep {h['best']['epoch']:2d} EER {h['best']['eer']:.5f} last {eer[-1]:.5f} {mk} | {msg} | keys {sorted(b)[:8] if 'C0' in tag else ''}")
print(f"{n} runs, {len(bad)} problems {bad}")

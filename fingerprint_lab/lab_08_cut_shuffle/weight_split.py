"""weight_split.py — how a clip's plastic weights change between clips (SWEEP_PLAN.md, reported, not a pick rule).

dW = clip weights - mean over clips. Common = mean of dW over neurons (one value per input);
per-neuron = dW - common. Share = part of the summed squares, clean test clips. "Explained" = linear R2:
own rate = each weight on its own input's rate only, fitted and scored on the test clips;
all 80 rates = fitted on clean training clips, scored on clean test clips.

  python weight_split.py NAME [NAME ...]   (runs/wta_<NAME>.npz, uses no simulation)
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def r2(Xtr, Ytr, Xte, Yte):
    mx, my = Xtr.mean(0), Ytr.mean(0)
    b = np.linalg.lstsq(Xtr - mx, Ytr - my, rcond=None)[0]
    res = Yte - (my + (Xte - mx) @ b)
    return 1.0 - (res ** 2).sum() / ((Yte - Yte.mean(0)) ** 2).sum()


def own_r2(x, Y):
    """each weight fitted on its own input's rate only (the method behind the 92% / 5% in ARCHITECTURE.html)."""
    x = x - x.mean(0)
    pred = x[:, :, None] * ((x[:, :, None] * Y).sum(0) / (x ** 2).sum(0)[:, None])
    return 1.0 - ((Y - pred) ** 2).sum() / (Y ** 2).sum()


def split(name):
    z = np.load(os.path.join(HERE, "runs", f"wta_{name}.npz"))
    keep = ~z["aug"]
    W = z["Wraw"][keep].astype(np.float64)                 # (n, 80, H)
    rate = z["in_counts"][keep].astype(np.float64) * 1000.0 / z["T"][keep, None]
    tr, te = z["split"][keep] == "train", z["split"][keep] == "test"
    H = W.shape[2]
    dW = W[te] - W[te].mean(0)
    com = np.broadcast_to(dW.mean(2, keepdims=True), dW.shape)
    per = dW - com
    tot = (dW ** 2).sum()
    W_tr = W[tr] - W[tr].mean(0)
    com_tr = W_tr.mean(2)
    per_tr = W_tr - com_tr[:, :, None]
    Rtr, Rte = rate[tr], rate[te]
    return dict(common=(com ** 2).sum() / tot, per_neuron=(per ** 2).sum() / tot,
                own_common=own_r2(Rte, com), own_per=own_r2(Rte, per), own_whole=own_r2(Rte, dW),
                all_common=r2(Rtr, com_tr, Rte, com[:, :, 0]),
                all_per=r2(Rtr, per_tr.reshape(len(per_tr), -1), Rte, per.reshape(len(per), -1)),
                all_whole=r2(Rtr, W_tr.reshape(len(W_tr), -1), Rte, dW.reshape(len(dW), -1)))


if __name__ == "__main__":
    for name in sys.argv[1:]:
        s = split(name)
        print(f"{name:12s} common {s['common']:.3f} per-neuron {s['per_neuron']:.3f} | own rate: common {s['own_common']:.3f} "
              f"per {s['own_per']:.3f} whole {s['own_whole']:.3f} | all 80 rates: common {s['all_common']:.3f} "
              f"per {s['all_per']:.3f} whole {s['all_whole']:.3f}", flush=True)

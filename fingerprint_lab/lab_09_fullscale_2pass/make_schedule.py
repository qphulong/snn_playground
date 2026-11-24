"""make_schedule.py — lab_09 extraction in two waves (user, 2026-11-24): wave 1, download + dataset update, wave 2, update.

Estimated hours per session = lab_08 W6 session hours of that shard (outputs_w6/*/summary.json, copied below)
  vox2: x 1.72 (audio: every window, plan estimate; shard 31 measured 1.65) x 3/2 (rows per window: clean + 2 copies
        instead of clean + 1) x 0.92 (2 passes, Kaggle smoke) = x 2.37, divided by the split n
  vox1: x 0.92 (same 33,055 clean windows, 2 passes)
A vox2 shard is split in the fewest parts n (1-3; every n-th speaker, fullscale --split, exact since lab_05) that keep
each part <= MAX_H. Wave 1 = every vox1 shard whole + part 1 of every vox2 shard; wave 2 = the other parts.
Account map = lab_08's 38 rows (5 per account, longquanph 3). Times are placeholders, set at launch.

  python make_schedule.py      -> kernels/schedule_L9_w1.json, kernels/schedule_L9_w2_draft.json (+ table)
"""
import datetime as dt
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
STOP_H, MAX_H = 11.3, 9.8          # notebook stop; largest planned session (1.5 h margin for estimate error)
F_VOX2, F_VOX1 = 1.72 * 1.5 * 0.92, 0.92
# lab_08 W6 session_h per shard (from lab_08_fullscale_30s/outputs_w6/*/summary.json)
LAB08_H = {("vox2", 1): 7.68, ("vox2", 2): 7.12, ("vox2", 3): 7.43, ("vox2", 4): 7.98, ("vox2", 5): 6.98,
           ("vox2", 6): 7.76, ("vox2", 7): 7.61, ("vox2", 8): 8.06, ("vox2", 9): 8.68, ("vox2", 10): 6.63,
           ("vox2", 11): 7.60, ("vox2", 12): 6.92, ("vox2", 13): 8.56, ("vox2", 14): 8.02, ("vox2", 15): 6.86,
           ("vox2", 16): 8.92, ("vox2", 17): 7.27, ("vox2", 18): 5.79, ("vox2", 19): 7.00, ("vox2", 20): 7.12,
           ("vox2", 21): 5.95, ("vox2", 22): 6.71, ("vox2", 23): 7.79, ("vox2", 24): 4.61, ("vox2", 25): 8.68,
           ("vox2", 26): 7.78, ("vox2", 27): 4.78, ("vox2", 28): 6.52, ("vox2", 29): 7.21, ("vox2", 30): 7.48,
           ("vox2", 31): 3.34,
           ("vox1", 1): 2.30, ("vox1", 2): 1.67, ("vox1", 3): 2.75, ("vox1", 4): 1.61, ("vox1", 5): 2.39,
           ("vox1", 6): 2.85, ("vox1", 7): 0.73}
ACCOUNTS = (["qphulong"] * 5 + ["phlongquan"] * 5 + ["phulongquan02"] * 5 + ["quanphulong03"] * 5
            + ["selenajexin"] * 5 + ["jexinselena"] * 5 + ["jselena"] * 5 + ["longquanph"] * 3)


def plan():
    parts = []                                   # (wave, corpus, shard, split, est_h)
    for (corpus, shard), h in LAB08_H.items():
        if corpus == "vox1":
            parts.append((1, corpus, shard, "1/1", h * F_VOX1))
            continue
        n = next(n for n in (1, 2, 3) if h * F_VOX2 / n <= MAX_H)
        for i in range(1, n + 1):
            parts.append((1 if i == 1 else 2, corpus, shard, f"{i}/{n}", h * F_VOX2 / n))
    return parts


def rows(parts, wave):
    out = []
    for k, (w, corpus, shard, split, est) in enumerate(p for p in parts if p[0] == wave):
        t = (dt.datetime(2000, 1, 1, 9, 5) + dt.timedelta(minutes=k)).strftime("%H:%M:%S")
        out.append(dict(n=k + 1, time=t, account=ACCOUNTS[k], corpus=corpus, shard=shard,
                        per_session=0 if corpus == "vox2" else 2, aug_copies=2 if corpus == "vox2" else 0,
                        split=split, est_h=round(est, 2)))
    return out


if __name__ == "__main__":
    parts = plan()
    w1, w2 = rows(parts, 1), rows(parts, 2)
    assert len(w1) <= len(ACCOUNTS) and len(w2) <= len(ACCOUNTS), (len(w1), len(w2))
    assert max(r["est_h"] for r in w1 + w2) <= MAX_H < STOP_H
    json.dump(w1, open(os.path.join(HERE, "kernels", "schedule_L9_w1.json"), "w"), indent=1)
    json.dump(w2, open(os.path.join(HERE, "kernels", "schedule_L9_w2_draft.json"), "w"), indent=1)
    for name, ws in (("wave 1", w1), ("wave 2 (draft)", w2)):
        print(f"{name}: {len(ws)} sessions, longest {max(r['est_h'] for r in ws):.1f} h, "
              f"sum {sum(r['est_h'] for r in ws):.0f} h")
        for r in ws:
            print(f"  #{r['n']:2d} {r['account']:14s} {r['corpus']} {r['shard']:02d} split {r['split']} "
                  f"k={r['per_session']} aug={r['aug_copies']} ~{r['est_h']:.1f} h")

"""make_schedule.py — lab_10 feature wave = lab_09's two extraction waves, row for row (same account, shard, split).

est_h = lab_09's real Kaggle session hours of that part (outputs_w1/w2 summary.json, copied below as LAB09_H)
        x 0.85 (features10 = one input-layer pass instead of 3 networks x 2 passes; local timing 0.78x lab_09's
        extraction on the same 80 windows, rounded up for the larger pickles / output writes).
Times are placeholders (one push per minute from 09:05), set at launch like lab_09.

  python make_schedule.py [--start 21:30]  -> kernels/schedule_L10_w1.json, kernels/schedule_L10_w2.json (+ table)
  --start: push time of wave 1's first row (one push per minute); wave 2 keeps placeholders until its own --start
  (python make_schedule.py --wave w2 --start HH:MM).
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
L9 = os.path.join(HERE, "..", "lab_09_fullscale_2pass")
FACTOR = 0.85


def lab09_hours():
    import glob
    h = {}
    for d in glob.glob(os.path.join(L9, "outputs_w*", "*", "summary.json")):
        h[os.path.basename(os.path.dirname(d))] = json.load(open(d))["session_h"]
    return h


def part_name(r):
    name = f"vox2_shard{r['shard']:02d}" if r["corpus"] == "vox2" else f"vox1_dev_{r['shard']:02d}"
    return name if r.get("split", "1/1") == "1/1" else name + "-h" + r["split"].replace("/", "of")


if __name__ == "__main__":
    import argparse
    import datetime as dt
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="09:05", help="HH:MM of the first push")
    ap.add_argument("--wave", choices=("w1", "w2", "both"), default="both")
    a = ap.parse_args()
    t0 = dt.datetime.combine(dt.date.today(), dt.time.fromisoformat(a.start))
    H = lab09_hours()
    for w in (("w1", "w2") if a.wave == "both" else (a.wave,)):
        rows = json.load(open(os.path.join(L9, "kernels", f"schedule_L9_{w}.json")))
        out = []
        for k, r in enumerate(rows):
            h = H[part_name(r)]
            t = (t0 + dt.timedelta(minutes=k)).strftime("%H:%M:%S")
            out.append(dict(n=k + 1, time=t, account=r["account"], corpus=r["corpus"], shard=r["shard"],
                            split=r.get("split", "1/1"), lab09_h=round(h, 2), est_h=round(h * FACTOR, 2)))
        json.dump(out, open(os.path.join(HERE, "kernels", f"schedule_L10_{w}.json"), "w"), indent=1)
        print(f"{w}: {len(out)} sessions, est total {sum(r['est_h'] for r in out):.0f} h, max {max(r['est_h'] for r in out):.2f} h, "
              f"per account {dict((a, sum(1 for r in out if r['account'] == a)) for a in sorted({r['account'] for r in out}))}")

"""make_schedule11.py — lab_11 S-mel extraction wave = lab_10's (= lab_09's) two waves row for row (account, shard, split).

est_h = lab_09's real Kaggle session hours of the part x 0.45 (Kaggle smoke on vox2 shard 31: 1.84 s per row per worker
for 3 mel networks + the C2 pass vs lab_09's 4.07 s on the same shard).

  python make_schedule11.py --wave w1 --start HH:MM:SS   -> kernels/schedule_L11_w1.json (one push per minute)
"""
import argparse
import datetime as dt
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
L10 = os.path.join(HERE, "..", "..", "lab_10_ecapa_comparison", "kernels")
FACTOR = 0.45

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--wave", choices=("w1", "w2"), required=True)
    ap.add_argument("--start", required=True)
    a = ap.parse_args()
    t0 = dt.datetime.combine(dt.date.today(), dt.time.fromisoformat(a.start))
    rows = json.load(open(os.path.join(L10, f"schedule_L10_{a.wave}.json")))
    out = [dict(n=k + 1, time=(t0 + dt.timedelta(minutes=k)).strftime("%H:%M:%S"), account=r["account"],
                corpus=r["corpus"], shard=r["shard"], split=r["split"], lab09_h=r["lab09_h"],
                est_h=round(r["lab09_h"] * FACTOR, 2)) for k, r in enumerate(rows)]
    json.dump(out, open(os.path.join(HERE, "kernels", f"schedule_L11_{a.wave}.json"), "w"), indent=1)
    print(f"{a.wave}: {len(out)} sessions {out[0]['time']}-{out[-1]['time']}, est total {sum(r['est_h'] for r in out):.0f} h, "
          f"max {max(r['est_h'] for r in out):.2f} h")

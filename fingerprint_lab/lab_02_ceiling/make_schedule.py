"""make_schedule.py — kernels/schedule_features.json: lab_02's B2 account/shard mapping (5 sessions per
account, longquanph 3), one push every 15 s from --start (HH:MM:SS, today).

  python make_schedule.py --start 19:45:00
"""
import argparse
import datetime as dt
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ACCOUNTS = ["qphulong", "phlongquan", "phulongquan02", "quanphulong03", "selenajexin", "jexinselena", "jselena"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", required=True)
    a = ap.parse_args()
    t0 = dt.datetime.combine(dt.date.today(), dt.time.fromisoformat(a.start))
    rows = [("vox2", s, ACCOUNTS[(s - 1) // 5]) for s in range(1, 32)]
    rows += [("vox1", d, "jselena") for d in (1, 2, 3, 4)] + [("vox1", d, "longquanph") for d in (5, 6, 7)]
    out = [dict(n=k + 1, time=(t0 + dt.timedelta(seconds=15 * k)).strftime("%H:%M:%S"), account=acc,
                corpus=c, shard=s) for k, (c, s, acc) in enumerate(rows)]
    json.dump(out, open(os.path.join(HERE, "kernels", "schedule_features.json"), "w"), indent=1)
    print(len(out), "rows", out[0], out[-1])


if __name__ == "__main__":
    main()

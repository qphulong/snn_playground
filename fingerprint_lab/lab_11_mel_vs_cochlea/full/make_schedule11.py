"""make_schedule11.py — lab_11 S-mel extraction as ONE wave of 38 whole-part sessions (31 vox2 shards + 7 vox1 parts).

Rows: lab_10's wave-1 order and accounts (one row per shard / vox1 part), split 1/1 (no halves: mel is ~2.2x faster than
the cochlea, a whole shard fits a Kaggle session). est_h = measured Kaggle hours of the shard in lab_11's first (two-wave,
split) run, summed over its parts (kernels/l11_split_run_hours.json), x FRAMES (the ECAPA frames added: smoke
2.6 vs 1.84 s per row per worker on vox2 shard 31) -> max ~7.4 h (vox2 shard 19) vs the 11.3 h stop.

  python make_schedule11.py --start HH:MM:SS   -> kernels/schedule_L11_one.json (one push per minute)
"""
import argparse
import datetime as dt
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
L10 = os.path.join(HERE, "..", "..", "lab_10_ecapa_comparison", "kernels")
FRAMES = 2.6 / 1.84

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", required=True)
    a = ap.parse_args()
    t0 = dt.datetime.combine(dt.date.today(), dt.time.fromisoformat(a.start))
    hours = json.load(open(os.path.join(HERE, "kernels", "l11_split_run_hours.json")))
    rows = json.load(open(os.path.join(L10, "schedule_L10_w1.json")))
    assert len(rows) == 38 and len({(r["corpus"], r["shard"]) for r in rows}) == 38
    out = []
    for k, r in enumerate(rows):
        key = f"{r['corpus']}_" + (f"shard{r['shard']:02d}" if r["corpus"] == "vox2" else f"dev_{r['shard']:02d}")
        out.append(dict(n=k + 1, time=(t0 + dt.timedelta(minutes=k)).strftime("%H:%M:%S"), account=r["account"],
                        corpus=r["corpus"], shard=r["shard"], split="1/1", est_h=round(hours[key] * FRAMES, 2)))
    json.dump(out, open(os.path.join(HERE, "kernels", "schedule_L11_one.json"), "w"), indent=1)
    acc = {}
    for r in out:
        acc[r["account"]] = acc.get(r["account"], 0) + 1
    print(f"one wave: {len(out)} sessions {out[0]['time']}-{out[-1]['time']}, est total {sum(r['est_h'] for r in out):.0f} h, "
          f"max {max(r['est_h'] for r in out):.2f} h; per account {acc}")

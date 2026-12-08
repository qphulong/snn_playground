"""make_schedule11.py — lab_11 extraction schedule for ONE wave: every shard in one push each (31 vox2 shards + 7 vox1
parts = 38 pushes; mel1 / mel2 = the 31 vox2 shards only, vox1 has no #aug rows).

Rows: lab_10's wave-1 order and accounts (one row per shard / vox1 part), split 1/1. est_h = measured Kaggle hours of the
shard in lab_11's first (two-wave, split, SNN + C0 only) run, summed over its parts (kernels/l11_split_run_hours.json),
x FACTOR[wave] = the wave's seconds per row / the SNN's, from the 2026-12-08 wave smokes (vox2 shard 31, 90 rows).

  python make_schedule11.py --wave snn --start HH:MM:SS   -> kernels/schedule_L11_snn.json (one push per minute)
"""
import argparse
import datetime as dt
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
L10 = os.path.join(HERE, "..", "..", "lab_10_ecapa_comparison", "kernels")
# smokes (sec per row per worker x rows): vox2 snn 3.02 x 90, zca 1.47 x 90 (0.49), mel0/1/2 2.42-2.67 x 30 (0.27-0.30);
# vox1 snn 3.82 x 30, zca 2.38 x 30 (0.62), mel0 2.06 x 30 (0.54). Tiny smokes carry the start-up cost: upper bounds.
FACTOR = {"snn": 1.0, "zca": 0.65, "mel0": 0.55, "mel1": 0.55, "mel2": 0.55}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--wave", required=True, choices=tuple(FACTOR))
    ap.add_argument("--start", required=True)
    a = ap.parse_args()
    assert FACTOR[a.wave], f"no smoke timing for wave {a.wave} yet"
    t0 = dt.datetime.combine(dt.date.today(), dt.time.fromisoformat(a.start))
    hours = json.load(open(os.path.join(HERE, "kernels", "l11_split_run_hours.json")))
    rows = json.load(open(os.path.join(L10, "schedule_L10_w1.json")))
    assert len(rows) == 38 and len({(r["corpus"], r["shard"]) for r in rows}) == 38
    if a.wave in ("mel1", "mel2"):
        rows = [r for r in rows if r["corpus"] == "vox2"]
    out = []
    for k, r in enumerate(rows):
        key = f"{r['corpus']}_" + (f"shard{r['shard']:02d}" if r["corpus"] == "vox2" else f"dev_{r['shard']:02d}")
        out.append(dict(n=k + 1, time=(t0 + dt.timedelta(minutes=k)).strftime("%H:%M:%S"), account=r["account"],
                        corpus=r["corpus"], shard=r["shard"], split="1/1", wave=a.wave,
                        est_h=round(hours[key] * FACTOR[a.wave], 2)))
    json.dump(out, open(os.path.join(HERE, "kernels", f"schedule_L11_{a.wave}.json"), "w"), indent=1)
    acc = {}
    for r in out:
        acc[r["account"]] = acc.get(r["account"], 0) + 1
    print(f"wave {a.wave}: {len(out)} sessions {out[0]['time']}-{out[-1]['time']}, est total "
          f"{sum(r['est_h'] for r in out):.0f} h, max {max(r['est_h'] for r in out):.2f} h; per account {acc}")

"""fetch11.py — download one lab_11 extraction wave (one folder per session, any notebook version):
  snn: fp_P2M_s0/1/2 + fp_C0M npz | zca / mel0 / mel1 / mel2: the ecapa-<wave>__<corpus>__<part>/ frames folder.

Sessions = the schedule rows + the version each push got (launch.py's log: "#NN ... -> owner/slug ..." then
"... logged version N"). Uses fetch_outputs.list_files / download (resumable). Kernel output keeps sub-folders
(ecapa__<corpus>__<part>/mel.npy ...): they are recreated. A folder is complete when its summary.json is here
(downloaded last). Sessions without summary.json on Kaggle are reported, not downloaded.

  python fetch11.py --wave W --schedule kernels/schedule_L11_W.json --log kernels/launch_L11_W.log --out outputs_W [--list]
"""
import argparse
import json
import os
import re
import sys

import requests

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fetch_outputs as FO   # noqa: E402


def sessions(schedule, log):
    rows = {r["n"]: r for r in json.load(open(schedule))}
    out, cur = [], None
    for line in open(log):
        m = re.match(r"#\s*(\d+) ", line)
        if m:
            cur = rows[int(m.group(1))]
            continue
        m = re.search(r"logged version (\d+)", line)
        if m and cur is not None:
            out.append((cur, int(m.group(1))))
            cur = None
    return out


def size(url):
    """Bytes of one output file (HEAD gives no length; a 1-byte Range GET gives Content-Range .../total)."""
    with requests.get(url, headers={"Range": "bytes=0-0"}, stream=True, timeout=60) as r:
        return int(r.headers.get("Content-Range", "/0").split("/")[-1])


def part_tag(r):
    t = FO.shard_tag(r["corpus"], r["shard"])
    return t if r.get("split", "1/1") == "1/1" else t + "-h" + r["split"].replace("/", "of")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wave", required=True, choices=("snn", "zca", "mel0", "mel1", "mel2"))
    ap.add_argument("--schedule", required=True)
    ap.add_argument("--log", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--rows", help="only these schedule rows, e.g. 1-20 (disk limit: download part of a wave)")
    a = ap.parse_args()
    lo, hi = (map(int, a.rows.split("-")) if a.rows else (0, 10**9))
    done, pending, total_mb = 0, [], 0.0
    for r, v in sessions(a.schedule, a.log):
        if not lo <= r["n"] <= hi:
            continue
        acc, tag = r["account"], part_tag(r)
        dst = os.path.join(a.out, f"{r['corpus']}_{tag}")
        name = f"{acc}/{FO.NOTEBOOK[acc][0]} v{v} {r['corpus']} {tag}"
        if os.path.exists(os.path.join(dst, "summary.json")):
            print(f"{name}: already here", flush=True)
            done += 1
            continue
        try:
            files = FO.list_files(acc, v)
        except Exception as e:   # noqa: BLE001
            print(f"{name}: LIST FAILED {str(e)[:120]}", flush=True)
            pending.append(name)
            continue
        names = [f.file_name for f in files]
        want = [x for x in names if x.startswith(("fp_P2M_s", "fp_C0M__")) and x.endswith(".npz")]
        ec = [x for x in names if x.startswith("ecapa") and x.endswith("/meta.json")]
        ok = (len(want), len(ec)) == ((4, 0) if a.wave == "snn" else (0, 1))
        if ec and not ec[0].startswith(f"ecapa-{a.wave}__"):
            ok = False
        if not ok or "summary.json" not in names:
            print(f"{name}: not finished / unexpected ({len(names)} files, {len(want)} of 4 npz, {len(ec)} ecapa folder, "
                  f"{'summary.json' in names=})", flush=True)
            pending.append(name)
            continue
        mb = sum(size(f.url) for f in files) / 1e6 if a.list else 0.0
        total_mb += mb
        print(f"{name}: {len(names)} files" + (f" ({mb:.0f} MB)" if a.list else ""), flush=True)
        if a.list:
            continue
        try:
            for f in sorted(files, key=lambda f: f.file_name == "summary.json"):
                p = os.path.join(dst, f.file_name)
                os.makedirs(os.path.dirname(p), exist_ok=True)
                if not os.path.exists(p):
                    FO.download(f.url, p)
        except Exception as e:   # noqa: BLE001
            print(f"{name}: DOWNLOAD FAILED {type(e).__name__}", flush=True)
            pending.append(name)
            continue
        print(f"    -> {dst}", flush=True)
        done += 1
    if a.list:
        print(f"total {total_mb / 1e3:.1f} GB")
    print(f"\n{done} complete, {len(pending)} pending/problem: {pending}")


if __name__ == "__main__":
    main()

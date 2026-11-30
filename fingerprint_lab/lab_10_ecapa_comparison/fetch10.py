"""fetch10.py — download the lab_10 feature-wave outputs (one folder per session, any notebook version).

Sessions = the schedule rows + the version each push got (launch.py's log: "#NN ... -> owner/slug ..." then
"... logged version N"). Uses fetch_outputs.list_files / download (resumable). Kernel output keeps sub-folders
(ecapa__<corpus>__<part>/mel.npy ...): they are recreated. A folder is complete when its summary.json is here
(downloaded last). Sessions without summary.json on Kaggle are reported, not downloaded.

  python fetch10.py --schedule kernels/schedule_L10_w1.json --log kernels/launch_L10_w1.log --out outputs_w1 [--list]
"""
import argparse
import json
import os
import re
import sys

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


def part_tag(r):
    t = FO.shard_tag(r["corpus"], r["shard"])
    return t if r.get("split", "1/1") == "1/1" else t + "-h" + r["split"].replace("/", "of")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--schedule", required=True)
    ap.add_argument("--log", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    done, pending = 0, []
    for r, v in sessions(a.schedule, a.log):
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
        want = [x for x in names if x.startswith(f"fp_C0__{r['corpus']}__") and x.endswith(".npz")]
        if len(want) != 1 or "summary.json" not in names:
            print(f"{name}: not finished / unexpected ({len(names)} files, {len(want)} fp_C0 npz, "
                  f"{'summary.json' in names=})", flush=True)
            pending.append(name)
            continue
        mb = sum(int(getattr(f, "total_bytes", 0) or getattr(f, "size", 0) or 0) for f in files) / 1e6
        print(f"{name}: {len(names)} files ({mb:.0f} MB)", flush=True)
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
    print(f"\n{done} complete, {len(pending)} pending/problem: {pending}")


if __name__ == "__main__":
    main()

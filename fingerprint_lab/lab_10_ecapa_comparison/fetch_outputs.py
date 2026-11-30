"""fetch_outputs.py — download the outputs of the 38 full-scale sessions (any version, not only latest).

`kaggle kernels output owner/slug/<N>` drops the version; the API itself accepts it as
version_label="v<N>" (a bare "<N>" gives 404). One folder per session: outputs/<corpus>_<shard>/.
Sessions without summary.json (not finished) are skipped; finished folders are not re-downloaded.

  python fetch_outputs.py [--set allclips_B] [--out outputs] [--only vox1] [--shards 1 2 3] [--list]
"""
import argparse
import os
import sys
import time

import requests

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from launch import NOTEBOOK   # noqa: E402

# (account, corpus, shard, version) — the final launch of 2026-10-10 (FULLSCALE_PROTOCOL.md)
FIRST = {"qphulong": 53, "phlongquan": 46, "phulongquan02": 46, "quanphulong03": 41,
         "selenajexin": 37, "jexinselena": 36}
SESSIONS = [(acc, "vox2", s, FIRST[acc] + i) for j, acc in enumerate(FIRST)
            for i, s in enumerate(range(5 * j + 1, 5 * j + 6))]
SESSIONS += [("jselena", "vox2", 31, 24)] + [("jselena", "vox1", d, 24 + d) for d in (1, 2, 3, 4)]
SESSIONS += [("longquanph", "vox1", 5, 24), ("longquanph", "vox1", 6, 27), ("longquanph", "vox1", 7, 26)]

# the B-only, clean, all-clips launch of 2026-10-15 (kernels/schedule_allclips_B.json)
FIRST_ALL = {"qphulong": 58, "phlongquan": 52, "phulongquan02": 51, "quanphulong03": 46,
             "selenajexin": 42, "jexinselena": 41}
SESSIONS_ALL = [(acc, "vox2", s, FIRST_ALL[acc] + i) for j, acc in enumerate(FIRST_ALL)
                for i, s in enumerate(range(5 * j + 1, 5 * j + 6))]
SESSIONS_ALL += [("jselena", "vox2", 31, 29)] + [("jselena", "vox1", d, 29 + d) for d in (1, 2, 3, 4)]
SESSIONS_ALL += [("longquanph", "vox1", d, 23 + d) for d in (5, 6, 7)]
# reruns of 2026-10-15 18:25 (kernels/schedule_rerun_B.json): shards 21/26 never started, vox1 02-04 hung;
# shard 26 hung again (jexinselena v41, v46) -> qphulong v63 (hung too) -> v64 with loud, time-limited pip setup (schedule_rerun3_B.json)
RERUN = {("vox2", 21): ("selenajexin", 47), ("vox2", 26): ("qphulong", 64),
         ("vox1", 2): ("jselena", 34), ("vox1", 3): ("jselena", 35), ("vox1", 4): ("jselena", 36)}
SESSIONS_ALL = [(acc, c, s, v) if (c, s) not in RERUN else (RERUN[c, s][0], c, s, RERUN[c, s][1])
                for acc, c, s, v in SESSIONS_ALL]
# lab_01: B_hz20_in20, k=8 (vox2 clean + 1 aug), launch of 2026-10-23 (kernels/schedule_hz20_B.json);
# vox1 dev_07 is the smoke test's output (outputs_smoke_hz20/vox1-s07), not relaunched
FIRST_HZ20 = {"qphulong": 65, "phlongquan": 57, "phulongquan02": 56, "quanphulong03": 51,
              "selenajexin": 48, "jexinselena": 47}
SESSIONS_HZ20 = [(acc, "vox2", s, FIRST_HZ20[acc] + i) for j, acc in enumerate(FIRST_HZ20)
                 for i, s in enumerate(range(5 * j + 1, 5 * j + 6))]
SESSIONS_HZ20 += [("jselena", "vox2", 31, 37)] + [("jselena", "vox1", d, 37 + d) for d in (1, 2, 3, 4)]
SESSIONS_HZ20 += [("longquanph", "vox1", d, 26 + d) for d in (5, 6)]
# reruns 2026-10-23 ~16:40 with the calibration json shipped (no shard01 mount): s04/s07/s08/s28 failed
# to mount shard01; vox1 dev_07 replaces the smoke output (its calibration differed in the 4th digit)
RERUN_HZ20 = {("vox2", 4): ("qphulong", 70), ("vox2", 7): ("selenajexin", 53),
              ("vox2", 8): ("phlongquan", 63), ("vox2", 28): ("jexinselena", 52)}
SESSIONS_HZ20 = [(acc, c, s, v) if (c, s) not in RERUN_HZ20 else (RERUN_HZ20[c, s][0], c, s, RERUN_HZ20[c, s][1])
                 for acc, c, s, v in SESSIONS_HZ20] + [("qphulong", "vox1", 7, 71)]
# lab_02 exp2: B2_hz20 (L1 = B_hz20_in20 + L2 heads), k=8, launch of 2026-10-24 (kernels/schedule_B2.json,
# kernels/launch_B2.log); calibration_B2_hz20.json shipped. Reruns: s11/s26/s30 sat RUNNING with an empty
# log for 5.5 h (never started), stopped by the user and pushed again.
FIRST_B2 = {"qphulong": 72, "phlongquan": 64, "phulongquan02": 61, "quanphulong03": 56,
            "selenajexin": 54, "jexinselena": 53}
SESSIONS_B2 = [(acc, "vox2", s, FIRST_B2[acc] + i) for j, acc in enumerate(FIRST_B2)
               for i, s in enumerate(range(5 * j + 1, 5 * j + 6))]
SESSIONS_B2 += [("jselena", "vox2", 31, 42)] + [("jselena", "vox1", d, 42 + d) for d in (1, 2, 3, 4)]
SESSIONS_B2 += [("longquanph", "vox1", d, 28 + d) for d in (5, 6, 7)]
RERUN_B2 = {("vox2", 11): ("phulongquan02", 66), ("vox2", 26): ("jexinselena", 58),
            ("vox2", 30): ("jexinselena", 59)}
SESSIONS_B2 = [(acc, c, s, v) if (c, s) not in RERUN_B2 else (RERUN_B2[c, s][0], c, s, RERUN_B2[c, s][1])
               for acc, c, s, v in SESSIONS_B2]
# lab_03: F_sparse24, k=8, launch of 2026-10-30: #1-17 kernels/launch_F.log, #18-38 kernels/launch_F_rest.log
FIRST_F = {"qphulong": 93, "phlongquan": 74, "phulongquan02": 73, "quanphulong03": 66,
           "selenajexin": 64, "jexinselena": 68}
SESSIONS_F = [(acc, "vox2", s, FIRST_F[acc] + i) for j, acc in enumerate(FIRST_F)
              for i, s in enumerate(range(5 * j + 1, 5 * j + 6))]
SESSIONS_F += [("jselena", "vox2", 31, 58)] + [("jselena", "vox1", d, 58 + d) for d in (1, 2, 3, 4)]
SESSIONS_F += [("longquanph", "vox1", d, 39 + d) for d in (5, 6, 7)]
# lab_04: F_sparse24x3 (3 routing seeds in one session), k=8, launch of 2026-11-03: kernels/launch_F3.log, no reruns
FIRST_F3 = {"qphulong": 98, "phlongquan": 79, "phulongquan02": 78, "quanphulong03": 71,
            "selenajexin": 69, "jexinselena": 73}
SESSIONS_F3 = [(acc, "vox2", s, FIRST_F3[acc] + i) for j, acc in enumerate(FIRST_F3)
               for i, s in enumerate(range(5 * j + 1, 5 * j + 6))]
SESSIONS_F3 += [("jselena", "vox2", 31, 63)] + [("jselena", "vox1", d, 63 + d) for d in (1, 2, 3, 4)]
SESSIONS_F3 += [("longquanph", "vox1", d, 42 + d) for d in (5, 6, 7)]
# lab_05: F_sparse120, every shard split in two (fullscale --split); wave 1 = first halves, launch of
# 2026-11-08 21:15-21:52 (kernels/schedule_F120_w1.json, kernels/launch_F120_w1.log), same account/shard map as F3
FIRST_F120_W1 = {"qphulong": 103, "phlongquan": 84, "phulongquan02": 83, "quanphulong03": 76,
                 "selenajexin": 74, "jexinselena": 78}
SESSIONS_F120_W1 = [(acc, "vox2", s, FIRST_F120_W1[acc] + i) for j, acc in enumerate(FIRST_F120_W1)
                    for i, s in enumerate(range(5 * j + 1, 5 * j + 6))]
SESSIONS_F120_W1 += [("jselena", "vox2", 31, 68)] + [("jselena", "vox1", d, 68 + d) for d in (1, 2, 3, 4)]
SESSIONS_F120_W1 += [("longquanph", "vox1", d, 45 + d) for d in (5, 6, 7)]
# wave 2 = second halves, launch of 2026-11-09 09:58-10:35 (kernels/schedule_F120_w2.json, launch_F120_w2.log);
# longquanph vox1 06 v54 hung with an empty log, stopped, re-pushed 10:54 as v56 (launch_F120_w2_rerun.log)
FIRST_F120_W2 = {"qphulong": 108, "phlongquan": 89, "phulongquan02": 88, "quanphulong03": 81,
                 "selenajexin": 79, "jexinselena": 83}
SESSIONS_F120_W2 = [(acc, "vox2", s, FIRST_F120_W2[acc] + i) for j, acc in enumerate(FIRST_F120_W2)
                    for i, s in enumerate(range(5 * j + 1, 5 * j + 6))]
SESSIONS_F120_W2 += [("jselena", "vox2", 31, 73)] + [("jselena", "vox1", d, 73 + d) for d in (1, 2, 3, 4)]
SESSIONS_F120_W2 += [("longquanph", "vox1", 5, 53), ("longquanph", "vox1", 6, 56), ("longquanph", "vox1", 7, 55)]
# lab_06: F_sparse24x3 on 15 s windows (--window 3, k 3), launch of 2026-11-13 15:33-16:10 (kernels/schedule_W3.json,
# kernels/launch_W3.log), same account/shard map as F3, no reruns
SESSIONS_W3 = [("qphulong", "vox2", s, 112 + s) for s in range(1, 6)] + [("phlongquan", "vox2", s, 88 + s) for s in range(6, 11)]
SESSIONS_W3 += [("phulongquan02", "vox2", s, 82 + s) for s in range(11, 16)] + [("quanphulong03", "vox2", s, 70 + s) for s in range(16, 21)]
SESSIONS_W3 += [("selenajexin", "vox2", s, 63 + s) for s in range(21, 26)] + [("jexinselena", "vox2", s, 62 + s) for s in range(26, 31)]
SESSIONS_W3 += [("jselena", "vox2", 31, 78)] + [("jselena", "vox1", d, 78 + d) for d in (1, 2, 3, 4)]
SESSIONS_W3 += [("longquanph", "vox1", d, 52 + d) for d in (5, 6, 7)]
# lab_08: F_sparse24x3 on 30 s windows (--window 6, k 2), launch of 2026-11-20 09:05-09:42 (kernels/schedule_W6.json,
# kernels/launch_W6.log), same account/shard map as W3
SESSIONS_W6 = [("qphulong", "vox2", s, 117 + s) for s in range(1, 6)] + [("phlongquan", "vox2", s, 93 + s) for s in range(6, 11)]
SESSIONS_W6 += [("phulongquan02", "vox2", s, 87 + s) for s in range(11, 16)] + [("quanphulong03", "vox2", s, 75 + s) for s in range(16, 21)]
SESSIONS_W6 += [("selenajexin", "vox2", s, 68 + s) for s in range(21, 26)] + [("jexinselena", "vox2", s, 67 + s) for s in range(26, 31)]
SESSIONS_W6 += [("jselena", "vox2", 31, 83)] + [("jselena", "vox1", d, 83 + d) for d in (1, 2, 3, 4)]
SESSIONS_W6 += [("longquanph", "vox1", d, 55 + d) for d in (5, 6, 7)]
# lab_09: P2_s0/1/2 on 30 s windows, two waves (kernels/schedule_L9_w1.json, kernels/launch_L9_w1.log, 2026-11-24
# 22:23-23:00); 5th item = the split's file / folder suffix (vox2 parts h1of2 / h1of3, shard 31 and vox1 whole)
SESSIONS_L9_W1 = [
    ('qphulong', 'vox2', 1, 123, '-h1of2'), ('qphulong', 'vox2', 2, 124, '-h1of2'), ('qphulong', 'vox2', 3, 125, '-h1of2'),
    ('qphulong', 'vox2', 4, 126, '-h1of2'), ('qphulong', 'vox2', 5, 127, '-h1of2'), ('phlongquan', 'vox2', 6, 104, '-h1of2'),
    ('phlongquan', 'vox2', 7, 105, '-h1of2'), ('phlongquan', 'vox2', 8, 106, '-h1of2'), ('phlongquan', 'vox2', 9, 107, '-h1of3'),
    ('phlongquan', 'vox2', 10, 108, '-h1of2'), ('phulongquan02', 'vox2', 11, 103, '-h1of2'), ('phulongquan02', 'vox2', 12, 104, '-h1of2'),
    ('phulongquan02', 'vox2', 13, 105, '-h1of3'), ('phulongquan02', 'vox2', 14, 106, '-h1of2'), ('phulongquan02', 'vox2', 15, 107, '-h1of2'),
    ('quanphulong03', 'vox2', 16, 96, '-h1of3'), ('quanphulong03', 'vox2', 17, 97, '-h1of2'), ('quanphulong03', 'vox2', 18, 98, '-h1of2'),
    ('quanphulong03', 'vox2', 19, 99, '-h1of2'), ('quanphulong03', 'vox2', 20, 100, '-h1of2'), ('selenajexin', 'vox2', 21, 94, '-h1of2'),
    ('selenajexin', 'vox2', 22, 95, '-h1of2'), ('selenajexin', 'vox2', 23, 96, '-h1of2'), ('selenajexin', 'vox2', 24, 97, '-h1of2'),
    ('selenajexin', 'vox2', 25, 98, '-h1of3'), ('jexinselena', 'vox2', 26, 98, '-h1of2'), ('jexinselena', 'vox2', 27, 99, '-h1of2'),
    ('jexinselena', 'vox2', 28, 100, '-h1of2'), ('jexinselena', 'vox2', 29, 101, '-h1of2'), ('jexinselena', 'vox2', 30, 102, '-h1of2'),
    ('jselena', 'vox2', 31, 88, ''), ('jselena', 'vox1', 1, 89, ''), ('jselena', 'vox1', 2, 90, ''),
    ('jselena', 'vox1', 3, 91, ''), ('jselena', 'vox1', 4, 92, ''), ('longquanph', 'vox1', 5, 63, ''),
    ('longquanph', 'vox1', 6, 64, ''), ('longquanph', 'vox1', 7, 65, ''),
]
# wave 2 (kernels/schedule_L9_w2.json, kernels/launch_L9_w2.log, 2026-11-25 09:35-10:08): the other vox2 parts
SESSIONS_L9_W2 = [
    ('qphulong', 'vox2', 1, 128, '-h2of2'), ('qphulong', 'vox2', 2, 129, '-h2of2'), ('qphulong', 'vox2', 3, 130, '-h2of2'),
    ('qphulong', 'vox2', 4, 131, '-h2of2'), ('qphulong', 'vox2', 5, 132, '-h2of2'), ('phlongquan', 'vox2', 6, 109, '-h2of2'),
    ('phlongquan', 'vox2', 7, 110, '-h2of2'), ('phlongquan', 'vox2', 8, 111, '-h2of2'), ('phlongquan', 'vox2', 9, 112, '-h2of3'),
    ('phlongquan', 'vox2', 9, 113, '-h3of3'), ('phulongquan02', 'vox2', 10, 108, '-h2of2'), ('phulongquan02', 'vox2', 11, 109, '-h2of2'),
    ('phulongquan02', 'vox2', 12, 110, '-h2of2'), ('phulongquan02', 'vox2', 13, 111, '-h2of3'), ('phulongquan02', 'vox2', 13, 112, '-h3of3'),
    ('quanphulong03', 'vox2', 14, 101, '-h2of2'), ('quanphulong03', 'vox2', 15, 102, '-h2of2'), ('quanphulong03', 'vox2', 16, 103, '-h2of3'),
    ('quanphulong03', 'vox2', 16, 104, '-h3of3'), ('quanphulong03', 'vox2', 17, 105, '-h2of2'), ('selenajexin', 'vox2', 18, 99, '-h2of2'),
    ('selenajexin', 'vox2', 19, 100, '-h2of2'), ('selenajexin', 'vox2', 20, 101, '-h2of2'), ('selenajexin', 'vox2', 21, 102, '-h2of2'),
    ('selenajexin', 'vox2', 22, 103, '-h2of2'), ('jexinselena', 'vox2', 23, 103, '-h2of2'), ('jexinselena', 'vox2', 24, 104, '-h2of2'),
    ('jexinselena', 'vox2', 25, 105, '-h2of3'), ('jexinselena', 'vox2', 25, 106, '-h3of3'), ('jexinselena', 'vox2', 26, 107, '-h2of2'),
    ('jselena', 'vox2', 27, 93, '-h2of2'), ('jselena', 'vox2', 28, 94, '-h2of2'), ('jselena', 'vox2', 29, 95, '-h2of2'),
    ('jselena', 'vox2', 30, 96, '-h2of2'),
]
SETS = {"k8": SESSIONS, "allclips_B": SESSIONS_ALL, "hz20_B": SESSIONS_HZ20, "B2": SESSIONS_B2,
        "F": SESSIONS_F, "F3": SESSIONS_F3, "F120_w1": SESSIONS_F120_W1, "F120_w2": SESSIONS_F120_W2,
        "W3": SESSIONS_W3, "W6": SESSIONS_W6, "L9_w1": SESSIONS_L9_W1, "L9_w2": SESSIONS_L9_W2}
HALF = {"F120_w1": "-h1of2", "F120_w2": "-h2of2"}   # file / folder suffix of a split set


def shard_tag(corpus, shard):
    return f"shard{shard:02d}" if corpus == "vox2" else f"dev_{shard:02d}"


def list_files(acc, version):
    from kaggle.api.kaggle_api_extended import KaggleApi
    from kagglesdk.kernels.types.kernels_api_service import ApiListKernelSessionOutputRequest
    os.environ["KAGGLE_API_TOKEN"] = os.path.expanduser(f"~/.kaggle/accounts/{acc}.token")
    api = KaggleApi()
    api.authenticate()
    files, token = [], None
    with api.build_kaggle_client() as k:
        while True:
            r = ApiListKernelSessionOutputRequest()
            r.user_name, r.kernel_slug, r.version_label = acc, NOTEBOOK[acc][0], f"v{version}"
            r.page_size = 200
            if token:
                r.page_token = token
            resp = k.kernels.kernels_api_client.list_kernel_session_output(r)
            files += list(resp.files or [])
            token = resp.next_page_token
            if not token:
                return files


def download(url, path, tries=8):
    """Resumes from <path>.part after a dropped connection; a server that ignores Range restarts the file."""
    tmp = path + ".part"
    for attempt in range(1, tries + 1):
        have = os.path.getsize(tmp) if os.path.exists(tmp) else 0
        try:
            with requests.get(url, stream=True, timeout=(30, 120),
                              headers={"Range": f"bytes={have}-"} if have else {}) as r:
                if r.status_code == 416:       # the .part already holds the whole file
                    break
                r.raise_for_status()
                with open(tmp, "ab" if r.status_code == 206 else "wb") as f:
                    for chunk in r.iter_content(1 << 22):
                        f.write(chunk)
            break
        except requests.exceptions.RequestException as e:
            print(f"    {os.path.basename(path)}: try {attempt}/{tries} dropped at "
                  f"{os.path.getsize(tmp) if os.path.exists(tmp) else 0} bytes ({type(e).__name__})", flush=True)
            if attempt == tries:
                raise
            time.sleep(10 * attempt)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "outputs"))
    ap.add_argument("--only", choices=("vox1", "vox2"))
    ap.add_argument("--list", action="store_true", help="only list, download nothing")
    ap.add_argument("--set", choices=SETS, default="k8")
    ap.add_argument("--shards", type=int, nargs="+", help="only these shard numbers")
    a = ap.parse_args()
    done, pending = 0, []
    for acc, corpus, shard, v, *suf in SETS[a.set]:
        if (a.only and corpus != a.only) or (a.shards and shard not in a.shards):
            continue
        tag = shard_tag(corpus, shard) + (suf[0] if suf else HALF.get(a.set, ""))
        dst = os.path.join(a.out, f"{corpus}_{tag}")
        name = f"{acc}/{NOTEBOOK[acc][0]} v{v} {corpus} {tag}"
        if os.path.exists(os.path.join(dst, "summary.json")):
            print(f"{name}: already here", flush=True)
            done += 1
            continue
        try:
            files = list_files(acc, v)
        except Exception as e:   # noqa: BLE001
            print(f"{name}: LIST FAILED {str(e)[:120]}", flush=True)
            pending.append(name)
            continue
        names = [f.file_name for f in files]
        fps = [n for n in names if n.startswith("fp_") and n.endswith(".npz")]
        if not fps or not all(tag in n and f"__{corpus}__" in n for n in fps):
            print(f"{name}: UNEXPECTED FILES {names}", flush=True)
            pending.append(name)
            continue
        if "summary.json" not in names:
            print(f"{name}: not finished ({names})", flush=True)
            pending.append(name)
            continue
        mb = sum(int(getattr(f, "total_bytes", 0) or getattr(f, "size", 0) or 0) for f in files) / 1e6
        print(f"{name}: {names} ({mb:.0f} MB)", flush=True)
        if a.list:
            continue
        os.makedirs(dst, exist_ok=True)
        # summary.json last: its presence marks a complete folder
        try:
            for f in sorted(files, key=lambda f: f.file_name == "summary.json"):
                download(f.url, os.path.join(dst, f.file_name))
        except requests.exceptions.RequestException as e:   # keep going; the next run picks this folder up again
            print(f"{name}: DOWNLOAD FAILED {type(e).__name__}", flush=True)
            pending.append(name)
            continue
        print(f"    -> {dst}", flush=True)
        done += 1
    print(f"\n{done} complete, {len(pending)} pending/problem: {pending}")


if __name__ == "__main__":
    main()

"""fetch_outputs.py — download finished feature sessions (any version, not only the latest).

Sessions = the full-run rows of kernels/PUSH_LOG.md (label "ceiling features <corpus> s<NN> ...",
no "limit="); for a shard pushed more than once the latest push wins. A session counts as finished
when its output has summary.json; finished folders are not re-downloaded.
-> <out>/<corpus>__<shard dir>/ (the folder features.py wrote) + <out>/summaries/<corpus>_<NN>.json

  python fetch_outputs.py [--out outputs] [--list] [--only vox1] [--shards 1-19]
"""
import argparse
import os
import re
import sys

import requests

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from launch import NOTEBOOK   # noqa: E402


def sessions():
    out = {}
    for line in open(os.path.join(HERE, "kernels", "PUSH_LOG.md")):
        c = [x.strip() for x in line.split("|")]
        if len(c) < 7 or not c[4].isdigit():
            continue
        m = re.match(r"ceiling features (vox[12]) s(\d+) ", c[5])
        if m and "limit=" not in c[5]:
            out[(m.group(1), int(m.group(2)))] = (c[2], int(c[4]))
    return out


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
            r.user_name, r.kernel_slug, r.version_label, r.page_size = acc, NOTEBOOK[acc][0], f"v{version}", 200
            if token:
                r.page_token = token
            resp = k.kernels.kernels_api_client.list_kernel_session_output(r)
            files += list(resp.files or [])
            token = resp.next_page_token
            if not token:
                return files


def download(url, path, tries=4):
    for t in range(tries):
        try:
            tmp = path + ".part"
            with requests.get(url, stream=True, timeout=60) as r:
                r.raise_for_status()
                with open(tmp, "wb") as f:
                    for chunk in r.iter_content(1 << 22):
                        f.write(chunk)
            os.replace(tmp, path)
            return
        except Exception as e:   # noqa: BLE001
            print(f"    attempt {t + 1} failed: {str(e)[:120]}", flush=True)
    raise RuntimeError(f"download failed: {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "outputs"))
    ap.add_argument("--only", choices=("vox1", "vox2"))
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--shards", help="shard range, e.g. 1-19 (with --only)")
    a = ap.parse_args()
    done, pending = 0, []
    os.makedirs(os.path.join(a.out, "summaries"), exist_ok=True)
    for (corpus, shard), (acc, v) in sorted(sessions().items()):
        if a.only and corpus != a.only:
            continue
        if a.shards and not int(a.shards.split("-")[0]) <= shard <= int(a.shards.split("-")[-1]):
            continue
        name = f"{acc} v{v} {corpus} {shard:02d}"
        summ = os.path.join(a.out, "summaries", f"{corpus}_{shard:02d}.json")
        if os.path.exists(summ):
            done += 1
            continue
        try:
            files = list_files(acc, v)
        except Exception as e:   # noqa: BLE001
            print(f"{name}: LIST FAILED {str(e)[:120]}", flush=True)
            pending.append(name)
            continue
        names = [f.file_name for f in files]
        if "summary.json" not in names:
            print(f"{name}: not finished ({len(names)} files)", flush=True)
            pending.append(name)
            continue
        dirs = {os.path.dirname(n) for n in names if "/" in n}
        if len(dirs) != 1 or not next(iter(dirs)).startswith(f"{corpus}__"):
            print(f"{name}: UNEXPECTED FILES {names}", flush=True)
            pending.append(name)
            continue
        print(f"{name}: {len(names)} files", flush=True)
        if a.list:
            continue
        for f in sorted(files, key=lambda f: f.file_name == "summary.json"):     # summary.json last
            dst = summ if f.file_name == "summary.json" else os.path.join(a.out, f.file_name)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            download(f.url, dst)
        done += 1
    print(f"\n{done} complete, {len(pending)} pending/problem: {pending}")


if __name__ == "__main__":
    main()

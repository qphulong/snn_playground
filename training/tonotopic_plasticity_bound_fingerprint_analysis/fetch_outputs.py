"""fetch_outputs.py — download the outputs of the 38 full-scale sessions (any version, not only latest).

`kaggle kernels output owner/slug/<N>` drops the version; the API itself accepts it as
version_label="v<N>" (a bare "<N>" gives 404). One folder per session: outputs/<corpus>_<shard>/.
Sessions without summary.json (not finished) are skipped; finished folders are not re-downloaded.

  python fetch_outputs.py [--out outputs] [--only vox1] [--list]
"""
import argparse
import os
import sys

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


def download(url, path):
    tmp = path + ".part"
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(1 << 22):
                f.write(chunk)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "outputs"))
    ap.add_argument("--only", choices=("vox1", "vox2"))
    ap.add_argument("--list", action="store_true", help="only list, download nothing")
    a = ap.parse_args()
    done, pending = 0, []
    for acc, corpus, shard, v in SESSIONS:
        if a.only and corpus != a.only:
            continue
        tag = shard_tag(corpus, shard)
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
        print(f"{name}: {names}", flush=True)
        if a.list:
            continue
        os.makedirs(dst, exist_ok=True)
        # summary.json last: its presence marks a complete folder
        for f in sorted(files, key=lambda f: f.file_name == "summary.json"):
            download(f.url, os.path.join(dst, f.file_name))
        print(f"    -> {dst}", flush=True)
        done += 1
    print(f"\n{done} complete, {len(pending)} pending/problem: {pending}")


if __name__ == "__main__":
    main()

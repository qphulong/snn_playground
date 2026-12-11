"""fetch_gpu11.py — list / download lab_11 GPU session outputs (history_*.json always; --ckpt also best_*.pt).
  python fetch_gpu11.py acc/slug@version ... --out outputs_gpu [--list] [--ckpt]
-> outputs_gpu/<acc>__<slug>__v<version>/<file>"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fetch_outputs as FO   # noqa: E402


def list_out(acc, slug, version):
    from kaggle.api.kaggle_api_extended import KaggleApi
    from kagglesdk.kernels.types.kernels_api_service import ApiListKernelSessionOutputRequest
    os.environ["KAGGLE_API_TOKEN"] = os.path.expanduser(f"~/.kaggle/accounts/{acc}.token")
    api = KaggleApi()
    api.authenticate()
    files, token = [], None
    with api.build_kaggle_client() as k:
        while True:
            r = ApiListKernelSessionOutputRequest()
            r.user_name, r.kernel_slug, r.version_label, r.page_size = acc, slug, f"v{version}", 200
            if token:
                r.page_token = token
            resp = k.kernels.kernels_api_client.list_kernel_session_output(r)
            files += list(resp.files or [])
            token = resp.next_page_token
            if not token:
                return files


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("targets", nargs="+")
    ap.add_argument("--out", default="outputs_gpu")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--ckpt", action="store_true", help="also download best_*.pt")
    a = ap.parse_args()
    for t in a.targets:
        nb, v = t.split("@")
        acc, slug = nb.split("/")
        files = list_out(acc, slug, int(v.lstrip("v")))
        names = sorted(os.path.basename(f.file_name) for f in files)
        print(f"{t}: {len(files)} files: {[n for n in names if n.endswith(('.json', '.pt'))]}", flush=True)
        if a.list:
            continue
        d = os.path.join(HERE, a.out, f"{acc}__{slug}__v{v.lstrip('v')}")
        os.makedirs(d, exist_ok=True)
        for f in files:
            n = os.path.basename(f.file_name)
            if n.startswith("history_") or (a.ckpt and n.startswith("best_")):
                FO.download(f.url, os.path.join(d, n))

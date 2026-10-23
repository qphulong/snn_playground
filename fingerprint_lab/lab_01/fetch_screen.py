"""fetch_screen.py — download finished fp-rate-screen sessions (any version, not only the latest).

  python fetch_screen.py qphulong:1-5 phlongquan:1-5 [--npz]

For each <account>:<version> whose output already has summary.json: eval_*.json -> results/,
logs/* -> results/logs/kaggle_<account>_v<N>/, and with --npz runs/*.npz -> runs/.
Prints one line per version: done (+ evals) / not finished yet.
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from fetch_outputs import download   # noqa: E402

SLUG = "fp-rate-screen"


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
            r.user_name, r.kernel_slug, r.version_label = acc, SLUG, f"v{version}"
            r.page_size = 200
            if token:
                r.page_token = token
            resp = k.kernels.kernels_api_client.list_kernel_session_output(r)
            files += list(resp.files or [])
            token = resp.next_page_token
            if not token:
                return files


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("targets", nargs="+", help="account:N or account:A-B")
    ap.add_argument("--npz", action="store_true")
    a = ap.parse_args()
    for t in a.targets:
        acc, vs = t.split(":")
        lo, hi = (int(x) for x in vs.split("-")) if "-" in vs else (int(vs), int(vs))
        for v in range(lo, hi + 1):
            try:
                files = list_files(acc, v)
            except Exception as e:                       # noqa: BLE001
                print(f"{acc} v{v}: not finished yet ({type(e).__name__})")
                continue
            names = {f.file_name: f.url for f in files}
            if "summary.json" not in names:
                print(f"{acc} v{v}: not finished yet ({len(names)} files)")
                continue
            got = []
            for n, url in names.items():
                base = os.path.basename(n)
                if base.startswith("eval_") and base.endswith(".json") and "/" not in n:
                    dst = os.path.join(HERE, "results", base)
                    if os.path.exists(dst):              # e.g. the same version also run locally
                        dst = dst.replace(".json", f".kaggle_{acc}_v{v}.json")
                elif n.startswith("logs/"):
                    dst = os.path.join(HERE, "results", "logs", f"kaggle_{acc}_v{v}", base)
                elif n.startswith("runs/") and a.npz:
                    dst = os.path.join(HERE, "runs", base)
                elif n == "summary.json":
                    dst = os.path.join(HERE, "results", "logs", f"kaggle_{acc}_v{v}", "summary.json")
                else:
                    continue
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                download(url, dst)
                got.append(base)
            print(f"{acc} v{v}: done -> {sorted(g for g in got if g.startswith('eval_'))}")


if __name__ == "__main__":
    main()

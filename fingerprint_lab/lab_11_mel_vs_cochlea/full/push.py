"""push.py — push a generated kernel as <account> and record it in kernels/PUSH_LOG.md.

  python push.py kernels/qphulong__prepare-fingerprint-triplet-stdp [--note "..."]

The account is the owner in kernel-metadata.json; its token is ~/.kaggle/accounts/<account>.token.
"""
import argparse
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from build_kaggle_notebook import log_push   # noqa: E402

KAGGLE = os.path.join(HERE, "..", "..", "..", "venv", "bin", "kaggle")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kernel_dir")
    ap.add_argument("--note", default="")
    a = ap.parse_args()
    account = json.load(open(os.path.join(a.kernel_dir, "kernel-metadata.json")))["id"].split("/")[0]
    env = dict(os.environ, KAGGLE_API_TOKEN=os.path.expanduser(f"~/.kaggle/accounts/{account}.token"))
    r = subprocess.run([KAGGLE, "kernels", "push", "-p", a.kernel_dir], env=env,
                       capture_output=True, text=True)
    print(r.stdout.strip(), r.stderr.strip())
    m = re.search(r"Kernel version (\d+) successfully pushed", r.stdout)
    if not m:
        sys.exit("push failed, nothing logged")
    log_push(a.kernel_dir, int(m.group(1)), account, a.note)
    print("logged version", m.group(1))


if __name__ == "__main__":
    main()

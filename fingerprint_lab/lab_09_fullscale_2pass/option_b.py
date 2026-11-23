"""option_b.py — lab_08 option B, unattended: 2 more backend seeds for the 15 s system (dataset v29, lab 6 v86) and
for the 30 s system (dataset v30 = latest, v92). Same settings as v86 / v92 except --seed (default 1234 -> 1235, 1236).

  python option_b.py push [w6]       # build + push the 4 runs (or only names starting with w6) (retries on network errors), writes kernels/option_b.json
  python option_b.py watch           # poll every version until all have ended (never cancels), then summarize
  python option_b.py summarize       # logs per version -> results/option_b.json + results/logs/backend_v*_*.log

15 s runs: phlongquan ann-backend-triplet-fingerprints, data pinned with build_ann_notebook --data-version 29.
30 s runs: qphulong ann-backend-triplet-fingerprints, latest dataset (as v92).
"""
import json
import os
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
PY = sys.executable
SLUG = "ann-backend-triplet-fingerprints"
STATE = os.path.join(HERE, "kernels", "option_b.json")
BASE = "--version F_sparse24 --join F_sparse24_s1,F_sparse24_s2"
RUNS = [  # (name, owner, data_version, seed)
    ("w3_seed1235", "phlongquan", 29, 1235),
    ("w3_seed1236", "phlongquan", 29, 1236),
    ("w6_seed1235", "qphulong", None, 1235),
    ("w6_seed1236", "qphulong", None, 1236),
]
REFERENCE = {"w3_seed1234": ("qphulong", 86), "w6_seed1234": ("qphulong", 92)}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def retry(fn, what, tries=20, wait=60):
    for i in range(1, tries + 1):
        try:
            return fn()
        except Exception as e:   # noqa: BLE001  (network drops: retry)
            log(f"{what}: try {i}/{tries} failed: {type(e).__name__}: {str(e)[:200]}")
            if i == tries:
                raise
            time.sleep(wait)


def load():
    return json.load(open(STATE)) if os.path.exists(STATE) else {}


def save(st):
    json.dump(st, open(STATE, "w"), indent=1)


def push(only=""):
    st = load()
    for name, owner, dv, seed in RUNS:
        if not name.startswith(only):
            continue
        if name in st:
            log(f"{name}: already pushed as {owner} v{st[name]['version']}")
            continue
        cmd = [PY, os.path.join(HERE, "build_ann_notebook.py"), "--family", "F", "--epochs", "40", "--owner", owner,
               "--extra", f"{BASE} --seed {seed}"] + (["--data-version", str(dv)] if dv else [])
        subprocess.run(cmd, check=True, cwd=HERE)
        kd = os.path.join("kernels", f"{owner}__{SLUG}")

        def one():
            r = subprocess.run([PY, "push.py", kd, "--note", f"lab_08 option B {name} (approved)"], cwd=HERE,
                               capture_output=True, text=True)
            m = re.search(r"logged version (\d+)", r.stdout)
            if not m:
                raise RuntimeError((r.stdout + r.stderr)[-300:])
            return int(m.group(1))
        v = retry(one, f"push {name}", tries=10, wait=60)
        st[name] = dict(owner=owner, version=v, seed=seed, data_version=dv or 30)
        save(st)
        log(f"{name}: pushed {owner} v{v}")
        time.sleep(60)


def watch(every=300):
    import watch_sessions as w
    st = load()
    apis = {}
    while True:
        left = []
        for name, r in st.items():
            if r.get("end"):
                continue
            api = apis.get(r["owner"]) or apis.setdefault(r["owner"], retry(lambda: w.api_for(r["owner"]), "auth"))
            try:
                s, fail = w.status(api, r["owner"], SLUG, r["version"])
            except Exception as e:   # noqa: BLE001
                log(f"{name}: status failed ({type(e).__name__}), retry next round")
                left.append(name)
                continue
            if s != r.get("last"):
                log(f"{name} {r['owner']} v{r['version']}: {s} {fail[:200]}")
                r["last"] = s
            if s in ("COMPLETE", "ERROR", "CANCEL_ACKNOWLEDGED", "CANCEL_REQUESTED"):
                r["end"] = s
            else:
                left.append(name)
            save(st)
        if not left:
            break
        time.sleep(every)
    log("all ended:", {n: r["end"] for n, r in st.items()})
    summarize()


def parse(txt):
    eps = {}
    for m in re.finditer(r"ep (\d+): loss [\d.]+ acc [\d.]+ \| vox1 EER ([\d.]+) \(leaky ([\d.]+)\) rank1 ([\d.]+)", txt):
        eps[int(m[1])] = (float(m[2]), float(m[4]))
    e = [eps[i][0] for i in sorted(eps)]
    if not e:
        return None
    b = min(range(len(e)), key=lambda i: e[i])
    return dict(epochs=len(e), best=e[b], best_epoch=b, rank1_best=eps[b][1],
                mean10_39=sum(e[10:40]) / len(e[10:40]) if len(e) > 10 else None, final=e[-1], curve=e,
                seed_line=bool(re.search(r"'seed': \d+", txt)), seed=int(re.search(r"'seed': (\d+)", txt)[1]))


def summarize():
    import watch_sessions as w
    st = load()
    todo = dict({n: (r["owner"], r["version"]) for n, r in st.items()}, **REFERENCE)
    out = {}
    for name, (owner, v) in todo.items():
        api = retry(lambda: w.api_for(owner), "auth")
        ev, err = retry(lambda: w.read_log(api, owner, SLUG, v, 180), f"log {name}")
        txt = "".join(e.get("data", "") for e in ev)
        open(os.path.join(HERE, "results", "logs", f"backend_{name}_{owner}_v{v}.log"), "w").write(txt)
        p = parse(txt)
        dv = re.search(r"dataset v(\d+): (\d+) file sizes match", txt)
        out[name] = dict(owner=owner, version=v, log_error=err, data_check=dv.group(0) if dv else None, **(p or {}))
        log(name, owner, f"v{v}", "no epochs parsed" if not p else
            f"seed {p['seed']} best {p['best']:.4f} (ep {p['best_epoch']}) mean10-39 {p['mean10_39']:.4f} "
            f"final {p['final']:.4f}", "|", out[name]["data_check"])
    for sysname in ("w3", "w6"):
        rs = [out[n] for n in out if n.startswith(sysname) and out[n].get("best")]
        for k in ("best", "mean10_39", "final"):
            xs = [r[k] for r in rs]
            if xs:
                m = sum(xs) / len(xs)
                sd = (sum((x - m) ** 2 for x in xs) / (len(xs) - 1)) ** 0.5 if len(xs) > 1 else float("nan")
                out[f"{sysname}_{k}"] = dict(n=len(xs), mean=m, sd=sd, min=min(xs), max=max(xs))
                log(f"{sysname} {k}: n {len(xs)} mean {m:.4f} sd {sd:.4f} range {min(xs):.4f}-{max(xs):.4f}")
    json.dump(out, open(os.path.join(HERE, "results", "option_b.json"), "w"), indent=1)
    log("-> results/option_b.json")


if __name__ == "__main__":
    {"push": push, "watch": watch, "summarize": summarize}[sys.argv[1]](*sys.argv[2:])

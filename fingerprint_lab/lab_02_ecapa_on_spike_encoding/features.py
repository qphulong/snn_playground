"""features.py — input-layer spike counts of every encoding (+ log-mel), one shard, flat output.

  python features.py --corpus vox2 --root /kaggle/input/vox2-voices-200person-shard01 --out /kaggle/working \
      --aug-copies 1
  python features.py --corpus vox1 --root /kaggle/input/vox1-voices/dev_01 --out /kaggle/working

Same clips and the same corrupted copies as the SNN full scale and lab_02_ceiling (features.py there):
up to --per-session 8 picks per session, each up to 8 s, babble pool = 32 clips of the shard,
corruption seed = label_seed(label, 1000 + copy). Spike noise seed = label_seed(label, 2000 + copy).
Per row (clean and each augmented copy), from one decode and one 64-channel filterbank:
  <enc>.npy  (F, 40) uint8   spike counts per 10 ms of the 80 input neurons, 4-bit packed (pack4)
  mel.npy    (F, 80) uint8   quantised log-mel (the mel80 reference), every pick
Output, prefix <corpus>_sNN__ (NN from the shard dir name): <enc>.npy + <enc>_off.npy (N+1) for the six
encodings, mel.npy + mel_off.npy, person / session / label / aug_kind / rank .npy, meta.json (rows,
jobs, mean rate per encoding on the clean rows, timing). meta.json is written last; a shard whose
meta.json exists is skipped.
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import multiprocessing as mp
import re
import shutil
import sys
import time
import zlib
from pathlib import Path

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import calibrate as C                                      # noqa: E402
import spike_encodings as S                                # noqa: E402
from picks import enumerate_shard, label_seed              # noqa: E402
from snnfp import audio, encoders as E                     # noqa: E402

CAL = os.path.join(HERE, "calibration", "calibration_spikes.json")
_W = {}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def prefix(corpus, root):
    m = re.search(r"(?:shard|dev_)(\d+)$", Path(root).name)
    assert m, f"cannot read the shard number from {root}"
    return f"{corpus}_s{int(m.group(1)):02d}__"


def _init(cal, max_ms, babble_paths):
    _W["cal"], _W["max_ms"] = cal, max_ms
    pool = [s for s in (audio.load(p, max_ms) for p in babble_paths) if s is not None]
    _W["aug"] = audio.Augmenter(babble_pool=pool)


def _one(job):
    e, copy = job
    sig = audio.load(e["path"], _W["max_ms"])
    if sig is None:
        return None
    kind, label = "", e["label"]
    if copy > 0:
        sig, kind = _W["aug"](sig, np.random.default_rng(label_seed(label, 1000 + copy)))
        label = f"{label}#aug{copy}"
    sp = S.spikes(sig, _W["cal"], label_seed(label, 2000 + copy), fb=E.filterbank(sig))
    return (e, label, kind, {k: S.pack4(c.T) for k, c in sp.items()}, S.mel80(sig),
            {k: int(c.sum()) for k, c in sp.items()}, len(sig) / E.SR)


def run_shard(a, cal):
    pre = prefix(a.corpus, a.root)
    name = Path(a.root).name
    if os.path.exists(os.path.join(a.out, f"{pre}meta.json")):
        log(f"[{name}] done, skip")
        return
    ents = enumerate_shard(a.root, a.per_session)
    if a.limit:
        ents = ents[:a.limit]
    rng = np.random.default_rng(zlib.crc32(name.encode()))           # = fullscale's babble pick
    babble = [ents[k]["path"] for k in rng.choice(len(ents), min(32, len(ents)), replace=False)]
    jobs = [(e, c) for e in ents for c in range(1 + a.aug_copies)]
    log(f"[{name}] {len(ents)} clips x {1 + a.aug_copies} = {len(jobs)} rows -> {pre}*")
    rows, t0 = [], time.time()
    with mp.get_context("fork").Pool(a.workers, _init, (cal, a.max_ms, babble)) as pool:
        for n, r in enumerate(pool.imap(_one, jobs, 8), 1):
            if r is not None:
                rows.append(r)
            if n % 2000 == 0 or n == len(jobs):
                el = time.time() - t0
                log(f"[{name}] {n}/{len(jobs)} rows {el:.0f}s eta {el / n * (len(jobs) - n):.0f}s "
                    f"({n - len(rows)} undecodable)")
    tmp = os.path.join(a.out, f".tmp_{pre}")
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    off = lambda arrs: np.concatenate([[0], np.cumsum([len(x) for x in arrs])]).astype(np.int64)  # noqa: E731
    for k in S.ENCODINGS:
        np.save(os.path.join(tmp, f"{k}.npy"), np.concatenate([r[3][k] for r in rows]))
        np.save(os.path.join(tmp, f"{k}_off.npy"), off([r[3][k] for r in rows]))
    np.save(os.path.join(tmp, "mel.npy"), np.concatenate([r[4] for r in rows]))
    np.save(os.path.join(tmp, "mel_off.npy"), off([r[4] for r in rows]))
    for k, f in (("person", lambda r: r[0]["person_id"]), ("session", lambda r: r[0]["session_id"]),
                 ("label", lambda r: r[1]), ("aug_kind", lambda r: r[2])):
        np.save(os.path.join(tmp, f"{k}.npy"), np.array([f(r) for r in rows]))
    np.save(os.path.join(tmp, "rank.npy"), np.array([r[0]["rank"] for r in rows], np.int8))
    clean = [r for r in rows if r[2] == ""]
    dur = sum(r[6] for r in clean)
    meta = dict(corpus=a.corpus, shard=name, prefix=pre, rows=len(rows), jobs=len(jobs), per_session=a.per_session,
                aug_copies=a.aug_copies, max_ms=a.max_ms, bin_ms=10, encodings=list(S.ENCODINGS),
                calibration=os.path.basename(a.cal),
                hz={k: sum(r[5][k] for r in clean) / (80 * dur) for k in S.ENCODINGS} if dur else {},
                sec_per_row_worker=(time.time() - t0) * a.workers / max(len(jobs), 1))
    json.dump(meta, open(os.path.join(tmp, "meta.json"), "w"), indent=1)
    for f in sorted(os.listdir(tmp), key=lambda f: f == "meta.json"):          # meta.json last
        os.replace(os.path.join(tmp, f), os.path.join(a.out, pre + f))
    os.rmdir(tmp)
    mb = sum(os.path.getsize(os.path.join(a.out, f)) for f in os.listdir(a.out) if f.startswith(pre)) / 1e6
    log(f"[{name}] {len(rows)} rows ({mb:.0f} MB, {meta['sec_per_row_worker']:.3f} s/row/worker) | Hz "
        + " ".join(f"{k} {v:.1f}" for k, v in meta["hz"].items()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True, choices=("vox2", "vox1"))
    ap.add_argument("--root", required=True, help="one shard directory")
    ap.add_argument("--out", required=True)
    ap.add_argument("--cal", default=CAL)
    ap.add_argument("--aug-copies", type=int, default=0)
    ap.add_argument("--per-session", type=int, default=8)
    ap.add_argument("--max-ms", type=int, default=8000)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    ap.add_argument("--limit", type=int, default=0, help="debug: clips per shard")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    cal = C.load(a.cal)
    log(f"calibration {os.path.basename(a.cal)}: target {cal['target_hz']} Hz")
    run_shard(a, cal)
    log("done")


if __name__ == "__main__":
    main()

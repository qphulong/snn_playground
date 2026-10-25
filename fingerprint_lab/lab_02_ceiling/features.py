"""features.py — per-clip input frames for the ceiling models, one folder per shard.

  python features.py --corpus vox2 --roots "/kaggle/input/datasets/qphulong/vox2-voices-200person-shard*" \
      --out /kaggle/working --aug-copies 1
  python features.py --corpus vox1 --roots "/kaggle/input/datasets/qphulong/vox1-voices/dev_*" --out ...

Same clips and the same corrupted copies as the SNN full scale (lab_02/fullscale.py): up to
--per-session 8 picks per session (one seeded permutation per session), each clip up to 8 s,
babble pool = 32 clips of the shard, corruption seed = label_seed(label, 1000 + copy).

Per clip (clean and each augmented copy):
  zca  (F, 20) int8   the SNN encoder's whitened bands z = W (dB_20 - mu), 10 ms frames, clipped to
                      +-Z_CLIP (the ON/OFF drive saturates there) and quantised: z = q / ZQ.
                      The SNN's 80-channel drive (ON/OFF x sust/onset) is rebuilt from z (zca80()).
  mel  (F, 80) uint8  ECAPA recipe log-mel (pre-emphasis 0.97, n_fft 512, hamming 400, hop 160,
                      20-7600 Hz, log(x + 1e-6)), quantised: logmel = q * MQ + M0. Only for
                      clips whose pick rank in the session permutation is < --mel-k (the nested
                      k = 2 subset), and their augmented copies.
Output <out>/<corpus>__<shard>/: zca.npy, zca_off.npy (N+1), mel.npy, mel_off.npy (N+1; empty
rows where no mel), person.npy, session.npy, label.npy, aug_kind.npy, rank.npy, meta.json.
A finished folder is skipped; a part-finished shard restarts (shards are ~2 h each).
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import glob
import json
import multiprocessing as mp
import shutil
import sys
import time
import zlib
from pathlib import Path

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from snnfp import audio, encoders as E   # noqa: E402

AUDIO_EXTS = {".m4a", ".wav", ".flac"}
ZQ = 40.0                                  # zca: z = q / ZQ, |q| <= 120
MQ, M0 = 0.15, -14.0                       # mel: logmel = q * MQ + M0, q in 0..255
CAL = os.path.join(HERE, "calibration", "calibration_B_hz20_in20.json")
_W = {}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def label_seed(label, replicate=0):          # = lab_02 snnfp/extract.label_seed
    return (zlib.crc32(label.encode()) + 7919 * replicate) & 0x7FFFFFFF


def enumerate_shard(root, per_session):
    """= lab_02 fullscale.enumerate_shard, plus each pick's rank in the session permutation."""
    sessions = {}
    for f in sorted(Path(root).rglob("*")):
        if f.suffix.lower() in AUDIO_EXTS and f.is_file():
            sessions.setdefault((f.parent.parent.name, f.parent.name), []).append(f)
    out = []
    for (pid, sid), files in sorted(sessions.items()):
        rng = np.random.default_rng(zlib.crc32(f"{pid}/{sid}".encode()))
        perm = rng.permutation(len(files))[:per_session or None]
        rank = {int(k): r for r, k in enumerate(perm)}
        for k in sorted(perm):
            f = files[k]
            out.append(dict(person_id=pid, session_id=sid, path=str(f), label=f"{pid}/{sid}/{f.name}",
                            rank=rank[int(k)]))
    return out


def load_zca():
    z = json.load(open(CAL))["zca"]
    return dict(mu=np.asarray(z["mu"], np.float64), W=np.asarray(z["W"], np.float64))


def zca_frames(sig, zca):
    """(F, 20) float: the whitened bands the SNN encoder computes (before ON/OFF and 1 ms)."""
    fb = E.filterbank(sig)
    return (zca["W"] @ (E.coch20_dbn(fb) - zca["mu"][:, None])).T


def zca80(zq):
    """int8 (F, 20) -> (F, 80) float32: per band (sust ON, onset ON, sust OFF, onset OFF), the SNN
    input layout at 10 ms frames (sust = clip(+-z/3, 0, 1); onset = its rectified frame difference)."""
    z = zq.astype(np.float32) / ZQ
    on, off = np.clip(z / E.Z_CLIP, 0, 1), np.clip(-z / E.Z_CLIP, 0, 1)
    d = lambda x: np.maximum(np.diff(x, axis=0, prepend=x[:1]), 0)   # noqa: E731
    return np.stack([on, d(on), off, d(off)], axis=2).reshape(len(z), 80)


_MEL = {}


def logmel(sig):
    """(F, 80) ECAPA (TaoRuijie) fbank front-end, without its per-crop mean normalisation."""
    import torch
    import torchaudio
    if "fb" not in _MEL:
        torch.set_num_threads(1)
        _MEL["fb"] = torchaudio.transforms.MelSpectrogram(
            sample_rate=16000, n_fft=512, win_length=400, hop_length=160, f_min=20, f_max=7600,
            window_fn=torch.hamming_window, n_mels=80)
    x = torch.from_numpy(sig.astype(np.float32))[None]
    x = torch.cat([x[:, :1], x[:, 1:] - 0.97 * x[:, :-1]], 1)
    with torch.no_grad():
        m = _MEL["fb"](x)[0] + 1e-6
    return m.log().T.numpy()


def _init(zca, max_ms, babble_paths):
    _W["zca"], _W["max_ms"] = zca, max_ms
    pool = [s for s in (audio.load(p, max_ms) for p in babble_paths) if s is not None]
    _W["aug"] = audio.Augmenter(babble_pool=pool)


def _one(job):
    e, copy, want_mel = job
    sig = audio.load(e["path"], _W["max_ms"])
    if sig is None:
        return None
    kind, label = "", e["label"]
    if copy > 0:
        sig, kind = _W["aug"](sig, np.random.default_rng(label_seed(label, 1000 + copy)))
        label = f"{label}#aug{copy}"
    z = np.clip(np.rint(zca_frames(sig, _W["zca"]) * ZQ), -E.Z_CLIP * ZQ, E.Z_CLIP * ZQ).astype(np.int8)
    m = (np.clip(np.rint((logmel(sig) - M0) / MQ), 0, 255).astype(np.uint8) if want_mel
         else np.zeros((0, 80), np.uint8))
    return e, label, kind, z, m


def run_shard(a, root, zca):
    name = Path(root).name
    out = os.path.join(a.out, f"{a.corpus}__{name}")
    if os.path.exists(os.path.join(out, "meta.json")):
        log(f"[{name}] done, skip")
        return
    ents = enumerate_shard(root, a.per_session)
    if a.limit:
        ents = ents[:a.limit]
    rng = np.random.default_rng(zlib.crc32(name.encode()))           # = fullscale's babble pick
    babble = [ents[k]["path"] for k in rng.choice(len(ents), min(32, len(ents)), replace=False)]
    jobs = [(e, c, e["rank"] < a.mel_k) for e in ents for c in range(1 + a.aug_copies)]
    log(f"[{name}] {len(ents)} clips x {1 + a.aug_copies} = {len(jobs)} rows, mel on "
        f"{sum(j[2] for j in jobs)}")
    rows, t0 = [], time.time()
    with mp.get_context("fork").Pool(a.workers, _init, (zca, a.max_ms, babble)) as pool:
        for n, r in enumerate(pool.imap(_one, jobs, 8), 1):
            if r is not None:
                rows.append(r)
            if n % 2000 == 0 or n == len(jobs):
                el = time.time() - t0
                log(f"[{name}] {n}/{len(jobs)} rows {el:.0f}s eta {el / n * (len(jobs) - n):.0f}s "
                    f"({n - len(rows)} undecodable)")
    tmp = out + ".tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    off = lambda arrs: np.concatenate([[0], np.cumsum([len(x) for x in arrs])]).astype(np.int64)  # noqa: E731
    np.save(os.path.join(tmp, "zca.npy"), np.concatenate([r[3] for r in rows]))
    np.save(os.path.join(tmp, "zca_off.npy"), off([r[3] for r in rows]))
    np.save(os.path.join(tmp, "mel.npy"), np.concatenate([r[4] for r in rows]))
    np.save(os.path.join(tmp, "mel_off.npy"), off([r[4] for r in rows]))
    for k, f in (("person", lambda r: r[0]["person_id"]), ("session", lambda r: r[0]["session_id"]),
                 ("label", lambda r: r[1]), ("aug_kind", lambda r: r[2])):
        np.save(os.path.join(tmp, f"{k}.npy"), np.array([f(r) for r in rows]))
    np.save(os.path.join(tmp, "rank.npy"), np.array([r[0]["rank"] for r in rows], np.int8))
    meta = dict(corpus=a.corpus, shard=name, rows=len(rows), jobs=len(jobs), per_session=a.per_session,
                mel_k=a.mel_k, aug_copies=a.aug_copies, max_ms=a.max_ms, ZQ=ZQ, MQ=MQ, M0=M0,
                z_clip=E.Z_CLIP, calibration=os.path.basename(CAL),
                sec_per_row_worker=(time.time() - t0) * a.workers / max(len(jobs), 1))
    json.dump(meta, open(os.path.join(tmp, "meta.json"), "w"), indent=1)
    shutil.rmtree(out, ignore_errors=True)
    os.replace(tmp, out)
    mb = sum(os.path.getsize(os.path.join(out, f)) for f in os.listdir(out)) / 1e6
    log(f"[{name}] {len(rows)} rows -> {out} ({mb:.0f} MB, {meta['sec_per_row_worker']:.3f} s/row/worker)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--roots", required=True, help="glob of shard directories")
    ap.add_argument("--out", required=True)
    ap.add_argument("--aug-copies", type=int, default=0)
    ap.add_argument("--per-session", type=int, default=8)
    ap.add_argument("--mel-k", type=int, default=2, help="mel for picks of rank < this (0 = none)")
    ap.add_argument("--max-ms", type=int, default=8000)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    ap.add_argument("--limit", type=int, default=0, help="debug: clips per shard")
    a = ap.parse_args()
    roots = sorted(glob.glob(a.roots))
    assert roots, a.roots
    zca = load_zca()
    log(f"{len(roots)} shard(s); calibration {os.path.basename(CAL)}")
    for r in roots:
        run_shard(a, r, zca)
    log("done")


if __name__ == "__main__":
    main()

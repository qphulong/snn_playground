"""features10.py — lab_10 feature wave: one pass over lab_09's rows gives the inputs of arms C2, E1, E2, E3.

Rows = lab_09 exactly (fullscale.enumerate_shard, --per-session / --window / --split / --aug-copies, same babble pool,
same corruption seeds label_seed(label, 1000 + copy), same noise seed label_seed(label[#augc])). Per row the audio is
loaded, corrupted and run through the SNN's cochlea ONCE, then:

  C2 (input co-activation, no SNN): the SNN's own input spikes = P2_s0's input layer on the same current and seed
     (one frozen pass; the input layer does not depend on the hidden layer), 10 ms bins, each input neuron
     standardised over the row, C0[i, j] = mean_t z_i z_j (lab_07 c0_control.c0_matrix). Written in the fingerprint
     npz format so ann_backend.py reads it unchanged (fp_C0__<corpus>__<shard>.npz):
        weights (N, 4, 20, 80) f16  [t, o, i] = C0[input in_idx[t, o], token i]   (token i = input neuron i)
        in_counts (N, 80) u16 = the input spikes of the row's one pass; hid_counts = in_counts (a token's own rate)
        in_idx (4, 20, 80) = the SNN's (type, band) -> input index, the same for every token
     So the backend's token for input neuron i = its co-activation with every input + the 80 input rates + its own
     rate (161 numbers), exactly the shape of S's token for hidden neuron i (80 weights + 80 rates + own rate).
  E1/E3 (log-mel) and E2 (zca80, the SNN's input drive) frames at 10 ms, folder ecapa__<corpus>__<shard>/
     (lab_02_ceiling features.py layout: zca.npy int8 (F, 20) + zca_off.npy, mel.npy uint8 (F, 80) + mel_off.npy,
     person / session / label / aug_kind / third .npy, meta.json).
     --thirds (training corpus): to fit the disk, each row stores one third of its window: the clean row and its
     2 augmented copies get the 3 thirds of the window in a seeded order (label_seed(window label, 77)), so every
     window's audio is kept once (one third clean, two corrupted). zca frames = the full-window cochlea output cut
     to the third; mel = computed on the third's samples. Without --thirds (eval corpus): the whole window.

Chunked and resumable like fullscale.py (parts in <out>/<stem>.parts/, --stop-at).

  python features10.py --corpus vox2 --roots ".../vox2-voices-200person-shard01" --cal calibration/exc_p2/calibration_P2_s0.json \
      --out /kaggle/working --per-session 0 --window 6 --aug-copies 2 --split 1/2 --thirds
  python features10.py --corpus vox1 --roots ".../vox1-voices/dev_01" --cal ... --out ... --per-session 2 --window 6
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import glob
import json
import multiprocessing as mp
import pickle
import shutil
import sys
import time
import zlib
from pathlib import Path

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from snnfp import audio, encoders as E, extract as X, variants as V   # noqa: E402
import fullscale as FS                                                # noqa: E402

VERSION = "P2_s0"                 # the input layer is the same in P2_s0/1/2 (same zca, in_gain, noise seed)
BIN_MS = 10
ZQ = 40.0                         # zca: z = q / ZQ (= lab_02_ceiling features.py)
MQ, M0 = 0.15, -14.0              # mel: logmel = q * MQ + M0
THIRD_SEED = 77
_W = {}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def c0_matrix(x):
    """= lab_07 c0_control.c0_matrix: x (80, F) spike counts per bin -> (80, 80) correlation (0 rows for silent)."""
    z = x - x.mean(1, keepdims=True)
    sd = z.std(1, keepdims=True)
    z = np.where(sd > 0, z / np.maximum(sd, 1e-12), 0.0)
    return (z @ z.T) / max(z.shape[1], 1)


_MEL = {}


def logmel(sig):
    """(F, 80) ECAPA (TaoRuijie) fbank, no mean normalisation (= lab_02_ceiling features.logmel)."""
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


def third_of(window_label, copy):
    return int(np.random.default_rng(X.label_seed(window_label, THIRD_SEED)).permutation(3)[copy % 3])


def _init(cal, exc, max_ms, babble_paths, thirds):
    _W["ex"] = X.Extractor(V.get(VERSION), cal, exc, frame_ms=BIN_MS)
    _W["cal"], _W["max_ms"], _W["thirds"] = cal, max_ms, thirds
    _W["iu"] = None
    pool = [s for s in (audio.load(p, max_ms) for p in babble_paths) if s is not None]
    _W["aug"] = audio.Augmenter(babble_pool=pool)


def _one(job):
    """-> (entry, copy, kind, third, zca int8 (F,20), mel uint8 (F,80), C0 f16 (80,80), in_counts u16 (80,), T_ms)"""
    e, copy = job
    sig = FS.load_entry(e, _W["max_ms"])
    if sig is None:
        return e, copy, None
    kind, label = "", e["label"]
    if copy > 0:                                            # = fullscale._one
        sig, kind = _W["aug"](sig, np.random.default_rng(X.label_seed(label, 1000 + copy)))
        label = f"{label}#aug{copy}"
    cal, ex = _W["cal"], _W["ex"]
    fb = E.filterbank(sig)                                  # the cochlea, once
    z = cal["W"] @ (E.coch20_dbn(fb) - cal["mu"][:, None])  # (20, F10) whitened bands (= zca_features before ON/OFF)
    D = E._upsample(E._onoff(z), fb.shape[1] // E.DEC).astype(np.float32)   # = E.zca_features(sig, cal, fb)
    s = X.label_seed(label)
    r = ex.net.run(ex.current(D, s), s, frame_ms=BIN_MS, plastic=False, n_epochs=1)
    C0 = c0_matrix(r["in_frames"].astype(np.float64)).astype(np.float16)
    third = -1
    zt = z.T
    seg = sig
    if _W["thirds"]:
        third = third_of(e["label"], copy)
        nf, ns = len(zt), len(sig)
        zt = zt[third * nf // 3:(third + 1) * nf // 3]
        seg = sig[third * ns // 3:(third + 1) * ns // 3]
    zq = np.clip(np.rint(zt * ZQ), -E.Z_CLIP * ZQ, E.Z_CLIP * ZQ).astype(np.int8)
    mq = np.clip(np.rint((logmel(seg) - M0) / MQ), 0, 255).astype(np.uint8)
    return e, copy, (kind, third, zq, mq, C0, np.minimum(r["in_counts"], 65535).astype(np.uint16), r["T"])


def _save_pickle(obj, path):
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path)


def run_shard(a, root, cal, exc):
    name = Path(root).name
    si, sn = (int(x) for x in a.split.split("/"))
    fname = name if sn == 1 else f"{name}-h{si}of{sn}"
    out_fp = os.path.join(a.out, f"fp_C0__{a.corpus}__{fname}.npz")
    out_ec = os.path.join(a.out, f"ecapa__{a.corpus}__{fname}")
    if os.path.exists(out_fp) and os.path.exists(os.path.join(out_ec, "meta.json")):
        log(f"[{fname}] exists, skip")
        return True
    ents = FS.enumerate_shard(root, a.per_session, a.window)
    if a.limit:
        ents = ents[:a.limit]
    rng = np.random.default_rng(zlib.crc32(name.encode()))                 # = fullscale's babble pick
    babble = [ents[k]["path"] for k in rng.choice(len(ents), min(32, len(ents)), replace=False)]
    if sn > 1:                                                              # = fullscale --split
        keep = set(sorted({e["person_id"] for e in ents})[si - 1::sn])
        n_all = len(ents)
        ents = [e for e in ents if e["person_id"] in keep]
        log(f"[{fname}] split {a.split}: {len(keep)} speakers, {len(ents)} of {n_all} rows")
    jobs = [(e, c) for e in ents for c in range(1 + a.aug_copies)]
    chunks = [jobs[k:k + a.chunk] for k in range(0, len(jobs), a.chunk)]
    parts = out_fp[:-4] + ".parts"
    os.makedirs(parts, exist_ok=True)
    part = [os.path.join(parts, f"chunk_{c:04d}_of_{len(chunks):04d}.pkl") for c in range(len(chunks))]
    todo = [c for c in range(len(chunks)) if not os.path.exists(part[c])]
    log(f"[{fname}] {len(ents)} windows x {1 + a.aug_copies} = {len(jobs)} rows, {len(chunks)} chunks, "
        f"{len(chunks) - len(todo)} already done, thirds {a.thirds}")
    t_work, n_work, last = 0.0, 0, 0.0
    with mp.get_context("fork").Pool(a.workers, _init, (cal, exc, a.max_ms, babble, a.thirds)) as pool:
        for c in todo:
            if a.stop_at and time.time() + 1.2 * last > a.stop_at:
                log(f"[{fname}] [stop-at] {len(chunks) - todo.index(c)} chunks left, parts kept in {parts}")
                return False
            t0 = time.time()
            rows = [r for r in pool.imap_unordered(_one, chunks[c], 2) if r[2] is not None]
            _save_pickle(rows, part[c])
            last = time.time() - t0
            t_work += last
            n_work += len(chunks[c])
            el = sum(len(chunks[x]) for x in todo[todo.index(c) + 1:])
            log(f"[{fname}] chunk {c + 1}/{len(chunks)} {last:.0f}s ({len(chunks[c]) - len(rows)} failed) "
                f"eta {el * t_work / n_work:.0f}s")
    rows = []
    for p in part:
        with open(p, "rb") as f:
            rows += pickle.load(f)
    rows.sort(key=lambda r: (r[0]["label"], r[1]))
    labels = np.array([r[0]["label"] + (f"#aug{r[1]}" if r[1] else "") for r in rows])
    pid = np.array([r[0]["person_id"] for r in rows])
    sid = np.array([r[0]["session_id"] for r in rows])
    kind = np.array([r[2][0] for r in rows])
    spr = t_work * a.workers / max(n_work, 1)
    ex = X.Extractor(V.get(VERSION), cal, exc)
    in_idx = ex.in_idx[:, :, :1]                                            # (4, 20, 1): (type, band) -> input
    tok = np.broadcast_to(in_idx, (*in_idx.shape[:2], 80))
    meta = dict(arm="C2", version="C0", spec=V.get(VERSION), source_version=VERSION, exc_scale=exc, bin_ms=BIN_MS,
                corpus=a.corpus, shard=name, split=a.split, per_session=a.per_session, window=a.window,
                aug_copies=a.aug_copies, max_ms=a.max_ms, n_in=80, n_hidden=80, n_jobs=len(jobs),
                tokens="input neurons", sec_per_row_worker=spr)
    in_counts = np.stack([r[2][5] for r in rows])
    C0 = np.stack([r[2][4] for r in rows])                                  # (N, 80, 80)
    tmp = out_fp + ".tmp.npz"
    np.savez(tmp, weights=C0[:, in_idx[..., 0], :],                         # (N, 4, 20, 80)
             in_counts=in_counts, hid_counts=in_counts, T_ms=np.array([r[2][6] for r in rows]),
             person_ids=pid, session_ids=sid, labels=labels, aug_kind=kind,
             in_idx=np.ascontiguousarray(tok), meta_json=np.array(json.dumps(meta)))
    os.replace(tmp, out_fp)
    del C0
    tmp = out_ec + ".tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    off = lambda arrs: np.concatenate([[0], np.cumsum([len(x) for x in arrs])]).astype(np.int64)  # noqa: E731
    for key, k in (("zca", 2), ("mel", 3)):
        np.save(os.path.join(tmp, f"{key}.npy"), np.concatenate([r[2][k] for r in rows]))
        np.save(os.path.join(tmp, f"{key}_off.npy"), off([r[2][k] for r in rows]))
    for key, v in (("person", pid), ("session", sid), ("label", labels), ("aug_kind", kind)):
        np.save(os.path.join(tmp, f"{key}.npy"), v)
    np.save(os.path.join(tmp, "third.npy"), np.array([r[2][1] for r in rows], np.int8))
    json.dump(dict(meta, arm="E1/E2/E3", ZQ=ZQ, MQ=MQ, M0=M0, z_clip=E.Z_CLIP, thirds=a.thirds, rows=len(rows)),
              open(os.path.join(tmp, "meta.json"), "w"), indent=1)
    shutil.rmtree(out_ec, ignore_errors=True)
    os.replace(tmp, out_ec)
    mb = lambda p: (os.path.getsize(p) if os.path.isfile(p) else  # noqa: E731
                    sum(os.path.getsize(os.path.join(p, f)) for f in os.listdir(p))) / 1e6
    log(f"[{fname}] {len(rows)} rows -> {os.path.basename(out_fp)} ({mb(out_fp):.0f} MB), "
        f"{os.path.basename(out_ec)}/ ({mb(out_ec):.0f} MB); {spr:.3f} s/row/worker")
    shutil.rmtree(parts)
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--roots", required=True, help="glob of shard directories")
    ap.add_argument("--cal", required=True, help="calibration json of P2_s0 (zca, in_gain, exc_scale)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--aug-copies", type=int, default=0)
    ap.add_argument("--per-session", type=int, default=0)
    ap.add_argument("--window", type=int, default=6)
    ap.add_argument("--max-ms", type=int, default=8000)
    ap.add_argument("--thirds", action="store_true", help="training corpus: each row stores one third of its window")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--chunk", type=int, default=300)
    ap.add_argument("--stop-at", type=float, default=0.0)
    ap.add_argument("--split", default="1/1")
    a = ap.parse_args()
    roots = sorted(r for r in glob.glob(a.roots) if os.path.isdir(r))
    assert roots, a.roots
    c = json.load(open(a.cal))
    assert c["version"] == VERSION and c["exc_scale"], a.cal
    cal = dict(mu=np.array(c["zca"]["mu"]), W=np.array(c["zca"]["W"]), gains=c["zca"]["gains"],
               in_gain=c.get("in_gain"))
    log(f"{len(roots)} shard(s); calibration {os.path.basename(a.cal)} exc {c['exc_scale']:.4f}")
    for r in roots:
        if not run_shard(a, r, cal, c["exc_scale"]):
            break
    log("done")


if __name__ == "__main__":
    main()

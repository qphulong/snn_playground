"""fullscale.py — extract fingerprints for one version over a whole corpus, shard by shard.

  python fullscale.py --version A_final --corpus vox2 \
      --roots "/kaggle/input/datasets/qphulong/vox2-voices-200person-shard*" \
      --cal-root /kaggle/input/datasets/qphulong/vox2-voices-200person-shard01 \
      --out /kaggle/working --aug-copies 1
  python fullscale.py --version A_final --corpus vox1 \
      --roots "/kaggle/input/datasets/qphulong/vox1-voices/dev_*" --cal-root ... --out ...

Protocol (as be_ann_w_fingerprints): every session, 1 random utterance per session (seeded by
the session path, so reruns pick the same file), whole clip up to --max-ms. A shard = one
directory matched by --roots; output = one npz per shard, written atomically and skipped if it
already exists, so a killed session resumes where it stopped. --part i/n splits the shards
over n parallel sessions (calibration is deterministic, so every session computes the same).

Augmentation (--aug-copies K): K extra fingerprints per utterance, each from an independently
corrupted copy of the audio (noise / babble / reverb / reverb+noise, see snnfp/audio.py).
Babble is built from other speakers' clips of the same shard. Use it for the TRAIN corpus;
the eval corpus is normally clean (--aug-copies 0).

Calibration (zca20 encoder statistics, input gain for in_hz versions, hidden-drive exc_scale,
only for versions that need them) is computed deterministically from --cal-root (training corpus!) and saved to
<out>/calibration_<version>.json; if that file exists it is loaded instead, so every session
of a run uses identical constants. Copy it between sessions or always attach the same cal-root.

npz per shard:
  weights (N, n_types, 2R+1, H) f16 | in_counts (N, n_in) u16 | hid_counts (N, H) u16
  T_ms (N,) | with --frames only: in_frames (N, n_in, F) u8 | hid_frames (N, H, F) u8 | n_frames (N,)
  (frames are off by default since 2026-10-24: ann_backend.py never reads them, ~80% of the file)
  person_ids, session_ids, labels, aug_kind ('' = clean) | in_idx | meta_json
  versions with L2 heads (lab_02): weights_<h> (N, n_slots, win, H2) f16 | hid_counts_<h> (N, H2) u16
  | l1rec_counts (N, H) u16 | in_idx_<h>; meta l2_scales, heads

lab_03: a shipped calibration json with "exc_scale": null (F_sparse24: B_hz20_in20's zca + in_gain)
keeps its encoder / input constants and gets the fully connected layer's exc_scale from --cal-root.

lab_04: --version a,b,c runs independent networks of the same input together: one clip is loaded, augmented and encoded
once, then each network runs on those same input currents, and one npz per version is written. The result equals separate
runs of each version (checked exact). Each version keeps its own calibration; their input constants must match.

lab_05: --split i/n runs only every n-th speaker of each shard (sorted speaker ids, starting at the i-th), one npz per half:
fp_<version>__<corpus>__<shard>-h<i>of<n>.npz. The picks, the babble pool and every seed come from the WHOLE shard first,
so each row equals the unsplit run's row (checked exact); the n files of a shard together are its unsplit file.

lab_06: --window W makes one row = W consecutive ~5 s pieces of a session joined back to back (non-overlapping
windows, up to --per-session of them per session, same seeded pick rule over windows); a shipped json with exc_scale
null then gets exc_scale calibrated on such windows. --window 0 (default) = lab 4 exactly.

A shipped calibration json without l2_scales (e.g. B_hz20_in20's, renamed) keeps its L1 constants
and gets the heads' scales computed from --cal-root: L1 then stays identical to that version's run.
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

AUDIO_EXTS = (".m4a", ".wav")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def enumerate_shard(root, per_session=1, window=0):
    """{root}/**/{person}/{session}/{utt}: person/session = the last two dirs before the file.
    per_session 0 = every utterance of every session.
    lab_06 window W > 0: one row = W CONSECUTIVE pieces of a session (files in name order = the order they were cut
    from the session's concatenated audio), windows non-overlapping (pieces 1..W, W+1..2W, ...; the last one may be
    shorter); the per_session picks are made over the session's windows by the same seeded rule. Label
    person/session/w<first>-<last>, "paths" = the pieces to join."""
    sessions = {}
    for f in sorted(Path(root).rglob("*")):
        if f.suffix.lower() in AUDIO_EXTS and f.is_file():
            sessions.setdefault((f.parent.parent.name, f.parent.name), []).append(f)
    out = []
    for (pid, sid), files in sorted(sessions.items()):
        units = [files[i:i + window] for i in range(0, len(files), window)] if window else [[f] for f in files]
        # nested: the k picks are the first k of one seeded permutation, so the k=1 set is
        # contained in the k=6 set (comparable to the 1-per-session protocol)
        rng = np.random.default_rng(zlib.crc32(f"{pid}/{sid}".encode()))
        for k in sorted(rng.permutation(len(units))[:per_session or None]):
            u = units[k]
            if window:
                out.append(dict(person_id=pid, session_id=sid, path=str(u[0]), paths=[str(f) for f in u],
                                label=f"{pid}/{sid}/w{u[0].stem}-{u[-1].stem}"))
            else:
                out.append(dict(person_id=pid, session_id=sid, path=str(u[0]),
                                label=f"{pid}/{sid}/{u[0].name}"))
    return out


def load_entry(e, max_ms):
    """the row's audio: one piece, or (lab_06 windows) its pieces joined back to back, each cut to max_ms"""
    if "paths" not in e:
        return audio.load(e["path"], max_ms)
    parts = [s for s in (audio.load(p, max_ms) for p in e["paths"]) if s is not None]
    return np.concatenate(parts) if parts else None

# ═══════════════════════════════════════════════════════════════════════════════
# Calibration
# ═══════════════════════════════════════════════════════════════════════════════

def calibration(version, cal_root, out_dir, max_ms, n_cal=64, n_drive=8, window=0):
    path = os.path.join(out_dir, f"calibration_{version}.json")
    spec = V.get(version)
    if os.path.exists(path):
        c = json.load(open(path))
        log(f"[cal] loaded {path}")
        if spec.get("full") and c.get("exc_scale") is None:
            c["exc_scale"], c["drive_hz"] = full_exc_calibration(spec, c, cal_root, max_ms, n_cal, n_drive, window)
            json.dump(c, open(path, "w"))
            log(f"[cal] full exc_scale {c['exc_scale']:.4f} -> {c['drive_hz']:.2f} Hz -> {path}")
        if spec.get("l2") and "l2_scales" not in c:
            c["l2_scales"] = l2_calibration(spec, c, cal_root, max_ms, n_cal, n_drive)
            json.dump(c, open(path, "w"))
            log(f"[cal] l2 scales {c['l2_scales']} -> {path}")
    else:
        spec = V.get(version)
        c = dict(version=version, cal_root=cal_root, exc_scale=1.0, zca=None)
        if spec["encoder"] == "zca20" or spec.get("rate_match"):
            ents = enumerate_shard(cal_root)
            pick = np.random.default_rng(0).choice(len(ents), min(n_cal, len(ents)), replace=False)
            sigs = [s for s in (audio.load(ents[k]["path"], max_ms) for k in sorted(pick))
                    if s is not None]
            cal, k, hz = X.calibrate_version(spec, sigs, n_drive=n_drive, log=log)
            c["exc_scale"], c["drive_hz"] = k, hz
            if cal is not None:
                c["zca"] = dict(mu=cal["mu"].tolist(), W=cal["W"].tolist(), gains=cal["gains"],
                                target_hz=cal["target_hz"])
                if "in_gain" in cal:          # in_hz versions: gains above already include it
                    c["in_gain"], c["in_hz"] = cal["in_gain"], cal["in_hz"]
        if spec.get("l2"):
            c["l2_scales"] = l2_calibration(spec, c, cal_root, max_ms, n_cal, n_drive)
        os.makedirs(out_dir, exist_ok=True)
        json.dump(c, open(path, "w"))
        log(f"[cal] computed -> {path}")
    zca = None
    if c["zca"] is not None:
        zca = dict(mu=np.array(c["zca"]["mu"]), W=np.array(c["zca"]["W"]), gains=c["zca"]["gains"],
                   in_gain=c.get("in_gain"), l2_scales=c.get("l2_scales"), **_front(c))
    return zca, c["exc_scale"]


def _front(c):
    """lab_11: a calibration json's zca.front ("mel20", ...) -> {"front": ...}; absent = the cochlea (no key, the
    lab_09 / lab_10 dict exactly)."""
    return {"front": c["zca"]["front"]} if c.get("zca") and "front" in c["zca"] else {}


def full_exc_calibration(spec, c, cal_root, max_ms, n_cal, n_drive, window=0):
    """lab_03: a shipped calibration with exc_scale = null keeps its encoder / input constants
    (zca + in_gain, e.g. B_hz20_in20's: the input layer is the same) and gets the fully connected
    hidden layer's exc_scale from --cal-root, on the same clips and currents as calibrate_version
    (first n_drive of the n_cal picks, seeds 0..). Deterministic: every session computes the same.
    lab_06 window W: the clips are windows of W pieces (1 per session), as the extraction sees them."""
    ents = enumerate_shard(cal_root, 1, window)
    pick = np.random.default_rng(0).choice(len(ents), min(n_cal, len(ents)), replace=False)
    sigs = [s for s in (load_entry(ents[k], max_ms) for k in sorted(pick)) if s is not None]
    zca = dict(mu=np.array(c["zca"]["mu"]), W=np.array(c["zca"]["W"]), gains=c["zca"]["gains"], **_front(c))
    ex = X.Extractor(spec, zca)
    drive = [ex.current(ex.features(s), k) for k, s in enumerate(sigs[:n_drive])]
    return X.calibrate_exc_scale_full(spec, drive, spec["rate_match"], log=log)


def l2_calibration(spec, c, cal_root, max_ms, n_cal, n_drive):
    """Heads' exc_scales on the same training clips and currents as the L1 drive calibration
    (calibrate_version: first n_drive of the n_cal picks, seeds 0..), with c's L1 constants."""
    ents = enumerate_shard(cal_root)
    pick = np.random.default_rng(0).choice(len(ents), min(n_cal, len(ents)), replace=False)
    sigs = [s for s in (audio.load(ents[k]["path"], max_ms) for k in sorted(pick)) if s is not None]
    zca = dict(mu=np.array(c["zca"]["mu"]), W=np.array(c["zca"]["W"]), gains=c["zca"]["gains"])
    l1 = {k: v for k, v in spec.items() if k != "l2"}
    ex = X.Extractor(l1, zca)
    drive = [ex.current(ex.features(s), k) for k, s in enumerate(sigs[:n_drive])]
    return X.calibrate_l2(spec, zca, c["exc_scale"], drive, log=log)

# ═══════════════════════════════════════════════════════════════════════════════
# Workers
# ═══════════════════════════════════════════════════════════════════════════════

_W = {}


def _init(versions, zca, exc_scales, max_ms, babble_paths, c0=False, ecapa=False, thirds=False, wave="all"):
    _W["ex"] = [X.Extractor(V.get(v), zca, k) for v, k in zip(versions, exc_scales)]
    _W["max_ms"] = max_ms
    _W["c0"] = c0
    _W["ecapa"], _W["thirds"], _W["zca"] = ecapa, thirds, zca
    _W["snn"], _W["keys"] = WAVES[wave]
    pool = [s for s in (audio.load(p, max_ms) for p in babble_paths) if s is not None]
    _W["aug"] = audio.Augmenter(babble_pool=pool)


def _one(job):
    e, copy = job
    sig = load_entry(e, _W["max_ms"])
    if sig is None:
        return e, copy, None, ""
    kind = ""
    label = e["label"]
    if copy > 0:
        rng = np.random.default_rng(X.label_seed(label, 1000 + copy))
        # babble must not contain this speaker: the pool is other speakers by construction
        # except by chance; drop it to noise if the shard is tiny.
        sig, kind = _W["aug"](sig, rng)
        label = f"{label}#aug{copy}"
    ec = ecapa_frames(sig, e["label"], copy) if _W["ecapa"] else None
    if not _W["snn"]:                               # lab_11 frame-only waves: no network run
        return e, copy, [], kind, ec
    feat = _W["ex"][0].features(sig)                # the input is the same for every network
    s = X.label_seed(label)
    I = _W["ex"][0].current(feat, s)
    fps = [ex.fingerprint(I, s) for ex in _W["ex"]]
    if _W["c0"]:      # lab_11 C2 arm = lab_10 features10._one: the first network's input layer, one frozen pass, 10 ms bins
        r = _W["ex"][0].net.run(I, s, frame_ms=C0_BIN_MS, plastic=False, n_epochs=1)
        fps.append(dict(C0=c0_matrix(r["in_frames"].astype(np.float64)).astype(np.float16),
                        in_counts=np.minimum(r["in_counts"], 65535).astype(np.uint16), T=r["T"]))
    return e, copy, fps, kind, ec


# ── lab_11 ECAPA arms = lab_10 features10 frames (same layout, quantisation and thirds rule) ──
ZQ = 40.0                         # zca: z = q / ZQ
MQ, M0 = 0.15, -14.0              # mel: logmel = q * MQ + M0
THIRD_SEED = 77
# lab_11 --wave: which outputs one extraction session writes (every wave runs the same shard / rows / augmentation):
#   all = fingerprints + C0 + every frame kind (one-pass layout) | snn = fp_P2M_s* + fp_C0M only
#   zca = zca frames, every row | mel0 / mel1 / mel2 = log-mel frames of the clean / #aug1 / #aug2 rows only
WAVES = {"all": (True, ("zca", "mel")), "snn": (True, ()), "zca": (False, ("zca",)),
         "mel0": (False, ("mel",)), "mel1": (False, ("mel",)), "mel2": (False, ("mel",))}
_MEL = {}


def logmel(sig):
    """(F, 80) ECAPA (TaoRuijie) fbank, no mean normalisation (= lab_10 features10.logmel)."""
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


def ecapa_frames(sig, window_label, copy):
    """-> (third, zca int8 (F, 20), mel uint8 (F, 80)): the SNN's whitened 20 bands of THIS front end (E2 / E4 input,
    = features10's z for the cochlea) and log-mel 80 (E1 / E3), 10 ms; --thirds keeps one third of the window."""
    cal = _W["zca"]
    front = cal.get("front", "coch")
    keys = _W.get("keys", ("zca", "mel"))
    zq = mq = None
    seg, third = sig, -1
    if _W["thirds"]:
        third = third_of(window_label, copy)
        ns = len(sig)
        seg = sig[third * ns // 3:(third + 1) * ns // 3]
    if "zca" in keys:
        raw = E.front_dbn(sig, front) if front != "coch" else E.coch20_dbn(E.filterbank(sig))
        zt = (cal["W"] @ (raw - cal["mu"][:, None])).T
        if _W["thirds"]:
            nf = len(zt)
            zt = zt[third * nf // 3:(third + 1) * nf // 3]
        zq = np.clip(np.rint(zt * ZQ), -E.Z_CLIP * ZQ, E.Z_CLIP * ZQ).astype(np.int8)
    if "mel" in keys:
        mq = np.clip(np.rint((logmel(seg) - M0) / MQ), 0, 255).astype(np.uint8)
    return third, zq, mq


C0_BIN_MS = 10


def c0_matrix(x):
    """= lab_10 features10.c0_matrix (= lab_07 c0_control): x (80, F) spike counts per bin -> (80, 80) correlation."""
    z = x - x.mean(1, keepdims=True)
    sd = z.std(1, keepdims=True)
    z = np.where(sd > 0, z / np.maximum(sd, 1e-12), 0.0)
    return (z @ z.T) / max(z.shape[1], 1)


def _save_pickle(obj, path):
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path)


def run_shard(args, root, zca, exc_scales):
    """Returns True when the shard's npz is complete, False when stopped by --stop-at.

    Work is done in chunks of --chunk fingerprints, each saved to <out>.parts/ as soon as it is
    done; a rerun (same args, earlier parts copied back into --out) skips finished chunks, and
    the parts are merged into the single npz at the end."""
    name = Path(root).name
    si, sn = (int(x) for x in args.split.split("/"))
    fname = name if sn == 1 else f"{name}-h{si}of{sn}"
    versions = args.version.split(",")
    snn, keys = WAVES[args.wave]
    outs = [os.path.join(args.out, f"fp_{v}__{args.corpus}__{fname}.npz") for v in versions] if snn else []
    if args.c0 and snn:
        outs.append(os.path.join(args.out, f"fp_{args.c0}__{args.corpus}__{fname}.npz"))
    ec_tag = "ecapa" if args.wave == "all" else f"ecapa-{args.wave}"
    out_ec = os.path.join(args.out, f"{ec_tag}__{args.corpus}__{fname}") if args.ecapa and keys else None
    out = outs[0] if outs else out_ec + ".npz"
    if all(os.path.exists(o) for o in outs) and (not out_ec or os.path.exists(os.path.join(out_ec, "meta.json"))):
        log(f"[{name}] exists, skip")
        return True
    ents = enumerate_shard(root, args.per_session, args.window)
    if args.limit:
        ents = ents[:args.limit]
    rng = np.random.default_rng(zlib.crc32(name.encode()))
    babble = [ents[k]["path"] for k in rng.choice(len(ents), min(32, len(ents)), replace=False)]
    if sn > 1:                                      # after the whole-shard picks and babble pool: rows = the unsplit run's
        spk = sorted({e["person_id"] for e in ents})[si - 1::sn]
        keep = set(spk)
        n_all = len(ents)
        ents = [e for e in ents if e["person_id"] in keep]
        log(f"[{name}] split {args.split}: {len(spk)} speakers, {len(ents)} of {n_all} utterances")
    jobs = [(e, c) for e in ents for c in range(1 + args.aug_copies)]
    if args.wave.startswith("mel"):                 # lab_11: one copy per mel wave (vox1 is clean: mel0 = every row)
        jobs = [j for j in jobs if j[1] == int(args.wave[3:])]
    chunks = [jobs[k:k + args.chunk] for k in range(0, len(jobs), args.chunk)]
    parts = out[:-4] + ".parts"
    os.makedirs(parts, exist_ok=True)
    part = [os.path.join(parts, f"chunk_{c:04d}_of_{len(chunks):04d}.pkl")
            for c in range(len(chunks))]
    todo = [c for c in range(len(chunks)) if not os.path.exists(part[c])]
    name = fname
    log(f"[{name}] {len(ents)} {'windows' if args.window else 'utterances'} x {1 + args.aug_copies} = {len(jobs)} fingerprints, "
        f"{len(chunks)} chunks, {len(chunks) - len(todo)} already done")
    t_work, n_work, last = 0.0, 0, 0.0
    with mp.get_context("fork").Pool(args.workers, _init,
                                     (versions, zca, exc_scales, args.max_ms, babble, bool(args.c0),
                                      args.ecapa, args.thirds, args.wave)) as pool:
        for c in todo:
            if args.stop_at and time.time() + 1.2 * last > args.stop_at:
                log(f"[{name}] [stop-at] {len(chunks) - todo.index(c)} chunks left, parts kept "
                    f"in {parts}; rerun with them copied into --out to finish")
                return False
            t0 = time.time()
            rows = [r for r in pool.imap_unordered(_one, chunks[c], 4) if r[2] is not None]
            _save_pickle(rows, part[c])
            last = time.time() - t0
            t_work += last
            n_work += len(chunks[c])
            el = sum(len(chunks[x]) for x in todo[todo.index(c) + 1:])
            log(f"[{name}] chunk {c + 1}/{len(chunks)} {last:.0f}s "
                f"({len(chunks[c]) - len(rows)} failed) eta {el * t_work / n_work:.0f}s")

    rows = []
    for p in part:
        with open(p, "rb") as f:
            rows += pickle.load(f)
    rows.sort(key=lambda r: (r[0]["label"], r[1]))
    if out_ec:
        write_ecapa(args, rows, zca, out_ec, Path(root).name, len(jobs), t_work * args.workers / max(n_work, 1))
    if args.c0 and snn:
        write_c0(args, rows, len(versions), versions[0], zca, exc_scales[0], outs[-1], Path(root).name, len(jobs),
                 t_work * args.workers / max(n_work, 1))
    for i, (version, exc_scale, out_v) in enumerate(zip(versions if snn else [], exc_scales, outs)):
        fp = [r[2][i] for r in rows]
        nf = max(f["in_frames"].shape[1] for f in fp) if args.frames else 0

        def pad(key):
            o = np.zeros((len(fp),) + fp[0][key].shape[:1] + (nf,), np.uint8)
            for k, f in enumerate(fp):
                o[k, :, :f[key].shape[1]] = f[key]
            return o

        ex = X.Extractor(V.get(version), zca, exc_scale)
        heads = list(ex.heads)
        extra = {}
        for h in heads:
            extra[f"weights_{h}"] = np.stack([f[f"weights_{h}"] for f in fp])
            extra[f"hid_counts_{h}"] = np.stack([f[f"hid_counts_{h}"] for f in fp])
            extra[f"in_idx_{h}"] = ex.heads[h].g.in_idx
        if heads:
            extra["l1rec_counts"] = np.stack([f["l1rec_counts"] for f in fp])
        meta = dict(version=version, spec=V.get(version), exc_scale=exc_scale,
                    heads=heads, l2_scales=(zca or {}).get("l2_scales"),
                    corpus=args.corpus, shard=Path(root).name, split=args.split, per_session=args.per_session, window=args.window,
                    aug_copies=args.aug_copies, max_ms=args.max_ms, frame_ms=X.FRAME_MS,
                    limit=args.limit, frames=args.frames, in_gain=(zca or {}).get("in_gain"),
                    n_in=ex.P.n_in, n_hidden=ex.P.n_hidden, n_jobs=len(jobs),
                    sec_per_fp_worker=t_work * args.workers / max(n_work, 1))
        tmp = out_v + ".tmp.npz"
        np.savez(tmp,
                 weights=np.stack([f["weights"] for f in fp]),
                 in_counts=np.stack([f["in_counts"] for f in fp]),
                 hid_counts=np.stack([f["hid_counts"] for f in fp]),
                 **(dict(in_frames=pad("in_frames"), hid_frames=pad("hid_frames"),
                         n_frames=np.array([f["in_frames"].shape[1] for f in fp]))
                    if args.frames else {}),
                 T_ms=np.array([f["T"] for f in fp]),
                 person_ids=np.array([r[0]["person_id"] for r in rows]),
                 session_ids=np.array([r[0]["session_id"] for r in rows]),
                 labels=np.array([r[0]["label"] + (f"#aug{r[1]}" if r[1] else "") for r in rows]),
                 aug_kind=np.array([r[3] for r in rows]),
                 in_idx=ex.in_idx, meta_json=np.array(json.dumps(meta)), **extra)
        os.replace(tmp, out_v)
        log(f"[{name}] {len(rows)} fingerprints -> {out_v} ({os.path.getsize(out_v) / 1e6:.0f} MB)")
    shutil.rmtree(parts)
    return True


def write_ecapa(args, rows, zca, out_ec, shard, n_jobs, spr=None):
    """lab_11 E1-E4: ecapa__<corpus>__<shard>/ in lab_10 features10's layout (ecapa10.py reads it unchanged):
    zca.npy int8 (F, 20) + zca_off.npy, mel.npy uint8 (F, 80) + mel_off.npy, person / session / label / aug_kind /
    third .npy, meta.json; same rows / labels / order as the fingerprints."""
    tmp = out_ec + ".tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    off = lambda arrs: np.concatenate([[0], np.cumsum([len(x) for x in arrs])]).astype(np.int64)  # noqa: E731
    for key, k in (("zca", 1), ("mel", 2)):
        if key not in WAVES[args.wave][1]:
            continue
        arrs = [r[4][k] for r in rows]
        np.save(os.path.join(tmp, f"{key}.npy"), np.concatenate(arrs))
        np.save(os.path.join(tmp, f"{key}_off.npy"), off(arrs))
        del arrs
    labels = np.array([r[0]["label"] + (f"#aug{r[1]}" if r[1] else "") for r in rows])
    for key, v in (("person", np.array([r[0]["person_id"] for r in rows])),
                   ("session", np.array([r[0]["session_id"] for r in rows])),
                   ("label", labels), ("aug_kind", np.array([r[3] for r in rows]))):
        np.save(os.path.join(tmp, f"{key}.npy"), v)
    np.save(os.path.join(tmp, "third.npy"), np.array([r[4][0] for r in rows], np.int8))
    json.dump(dict(arm="E1/E2/E3/E4", wave=args.wave, keys=list(WAVES[args.wave][1]), front=(zca or {}).get("front", "coch"), bin_ms=10, corpus=args.corpus, shard=shard,
                   split=args.split, per_session=args.per_session, window=args.window, aug_copies=args.aug_copies,
                   max_ms=args.max_ms, n_jobs=n_jobs, ZQ=ZQ, MQ=MQ, M0=M0, z_clip=E.Z_CLIP, thirds=args.thirds,
                   rows=len(rows), sec_per_row_worker=spr), open(os.path.join(tmp, "meta.json"), "w"), indent=1)
    shutil.rmtree(out_ec, ignore_errors=True)
    os.replace(tmp, out_ec)
    mb = sum(os.path.getsize(os.path.join(out_ec, f)) for f in os.listdir(out_ec)) / 1e6
    log(f"[{shard}] {len(rows)} ECAPA rows -> {out_ec}/ ({mb:.0f} MB)")


def write_c0(args, rows, i, version, zca, exc, out, shard, n_jobs, spr):
    """lab_11 C2 arm: fp_<c0 tag>__<corpus>__<shard>.npz in lab_10 features10's C0 format (ann_backend.py reads it as a
    fingerprint): weights (N, 4, 20, 80) f16 [t, o, i] = C0[input in_idx[t, o], token i] | in_counts = hid_counts (N, 80)
    | in_idx (4, 20, 80) | same rows / labels / order as the fingerprints."""
    ex = X.Extractor(V.get(version), zca, exc)
    in_idx = ex.in_idx[:, :, :1]
    tok = np.broadcast_to(in_idx, (*in_idx.shape[:2], 80))
    C0 = np.stack([r[2][i]["C0"] for r in rows])
    in_counts = np.stack([r[2][i]["in_counts"] for r in rows])
    meta = dict(arm="C2", version=args.c0, spec=V.get(version), source_version=version, exc_scale=exc,
                bin_ms=C0_BIN_MS, front=(zca or {}).get("front", "coch"), corpus=args.corpus, shard=shard,
                split=args.split, per_session=args.per_session, window=args.window, aug_copies=args.aug_copies,
                max_ms=args.max_ms, n_in=80, n_hidden=80, n_jobs=n_jobs, tokens="input neurons", sec_per_row_worker=spr)
    tmp = out + ".tmp.npz"
    np.savez(tmp, weights=C0[:, in_idx[..., 0], :], in_counts=in_counts, hid_counts=in_counts,
             T_ms=np.array([r[2][i]["T"] for r in rows]),
             person_ids=np.array([r[0]["person_id"] for r in rows]),
             session_ids=np.array([r[0]["session_id"] for r in rows]),
             labels=np.array([r[0]["label"] + (f"#aug{r[1]}" if r[1] else "") for r in rows]),
             aug_kind=np.array([r[3] for r in rows]), in_idx=np.ascontiguousarray(tok), meta_json=np.array(json.dumps(meta)))
    os.replace(tmp, out)
    log(f"[{shard}] {len(rows)} C0 rows -> {out} ({os.path.getsize(out) / 1e6:.0f} MB)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", required=True, help="one version, or a,b,c: networks run together on one input")
    ap.add_argument("--corpus", required=True, help="tag used in file names, e.g. vox2 / vox1")
    ap.add_argument("--roots", required=True, help="glob of shard directories")
    ap.add_argument("--cal-root", required=True, help="a TRAINING-corpus shard for calibration")
    ap.add_argument("--out", required=True)
    ap.add_argument("--aug-copies", type=int, default=0)
    ap.add_argument("--per-session", type=int, default=1, help="0 = all utterances")
    ap.add_argument("--max-ms", type=int, default=8000, help="cap per piece")
    ap.add_argument("--window", type=int, default=0,
                    help="lab_06: one row = this many consecutive pieces of a session joined (0 = one piece, as lab 4)")
    ap.add_argument("--frames", action="store_true",
                    help="also save per-frame spike counts (unused by ann_backend.py; ~5x larger files)")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    ap.add_argument("--budget-h", type=float, default=11.0, help="stop starting new shards after")
    ap.add_argument("--limit", type=int, default=0, help="debug: utterances per shard")
    ap.add_argument("--chunk", type=int, default=2000, help="fingerprints per saved part")
    ap.add_argument("--stop-at", type=float, default=0.0,
                    help="unix time: do not start a chunk that would end after it (0 = off)")
    ap.add_argument("--split", default="1/1",
                    help="i/n: only every n-th speaker of each shard, from the i-th (lab_05: halves of a shard)")
    ap.add_argument("--c0", default="",
                    help="lab_11: also write the C2 arm (input co-activation, lab_10 definition) as fp_<tag>__... (e.g. C0M)")
    ap.add_argument("--ecapa", action="store_true",
                    help="lab_11: also write the ECAPA arms' frames (log-mel 80 + this front end's whitened 20 bands)")
    ap.add_argument("--thirds", action="store_true", help="with --ecapa, training corpus: one third of each window")
    ap.add_argument("--wave", default="all", choices=tuple(WAVES),
                    help="lab_11: outputs of this session (snn | zca | mel0 | mel1 | mel2; all = everything)")
    ap.add_argument("--part", default="1/1",
                    help="i/n: this session takes shards i, i+n, i+2n, ... (parallel sessions)")
    args = ap.parse_args()
    assert args.wave in ("all", "snn") or args.ecapa, "frame waves need --ecapa"
    t_start = time.time()
    roots = sorted(r for r in glob.glob(args.roots) if os.path.isdir(r))
    assert roots, f"no directory matches {args.roots}"
    i, n = (int(x) for x in args.part.split("/"))
    roots = roots[i - 1::n]
    log(f"part {args.part}: {len(roots)} shards {[Path(r).name for r in roots]}")
    versions = args.version.split(",")
    cals = [calibration(v, args.cal_root, args.out, args.max_ms, window=args.window) for v in versions]
    zca, k = cals[0][0], [c[1] for c in cals]
    for c in cals[1:]:                    # the networks share one input: its constants must be the same
        assert np.array_equal(c[0]["mu"], zca["mu"]) and np.array_equal(c[0]["W"], zca["W"]) \
            and c[0]["gains"] == zca["gains"] and c[0]["in_gain"] == zca["in_gain"], "input constants differ"
    durations = []
    for r in roots:
        el = (time.time() - t_start) / 3600
        est = (max(durations) if durations else 0.0) * 1.15
        if el + est > args.budget_h:
            log(f"[budget] {el:.1f} h used, next shard ~{est:.1f} h -> stop. Not run: "
                f"{[Path(x).name for x in roots[roots.index(r):]]}")
            break
        t0 = time.time()
        if not run_shard(args, r, zca, k):
            break
        durations.append((time.time() - t0) / 3600)
    log(f"done in {(time.time() - t_start) / 3600:.2f} h")


if __name__ == "__main__":
    main()

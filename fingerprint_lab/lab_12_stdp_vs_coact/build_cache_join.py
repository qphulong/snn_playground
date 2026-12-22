"""build_cache_join.py — lab_06 night 2: longer clips by joining utterances of the SAME session.

The local VoxCeleb1 audio is cut at about 5 s, so a screen clip longer than 5 s is built by joining, back to back,
the clip's own utterance and the next utterances of its session (sorted file order, wrapping around), each cut to
PER_MS, up to N_UTT pieces. Utterances the split itself picked in that session (the other test utterance) go last,
so they are used only when nothing else is left. A session with fewer utterances gives a shorter clip (no
repetition: night 1 showed that replaying the same audio adds nothing). Same-session pairs are never scored
(evaluate.pair_scores), so shared audio between two clips of one session cannot leak into the EER.

Everything else as the screen cache: same split, same zca calibration (cache/zca20_cal.npz, linked), the encoder
normalises the joined clip by its own level, augmented test copies corrupt the joined clip (same seeds, babble from
the same pool). N_UTT 1, PER_MS 5000 reproduces cache/zca20 (checked on a few clips before night 2).

  python build_cache_join.py N_UTT PER_MS [--check K] [--front F]
      lab_11 --front mel20 | mel80p | gtfft20 (encoders.FRONTS): -> cache_j<N_UTT>x<PER_MS>_<F>/ with its OWN
      zca20_cal.npz (ZCA + gains calibrated on that front end, same 64 clips); default coch = as before
      -> cache_j<N_UTT>x<PER_MS>/zca20/*.npy, status.json, join_info.json (pieces and length per clip)
      --check K: only encode the first K clips into a scratch folder and compare with cache/zca20 (N_UTT 1)
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import screen   # noqa: E402
from snnfp import audio as _audio   # noqa: E402
from snnfp.data import AUDIO_EXTS   # noqa: E402

SR = _audio.SR


def plan(entries, n_utt):
    """wav_path of each clip -> the list of utterance paths to join"""
    picked = {}
    for e in entries:
        picked.setdefault(os.path.dirname(e["wav_path"]), set()).add(os.path.basename(e["wav_path"]))
    out = {}
    for e in entries:
        d, me = os.path.dirname(e["wav_path"]), os.path.basename(e["wav_path"])
        wavs = sorted(f for f in os.listdir(d) if os.path.splitext(f)[1].lower() in AUDIO_EXTS)
        k = wavs.index(me)
        rest = wavs[k + 1:] + wavs[:k]
        rest = [w for w in rest if w not in picked[d]] + [w for w in rest if w in picked[d]]
        out[e["wav_path"]] = [e["wav_path"]] + [os.path.join(d, w) for w in rest[:n_utt - 1]]
    return out


class JoinAudio:
    """stands in for snnfp.audio inside screen.py: load() of a split clip returns its joined clip"""

    def __init__(self, joins, per_ms):
        self.joins, self.per_ms = joins, per_ms

    def load(self, path, max_ms=None, sr=SR):
        if path not in self.joins:
            return _audio.load(path, max_ms, sr)
        parts = [s for s in (_audio.load(p, self.per_ms, sr) for p in self.joins[path]) if s is not None]
        return np.concatenate(parts) if parts else None

    def __getattr__(self, k):
        return getattr(_audio, k)


def main():
    n_utt, per_ms = int(sys.argv[1]), int(sys.argv[2])
    check = int(sys.argv[sys.argv.index("--check") + 1]) if "--check" in sys.argv else 0
    front = sys.argv[sys.argv.index("--front") + 1] if "--front" in sys.argv else "coch"
    entries = screen.split()
    joins = plan(entries, n_utt)
    root = os.path.join(HERE, f"cache_j{n_utt}x{per_ms}" + ("" if front == "coch" else f"_{front}") + ("_check" if check else ""))
    os.makedirs(os.path.join(root, "zca20"), exist_ok=True)
    link = os.path.join(root, "zca20_cal.npz")
    if front == "coch" and not os.path.exists(link):
        os.symlink(os.path.join("..", "cache", "zca20_cal.npz"), link)
    screen.audio = JoinAudio(joins, per_ms)
    screen.MAX_MS = per_ms            # babble pool clips cut as before (local audio is about 5 s anyway)
    screen.CACHE = root
    todo = entries[:check] if check else entries
    screen.zca_cal(entries, front)    # calibration from the full split (also in --check mode)
    screen.build_cache(todo, encs=("zca20",), front=front)
    lens = {e["idx"]: np.load(os.path.join(root, "zca20", f"{e['idx']:06d}.npy"), mmap_mode="r").shape[1]
            for e in todo if os.path.exists(os.path.join(root, "zca20", f"{e['idx']:06d}.npy"))}
    pieces = {e["idx"]: len(joins[e["wav_path"]]) for e in todo}
    L = np.array(list(lens.values()))
    info = dict(n_utt=n_utt, per_ms=per_ms, clips=len(lens), pieces=pieces, frames=lens,
                frames_median=float(np.median(L)), frames_mean=float(L.mean()),
                full_pieces=float(np.mean([p == n_utt for p in pieces.values()])))
    json.dump(info, open(os.path.join(root, "join_info.json"), "w"))
    screen.log(f"cache_j{n_utt}x{per_ms}: {len(lens)} clips, length median {np.median(L):.0f} mean {L.mean():.0f} "
               f"frames, {info['full_pieces']:.3f} of clips have all {n_utt} pieces")
    if check:
        for e in todo:
            a = np.load(os.path.join(root, "zca20", f"{e['idx']:06d}.npy"))
            b = np.load(os.path.join(screen.HERE, "cache", "zca20", f"{e['idx']:06d}.npy"))
            same = a.shape == b.shape and np.array_equal(a, b)
            screen.log(f"check {e['idx']}: {a.shape} vs cache {b.shape} identical {same}")


if __name__ == "__main__":
    main()

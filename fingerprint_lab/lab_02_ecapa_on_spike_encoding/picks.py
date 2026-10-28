"""picks.py — clip picks and seeds, verbatim from lab_02_ceiling/features.py (= lab_02 fullscale)."""
import zlib
from pathlib import Path

import numpy as np

AUDIO_EXTS = {".m4a", ".wav", ".flac"}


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

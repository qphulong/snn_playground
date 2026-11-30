"""data.py — the local screening split (VoxCeleb1 dev on disk), speaker-disjoint.

test : N_TEST speakers x TEST_SESS sessions x TEST_UTTS utterances per session
       (several utterances per session, so "same session -> same fingerprint" can be measured)
       + one augmented copy of each test session's first utterance (robustness).
train: N_TRAIN speakers x up to TRAIN_SESS sessions x 1 utterance (the full-scale protocol).
"""
from pathlib import Path

import numpy as np

AUDIO_EXTS = (".m4a", ".wav")


def build_split(root, n_test=200, test_sess=4, test_utts=2, n_train=600, train_sess=6,
                seed=1234):
    rng = np.random.default_rng(seed)
    root = Path(root)
    people = sorted((p for b in sorted(root.glob("dev_*")) for p in b.iterdir() if p.is_dir()),
                    key=lambda p: p.name)
    entries = []

    def add(split, pdir, sdir, wav, aug=None):
        entries.append(dict(idx=len(entries), split=split, person_id=pdir.name,
                            session_id=sdir.name, utt=wav,
                            label=f"{pdir.name}/{sdir.name}/{wav}" + (f"#aug" if aug else ""),
                            wav_path=str(sdir / wav), aug=aug))

    n = {"test": 0, "train": 0}
    for k in rng.permutation(len(people)):
        split = "test" if n["test"] < n_test else "train"
        if split == "train" and n["train"] >= n_train:
            break
        pdir = people[k]
        sess = []
        for sdir in sorted(d for d in pdir.iterdir() if d.is_dir()):
            wavs = sorted(f.name for f in sdir.iterdir() if f.suffix.lower() in AUDIO_EXTS)
            if wavs:
                sess.append((sdir, wavs))
        if split == "test":
            sess = [s for s in sess if len(s[1]) >= test_utts]
            if len(sess) < test_sess:
                continue
            for j in sorted(rng.choice(len(sess), test_sess, replace=False)):
                sdir, wavs = sess[j]
                picks = sorted(rng.choice(len(wavs), test_utts, replace=False))
                for u in picks:
                    add("test", pdir, sdir, wavs[u])
                add("test", pdir, sdir, wavs[picks[0]], aug="random")
        else:
            if len(sess) < 2:
                continue
            for j in sorted(rng.choice(len(sess), min(train_sess, len(sess)), replace=False)):
                sdir, wavs = sess[j]
                add("train", pdir, sdir, wavs[int(rng.integers(len(wavs)))])
        n[split] += 1
    return entries

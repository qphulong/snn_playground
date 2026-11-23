"""build_cache_len.py — lab_06 clip length: the screen's zca20 feature cache re-encoded from the audio cut to MS ms.

The encoder normalises every clip by its own level (99th percentile of the band dB), so a short clip is encoded from
the cut audio, not cut from the 5 s features. Same split, same zca calibration (cache/zca20_cal.npz, linked), same
augmentation seeds (babble pool cut to MS too). The local VoxCeleb1 audio is itself cut to about 5 s, so MS above
5000 gives the existing cache. Re-encoding at 5000 reproduces cache/zca20 exactly (checked 2026-11-12).

  python build_cache_len.py MS     -> cache_<MS>/zca20/*.npy, cache_<MS>/status.json
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import screen   # noqa: E402


def main():
    ms = int(sys.argv[1])
    root = os.path.join(HERE, f"cache_{ms}")
    os.makedirs(os.path.join(root, "zca20"), exist_ok=True)
    link = os.path.join(root, "zca20_cal.npz")
    if not os.path.exists(link):
        os.symlink(os.path.join("..", "cache", "zca20_cal.npz"), link)
    screen.MAX_MS = ms
    screen.CACHE = root
    entries = screen.split()
    screen.build_cache(entries, encs=("zca20",))
    screen.log(f"cache_{ms} done")


if __name__ == "__main__":
    main()

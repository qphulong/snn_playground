"""verify_outputs.py — check downloaded full-scale outputs before trusting them.

  python verify_outputs.py <dir> [<dir> ...] [--local-root vox1:7=../../datasets/vox1/dev_07]

Per npz: no failed fingerprints, one row per expected utterance (x copies), every clean row has
its augmented partners, unique labels, shapes as the version says, padding beyond n_frames is
zero, finite weights, sane clip lengths and hidden rates. Across files: A and B carry the same
labels; calibration identical in every directory. With --local-root, the utterance picks must
equal a local enumerate_shard of the same shard (selection is deterministic across machines).
lab_06 windows (meta "window" W): T_ms up to W x max_ms, labels person/session/w<first>-<last>, local picks enumerated
with the same window.
"""
import argparse
import glob
import json
import os
import sys
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

EXPECT = {"A_final": dict(weights=(2, 11, 128), n_in=128, H=128, hz=(3, 20)),
          "B_final": dict(weights=(4, 11, 40), n_in=80, H=40, hz=(2, 10)),
          # lab_01 exp1 pick: calibrated to 20 Hz hidden / 20 Hz input on 8 vox2 shard01 clips
          "B_hz20_in20": dict(weights=(4, 11, 40), n_in=80, H=40, hz=(15, 25), in_hz=(15, 25)),
          # lab_02 exp2: B_hz20_in20 + L2 heads on the frozen L1's spikes, each calibrated to 20 Hz
          "B2_hz20": dict(weights=(4, 11, 40), n_in=80, H=40, hz=(15, 25), in_hz=(15, 25),
                          heads=dict(l2x4=(2, 6, 40), l2x2=(2, 6, 20)), head_hz=(15, 25)),
          # lab_03: fully connected soft-WTA, 24 hidden, image = (types, all 20 bands, hidden)
          "F_sparse24": dict(weights=(4, 20, 24), n_in=80, H=24, hz=(15, 25), in_hz=(15, 25))}
# lab_04: the same network with other routing seeds
EXPECT["F_sparse24_s1"] = EXPECT["F_sparse24_s2"] = EXPECT["F_sparse24"]
EXPECT["P2_s0"] = EXPECT["P2_s1"] = EXPECT["P2_s2"] = EXPECT["F_sparse24"]   # lab_09: 2 passes, same shapes
# lab_05: one network of 120 hidden neurons
EXPECT["F_sparse120"] = dict(EXPECT["F_sparse24"], weights=(4, 20, 120), H=120)


def check(f):
    z = np.load(f)
    m = json.loads(str(z["meta_json"]))
    v, aug, N = m["version"], m["aug_copies"], len(z["labels"])
    e = EXPECT[v]
    bad = []
    ok = lambda c, msg: c or bad.append(msg)   # noqa: E731
    labels = [str(x) for x in z["labels"]]
    clean = [l for l in labels if "#aug" not in l]
    ok(N == m["n_jobs"], f"{m['n_jobs'] - N} failed fingerprints")
    ok(len(set(labels)) == N, "duplicate labels")
    ok(N == len(clean) * (1 + aug), f"N {N} != clean {len(clean)} x {1 + aug}")
    want = {f"{l}#aug{c}" for l in clean for c in range(1, aug + 1)}
    ok(want == set(labels) - set(clean), "augmented rows do not pair with clean rows")
    kinds = Counter(str(k) for k in z["aug_kind"])
    ok(kinds[""] == len(clean), "aug_kind '' count != clean count")
    per_sess = Counter((p, s) for p, s, l in zip(z["person_ids"], z["session_ids"], labels)
                       if "#aug" not in l)
    ok(not m["per_session"] or max(per_sess.values()) <= m["per_session"],
       "more rows (utterances / windows) per session than k")   # per_session 0 = all utterances
    ok(z["weights"].shape[1:] == e["weights"], f"weights {z['weights'].shape}")
    ok(np.isfinite(z["weights"].astype(np.float32)).all(), "non-finite weights")
    ok(("in_frames" in z) == m.get("frames", True), "frame arrays present != meta frames")
    if "in_frames" in z:                      # frames are optional since 2026-10-24 (fullscale --frames)
        ok(z["in_frames"].shape[1] == e["n_in"] and z["hid_frames"].shape[1] == e["H"], "frame dims")
        F = z["in_frames"].shape[2]
        nf = z["n_frames"]
        ok(nf.max() == F and nf.min() > 0, f"n_frames range {nf.min()}..{nf.max()} vs F {F}")
        pad = np.arange(F)[None, :] >= nf[:, None]
        ok(not (z["in_frames"].transpose(0, 2, 1)[pad].any() or z["hid_frames"].transpose(0, 2, 1)[pad].any()),
           "nonzero frames beyond n_frames")
    T = z["T_ms"]
    W = m.get("window", 0)                    # lab_06: a row = W joined pieces, each capped at max_ms
    ok(T.min() > 0 and T.max() <= m["max_ms"] * max(W, 1), f"T_ms {T.min()}..{T.max()}")
    if W:
        ok(all("/w" in l.split("#")[0] for l in clean), "window rows without a w<first>-<last> label")
    isc = z["aug_kind"] == ""
    hz = (z["hid_counts"].astype(float) / (T[:, None] / 1000))[isc].mean()
    ok(e["hz"][0] <= hz <= e["hz"][1], f"hidden rate {hz:.2f} Hz")
    in_hz = (z["in_counts"].astype(float) / (T[:, None] / 1000))[isc].mean()
    ok(in_hz >= e.get("in_hz", (0, 1e9))[0] and in_hz <= e.get("in_hz", (0, 1e9))[1],
       f"input rate {in_hz:.2f} Hz")
    silent = (z["hid_counts"][isc] == 0).mean() * 100
    ok(silent <= 10, f"{silent:.1f}% silent hidden cells")
    head_rep = {}
    for h, shape in e.get("heads", {}).items():
        ok(f"weights_{h}" in z and z[f"weights_{h}"].shape[1:] == shape, f"head {h} weights shape")
        if f"weights_{h}" not in z:
            continue
        ok(np.isfinite(z[f"weights_{h}"].astype(np.float32)).all(), f"head {h} non-finite weights")
        hh = (z[f"hid_counts_{h}"].astype(float) / (T[:, None] / 1000))[isc].mean()
        hs = (z[f"hid_counts_{h}"][isc] == 0).mean() * 100
        ok(e["head_hz"][0] <= hh <= e["head_hz"][1], f"head {h} rate {hh:.2f} Hz")
        ok(hs <= 10, f"head {h}: {hs:.1f}% silent cells")
        head_rep[h] = dict(hz=round(hh, 2), silent_pct=round(hs, 2))
    if e.get("heads"):
        ok(m.get("l2_scales") and set(m["l2_scales"]) == set(e["heads"]), "l2_scales missing in meta")
    rep = dict(file=os.path.basename(f), version=v, N=N, clean=len(clean),
               sessions=len(per_sess), speakers=len({p for p, _ in per_sess}),
               aug={k: c for k, c in sorted(kinds.items()) if k}, hid_hz=round(hz, 2), in_hz=round(in_hz, 2),
               silent_pct=round(silent, 2), heads=head_rep, window=W, max_T_s=round(T.max() / 1000, 2), mean_T_s=round(T[isc].mean() / 1000, 2),
               s_fp_worker=round(m["sec_per_fp_worker"], 3), MB=round(os.path.getsize(f) / 1e6),
               problems=bad)
    return rep, set(clean), m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--local-root", action="append", default=[],
                    help="<corpus>:<shard>=<local dir>, compare the utterance picks")
    a = ap.parse_args()
    local = {k: p for k, p in (x.split("=", 1) for x in a.local_root)}
    all_ok, cals = True, {}
    for d in a.dirs:
        print(f"== {d}")
        for c in sorted(glob.glob(os.path.join(d, "calibration_*.json"))):
            j = json.load(open(c))
            j["cal_root"] = os.path.basename(j["cal_root"])   # mount paths differ, the shard must not
            cals.setdefault(os.path.basename(c), []).append(j)
        by_shard = {}
        for f in sorted(glob.glob(os.path.join(d, "fp_*.npz"))):
            rep, clean, m = check(f)
            by_shard.setdefault((m["corpus"], m["shard"], m.get("split", "1/1")), {})[m["version"]] = (clean, m)
            all_ok &= not rep["problems"]
            print(json.dumps(rep))
        for (corpus, shard, split), vs in by_shard.items():
            sets = [c for c, _ in vs.values()]
            if len(sets) > 1 and any(s != sets[0] for s in sets):
                all_ok = False
                print(f"  PROBLEM {corpus} {shard}: versions carry different clean labels")
            key = f"{corpus}:{int(shard.split('_')[-1].replace('vox2-voices-200person-shard', ''))}"
            if key in local:
                import fullscale as FS
                m = next(iter(vs.values()))[1]
                ents = FS.enumerate_shard(local[key], m["per_session"], m.get("window", 0))
                ents = ents[:m.get("limit") or None]
                si, sn = (int(x) for x in split.split("/"))           # lab_05 halves: that half's speakers only
                spk = set(sorted({e["person_id"] for e in ents})[si - 1::sn])
                ref = {e["label"] for e in ents if e["person_id"] in spk}
                same = ref == sets[0]
                all_ok &= same
                print(f"  picks vs local {local[key]} (split {split}): {'identical' if same else 'DIFFERENT'} "
                      f"({len(ref)} local, {len(sets[0])} kaggle)")
        if glob.glob(os.path.join(d, "fp_*.parts")):
            print("  unfinished parts:", glob.glob(os.path.join(d, "fp_*.parts")))
    for name, cs in cals.items():
        same = all(c == cs[0] for c in cs)
        all_ok &= same
        print(f"calibration {name}: {len(cs)} copies, {'identical' if same else 'DIFFERENT'}")
    print("ALL OK" if all_ok else "PROBLEMS FOUND")


if __name__ == "__main__":
    main()

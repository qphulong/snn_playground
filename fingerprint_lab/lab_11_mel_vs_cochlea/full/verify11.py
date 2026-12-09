"""verify11.py — check one downloaded lab_11 extraction wave before upload; ALL OK or a list of problems.

  python verify11.py --wave snn outputs_snn/*        (wave 1; on ALL OK writes kernels/l11_rows_ref.json)
  python verify11.py --wave zca outputs_zca/*        (then mel0 / mel1 / mel2: checked against that reference)

snn, per session folder (<out>/<corpus>_<part>/): fp_P2M_s{0,1,2}__<corpus>__<stem>.npz + fp_C0M__<corpus>__<stem>.npz +
  summary.json.
  rows:   the 4 files have the same labels in the same order; N = n_jobs (no failed rows); N = lab_09's rows for the
          part (lab_09 outputs_w*/<part>/summary.json P2_s0 N); no unfinished parts; meta = P2M version, mel20 calibration
  P2M:    weights (N, 4, 20, 24) finite, >= 0; clean input ~20 Hz, hidden ~20 Hz; all 3 networks share in_counts
  C0M:    (N, 4, 20, 80) finite, |c| <= 1, symmetric, diagonal 1 (0 for a silent input); in_counts = hid_counts
  vox2:   every window = clean + #aug1 + #aug2; vox1: clean only
  ids:    vox1 / vox2 speakers disjoint
  -> reference per part: N, and per copy (0 clean, 1, 2) the row count + sha256 of the labels and of aug_kind, in order.
frame waves (ecapa-<wave>__<corpus>__<stem>/): meta front mel20, wave, thirds (vox2 only), rows = n_jobs; labels and
  aug_kind = the reference's (zca: every row; melC: the copy-C rows), same order; offsets consistent, no empty row;
  zca (F, 20) in [-120, 120] / mel (F, 80); third.npy = the thirds rule recomputed from each label (vox2), -1 (vox1);
  mel: frames per copy = zca's (+-1 per row, needs the zca wave verified first).
"""
import argparse
import glob
import hashlib
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
L9 = os.path.join(HERE, "..", "..", "lab_09_fullscale_2pass")
REF = os.path.join(HERE, "kernels", "l11_rows_ref.json")
sys.path.insert(0, HERE)
VERS = ("P2M_s0", "P2M_s1", "P2M_s2")


def lab09_rows():
    n, whole = {}, {}
    for d in glob.glob(os.path.join(L9, "outputs_w*", "*", "summary.json")):
        s = json.load(open(d))
        part = os.path.basename(os.path.dirname(d))                    # vox2_shard01-h1of2
        rows = sum(v["N"] for k, v in s["files"].items() if "P2_s0" in k)
        n[part] = rows
        if "-h" in part:                                                # whole shard (one-wave run) = sum of its parts
            whole[part.split("-h")[0]] = whole.get(part.split("-h")[0], 0) + rows
    n.update(whole)
    return n


def h(a):
    return hashlib.sha256("\n".join(map(str, a)).encode()).hexdigest()[:16]


def copy_of(lab):
    return np.array([int(x.split("#aug")[1]) if "#aug" in x else 0 for x in lab])


def ref_entry(lab, aug):
    c = copy_of(lab)
    return dict(N=int(len(lab)), copies={str(k): dict(n=int((c == k).sum()), labels=h(lab[c == k]), aug_kind=h(aug[c == k]))
                                         for k in sorted(set(c.tolist()))})


def check_frames(folder, wave, ref, spk):
    """One frame wave's folder against the snn wave's reference (see the module docstring)."""
    from fullscale import third_of
    name = os.path.basename(folder.rstrip("/"))
    corpus = name.split("_", 1)[0]
    ecs = glob.glob(os.path.join(folder, f"ecapa-{wave}__{corpus}__*", "meta.json"))
    keep = {"summary.json", "fullscale.py", *(f"calibration_P2M_s{i}.json" for i in range(3))}   # every session's code + calibration
    other = [p for p in glob.glob(os.path.join(folder, "*")) if os.path.basename(p) not in keep
             and not os.path.basename(p).startswith(f"ecapa-{wave}__")]
    if len(ecs) != 1 or other or not os.path.exists(os.path.join(folder, "summary.json")):
        return [f"expected one ecapa-{wave}__{corpus}__*/meta.json + summary.json only, found {ecs} + {other}"]
    if name not in ref:
        return ["no snn-wave reference for this part (run verify11.py --wave snn first)"]
    ec, bad = os.path.dirname(ecs[0]), []
    s = json.load(open(os.path.join(folder, "summary.json")))
    if s.get("unfinished_parts"):
        bad.append(f"unfinished {s['unfinished_parts']}")
    m = json.load(open(ecs[0]))
    key = "zca" if wave == "zca" else "mel"
    lab = np.load(os.path.join(ec, "label.npy"))
    aug = np.load(os.path.join(ec, "aug_kind.npy"))
    if m.get("front") != "mel20" or m.get("wave") != wave or m.get("thirds") != (corpus == "vox2") \
            or m.get("rows") != len(lab) or m.get("n_jobs") != len(lab):
        bad.append(f"meta front {m.get('front')} wave {m.get('wave')} thirds {m.get('thirds')} rows {m.get('rows')} "
                   f"n_jobs {m.get('n_jobs')} labels {len(lab)}")
    r = ref[name]
    want = r["copies"] if wave == "zca" else {wave[3:]: r["copies"].get(wave[3:])}
    if wave == "zca":
        if len(lab) != r["N"] or ref_entry(lab, aug)["copies"] != r["copies"]:
            bad.append(f"rows / labels / aug_kind != the snn wave's ({len(lab)} vs {r['N']})")
    elif want[wave[3:]] is None or (len(lab), h(lab), h(aug)) != tuple(want[wave[3:]][k] for k in ("n", "labels", "aug_kind")):
        bad.append(f"rows / labels / aug_kind != the snn wave's copy-{wave[3:]} rows ({len(lab)})")
    if len(np.load(os.path.join(ec, "person.npy"))) != len(lab) or len(np.load(os.path.join(ec, "session.npy"))) != len(lab):
        bad.append("person / session length")
    off = np.load(os.path.join(ec, f"{key}_off.npy"))
    q = np.load(os.path.join(ec, f"{key}.npy"), mmap_mode="r")
    if len(off) != len(lab) + 1 or off[0] != 0 or off[-1] != len(q) or (np.diff(off) <= 0).any():
        bad.append("offsets inconsistent / empty rows")
    if q.shape[1:] != ((20,) if key == "zca" else (80,)):
        bad.append(f"{key} shape {q.shape}")
    if key == "zca":
        smp = q[:: max(len(q) // 200000, 1)]
        if smp.min() < -120 or smp.max() > 120:
            bad.append("zca out of range")
    for k in ("zca.npy", "mel.npy"):
        if k[:3] != key and os.path.exists(os.path.join(ec, k)):
            bad.append(f"{k} written in the {wave} wave")
    th = np.load(os.path.join(ec, "third.npy"))
    if corpus == "vox2":
        exp = np.array([third_of(x.split("#aug")[0], c) for x, c in zip(lab, copy_of(lab))])
        if not np.array_equal(th, exp):
            bad.append(f"third.npy != the thirds rule ({(th != exp).sum()} rows)")
    elif (th != -1).any():
        bad.append("vox1 rows not whole windows")
    nf = np.diff(off)
    c = copy_of(lab)
    frames = {str(k): int(nf[c == k].sum()) for k in sorted(set(c.tolist()))}
    if wave == "zca":
        r["zca_frames"] = frames
    elif "zca_frames" not in r:
        bad.append("no zca frame counts in the reference (verify the zca wave first)")
    elif abs(frames[wave[3:]] - r["zca_frames"][wave[3:]]) > len(lab):
        bad.append(f"mel frames {frames[wave[3:]]} vs zca {r['zca_frames'][wave[3:]]} (> 1 per row apart)")
    for p in set(np.load(os.path.join(ec, "person.npy")).astype(str)):
        spk.setdefault(p, set()).add(corpus)
    return bad


def rate(z, key, clean):
    return float((z[key].astype(float) / (z["T_ms"][:, None] / 1000))[clean].mean())


def check(folder, ref, spk, refs):
    bad = []
    name = os.path.basename(folder.rstrip("/"))
    corpus = name.split("_", 1)[0]
    files = {v: glob.glob(os.path.join(folder, f"fp_{v}__{corpus}__*.npz")) for v in VERS + ("C0M",)}
    if any(len(f) != 1 for f in files.values()) or not os.path.exists(os.path.join(folder, "summary.json")):
        return [f"files {files}, summary {os.path.exists(os.path.join(folder, 'summary.json'))}"]
    s = json.load(open(os.path.join(folder, "summary.json")))
    if s.get("unfinished_parts"):
        bad.append(f"unfinished {s['unfinished_parts']}")
    zs = {v: np.load(f[0]) for v, f in files.items()}
    z0 = zs["P2M_s0"]
    N = len(z0["labels"])
    clean = z0["aug_kind"] == ""
    for v, z in zs.items():
        meta = json.loads(str(z["meta_json"]))
        if not np.array_equal(z["labels"], z0["labels"]):
            bad.append(f"{v}: rows differ from P2M_s0")
        if len(z["labels"]) != meta["n_jobs"]:
            bad.append(f"{v}: {meta['n_jobs'] - len(z['labels'])} failed rows")
        if v != "C0M" and meta["version"] != v:
            bad.append(f"{v}: meta version {meta['version']}")
    if name not in ref:
        bad.append("no lab_09 row count to compare")
    elif ref[name] != N:
        bad.append(f"rows {N} != lab_09's {ref[name]}")
    k = np.sort(np.random.default_rng(0).choice(N, min(500, N), replace=False))
    for v in VERS:
        z = zs[v]
        if z["weights"].shape[1:] != (4, 20, 24):
            bad.append(f"{v}: weights shape {z['weights'].shape}")
        w = z["weights"][k].astype(np.float32)
        if not np.isfinite(w).all() or w.min() < 0:
            bad.append(f"{v}: weights not finite / negative")
        if not np.array_equal(z["in_counts"], z0["in_counts"]):
            bad.append(f"{v}: input spikes differ from P2M_s0 (one input for 3 networks)")
        hin, hhid = rate(z, "in_counts", clean), rate(z, "hid_counts", clean)
        if not (17 < hin < 24 and 16 < hhid < 25):
            bad.append(f"{v}: rates in {hin:.1f} hid {hhid:.1f} Hz")
    c = zs["C0M"]
    W = c["weights"][k].astype(np.float32)
    if W.shape[1:] != (4, 20, 80) or not np.isfinite(W).all() or np.abs(W).max() > 1.001:
        bad.append("C0M not finite / |c| > 1 / shape")
    idx = c["in_idx"][:, :, 0].ravel()
    C = np.zeros((len(W), 80, 80), np.float32)
    C[:, idx, :] = W.reshape(len(W), 80, 80)
    if np.abs(C - C.transpose(0, 2, 1)).max() > 1e-3:
        bad.append("C0M not symmetric")
    if np.abs(np.diagonal(C, axis1=1, axis2=2) - (c["in_counts"][k] > 0)).max() > 1e-3:
        bad.append("C0M diagonal != 1 / 0")
    if not np.array_equal(c["in_counts"], c["hid_counts"]):
        bad.append("C0M in_counts != hid_counts")
    lab = z0["labels"]
    base = np.array([x.split("#aug")[0] for x in lab])
    copy = np.array([int(x.split("#aug")[1]) if "#aug" in x else 0 for x in lab])
    if corpus == "vox2":
        u, inv = np.unique(base, return_inverse=True)
        cnt = np.bincount(inv, minlength=len(u))
        csum = np.bincount(inv, weights=copy, minlength=len(u))
        if (cnt != 3).any() or (csum != 3).any():
            bad.append(f"windows without exactly clean + #aug1 + #aug2: {(cnt != 3).sum()}")
    elif (~clean).any():
        bad.append("vox1 rows not clean")
    if glob.glob(os.path.join(folder, "ecapa*")):
        bad.append("frames folder in the snn wave")
    refs[name] = ref_entry(lab, z0["aug_kind"])
    for p in set(z0["person_ids"].astype(str)):
        spk.setdefault(p, set()).add(corpus)
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wave", required=True, choices=("snn", "zca", "mel0", "mel1", "mel2"))
    ap.add_argument("folders", nargs="+")
    a = ap.parse_args()
    ref09 = lab09_rows()
    rows_ref = json.load(open(REF)) if os.path.exists(REF) else {}
    new = {}
    spk, problems, n = {}, {}, 0
    for f in sorted(a.folders):
        if not os.path.isdir(f):
            continue
        b = check(f, ref09, spk, new) if a.wave == "snn" else check_frames(f, a.wave, rows_ref, spk)
        n += 1
        print(f"{os.path.basename(f)}: {'OK' if not b else b}", flush=True)
        if b:
            problems[f] = b
    both = [p for p, c in spk.items() if len(c) > 1]
    if both:
        problems["speakers"] = f"{len(both)} speakers in vox1 and vox2"
    if a.wave in ("mel1", "mel2"):
        missing = sorted(k for k in rows_ref if k.startswith("vox2") and k not in {os.path.basename(f.rstrip("/")) for f in a.folders})
    else:
        missing = sorted(set(rows_ref) - {os.path.basename(f.rstrip("/")) for f in a.folders}) if a.wave != "snn" else []
    if missing:
        problems["missing"] = missing
    print(f"\n{n} folders: " + ("ALL OK" if not problems else f"{len(problems)} with problems: {list(problems)}"))
    if not problems and a.wave in ("snn", "zca"):
        if a.wave == "snn":
            assert n == 38 or os.environ.get("L11_PARTIAL"), "the reference is written from all 38 parts only"
            rows_ref = new
        json.dump(rows_ref, open(REF, "w"), indent=1, sort_keys=True)
        print(f"reference -> {REF}")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()

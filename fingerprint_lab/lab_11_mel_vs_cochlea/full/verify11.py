"""verify11.py — check downloaded lab_11 S-mel session folders before upload; ALL OK or a list of problems.

Per session folder (<out>/<corpus>_<part>/): fp_P2M_s{0,1,2}__<corpus>__<stem>.npz + fp_C0M__<corpus>__<stem>.npz + summary.json.
  rows:   the 4 files have the same labels in the same order; N = n_jobs (no failed rows); N = lab_09's rows for the
          part (lab_09 outputs_w*/<part>/summary.json P2_s0 N); no unfinished parts; meta = P2M version, mel20 calibration
  P2M:    weights (N, 4, 20, 24) finite, >= 0; clean input ~20 Hz, hidden ~20 Hz; all 3 networks share in_counts
  C0M:    (N, 4, 20, 80) finite, |c| <= 1, symmetric, diagonal 1 (0 for a silent input); in_counts = hid_counts
  vox2:   every window = clean + #aug1 + #aug2; vox1: clean only
  ids:    vox1 / vox2 speakers disjoint

  python verify11.py outputs_w1/* outputs_w2/*
"""
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
L9 = os.path.join(HERE, "..", "..", "lab_09_fullscale_2pass")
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


def rate(z, key, clean):
    return float((z[key].astype(float) / (z["T_ms"][:, None] / 1000))[clean].mean())


def check(folder, ref, spk):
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
    for p in set(z0["person_ids"].astype(str)):
        spk.setdefault(p, set()).add(corpus)
    return bad


def main():
    ref = lab09_rows()
    spk, problems, n, rows = {}, {}, 0, 0
    for f in sorted(sys.argv[1:]):
        if not os.path.isdir(f):
            continue
        b = check(f, ref, spk)
        n += 1
        print(f"{os.path.basename(f)}: {'OK' if not b else b}", flush=True)
        if b:
            problems[f] = b
    both = [p for p, c in spk.items() if len(c) > 1]
    if both:
        problems["speakers"] = f"{len(both)} speakers in vox1 and vox2"
    print(f"\n{n} folders: " + ("ALL OK" if not problems else f"{len(problems)} with problems: {list(problems)}"))


if __name__ == "__main__":
    main()

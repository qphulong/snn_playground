"""prepare_gpu_round.py — lab_10 real GPU runs (E1 / E2 / E3 / C2), built ready to push; pushes only with --push.

Data: qphulong/vox1and2-fingerprints-tripletstdp v36+ (public; uploaded 2026-12-02 in 4 batches): fp_C0__*.npz for
C2, <corpus>_<part>__{mel,zca,...}.npy for E1-E3, all 72 lab_09 parts in one dataset (lab_09 fingerprints = v32).

Round 1 (8 accounts, one GPU session each, all at once):
  qphulong E1 s1234 | phlongquan E1 s1235 | phulongquan02 E1 s1236     (ECAPA C=1024 mel80, ~12.7 h -> 2 sessions)
  quanphulong03 E2 s1234 | selenajexin E2 s1235 | jexinselena E2 s1236 (ECAPA C=1024 zca80, ~12.7 h -> 2 sessions)
  jselena E3 s1234, s1235, s1236 in one session                         (ECAPA small mel80, ~2.2 h each)
  longquanph C2 s1234, s1235, s1236 in one session                      (ann_backend --version C0, ~1 h each)
  on each account's existing GPU notebook ann-backend-triplet-fingerprints.
Round 2 (after round 1 has finished): the 6 E1 / E2 runs and E3 s1236 (jselena) continue in a NEW private notebook of the SAME account
  (l10-ecapa-cont), which mounts round 1's output (a notebook cannot mount its own output) and resumes from
  ckpt_<tag>.pt (epoch, optimiser, LR schedule, history continue). A 3rd session, if needed: round 3 = back on
  ann-backend-triplet-fingerprints resuming from l10-ecapa-cont.

Round 4 = E4 (added 2026-12-07, user): ECAPA small on zca80 (S's input, E3's size), one seed per account in a NEW
  private notebook l10-ecapa-e4 (earlier notebooks' outputs stay untouched):
  jselena E4 s1234 | longquanph E4 s1235 | selenajexin E4 s1236   (~4-5 h each)

  python prepare_gpu_round.py --round 1            # build only (kernels/<account>__<slug>/), print the plan
  python prepare_gpu_round.py --round 1 --push     # USER'S GO ONLY: push all of the round
  python prepare_gpu_round.py --round 1 --push --only jselena longquanph   # re-push some accounts only
"""
import argparse
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_ann_notebook as BA     # noqa: E402
import build_ecapa_notebook as BE   # noqa: E402

SEEDS = (1234, 1235, 1236)
ECAPA_RUNS = {   # account: (input, arch, seeds)
    "qphulong": ("mel80", "c1024", (1234,)), "phlongquan": ("mel80", "c1024", (1235,)),
    "phulongquan02": ("mel80", "c1024", (1236,)),
    "quanphulong03": ("zca80", "c1024", (1234,)), "selenajexin": ("zca80", "c1024", (1235,)),
    "jexinselena": ("zca80", "c1024", (1236,)),
    "jselena": ("mel80", "small", SEEDS),
}
C2_ACCOUNT = "longquanph"
E3_UNFINISHED = (1236,)   # round 1 stopped it after epoch 11 (about 5 h per seed, 3 seeds do not fit in 11.5 h)
CONT = ("l10-ecapa-cont", "l10-ecapa-cont")
ARM = {("mel80", "c1024"): "E1", ("zca80", "c1024"): "E2", ("mel80", "small"): "E3", ("zca80", "small"): "E4"}
E4_RUNS = {"jselena": 1234, "longquanph": 1235, "selenajexin": 1236}
E4_NB = ("l10-ecapa-e4", "l10-ecapa-e4")


def build_round(rnd, only=None):
    kds = []
    want = lambda acc: not only or acc in only  # noqa: E731
    if rnd == 1:
        for acc, (inp, arch, seeds) in ECAPA_RUNS.items():
            if not want(acc):
                continue
            runs = [f"--input {inp} --arch {arch} --seed {s}" for s in seeds]
            kds.append((acc, BE.build(runs, acc, epochs=40), f"lab_10 {ARM[inp, arch]} seeds {list(seeds)} session 1"))
        if want(C2_ACCOUNT):
            runs = [f"--version C0 --per-session-epoch 2 --seed {s}" for s in SEEDS]
            kds.append((C2_ACCOUNT, BA.build("F", False, 40, runs=runs, owner=C2_ACCOUNT),   # default dataset (v36+)
                        "lab_10 C2 (input co-activation, ann_backend --version C0) seeds 1234-1236"))
    elif rnd == 2:
        for acc, (inp, arch, seeds) in ECAPA_RUNS.items():
            if arch != "c1024":
                seeds = E3_UNFINISHED       # seeds 1234, 1235 finished in round 1
            if not want(acc):
                continue
            runs = [f"--input {inp} --arch {arch} --seed {s}" for s in seeds]
            kds.append((acc, BE.build(runs, acc, resume_from=f"{acc}/{BE.SLUG}", epochs=40, slug=CONT[0], title=CONT[1]),
                        f"lab_10 {ARM[inp, arch]} seeds {list(seeds)} session 2 (resume)"))
    elif rnd == 3:
        for acc, (inp, arch, seeds) in ECAPA_RUNS.items():
            if arch != "c1024" or not want(acc):
                continue
            runs = [f"--input {inp} --arch {arch} --seed {s}" for s in seeds]
            kds.append((acc, BE.build(runs, acc, resume_from=f"{acc}/{CONT[0]}", epochs=40),
                        f"lab_10 {ARM[inp, arch]} seeds {list(seeds)} session 3 (resume)"))
    elif rnd == 4:
        for acc, seed in E4_RUNS.items():
            if not want(acc):
                continue
            kds.append((acc, BE.build([f"--input zca80 --arch small --seed {seed}"], acc, epochs=40,
                                      slug=E4_NB[0], title=E4_NB[1]), f"lab_10 E4 seeds [{seed}] session 1"))
    return kds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--round", type=int, choices=(1, 2, 3, 4), required=True)
    ap.add_argument("--push", action="store_true", help="push every notebook of the round (user's go only)")
    ap.add_argument("--only", nargs="+", help="accounts to build/push (default: all of the round)")
    a = ap.parse_args()
    kds = build_round(a.round, a.only)
    assert not a.only or len(kds) == len(a.only), ("unknown account in --only", a.only)
    for acc, kd, note in kds:
        meta = json.load(open(os.path.join(kd, "kernel-metadata.json")))
        print(f"{acc:14s} {meta['id']:48s} data {meta['dataset_sources']} kernels {meta['kernel_sources']} | {note}")
    bad = subprocess.run(["grep", "-rlE", r"KAGGLE_KEY|\"key\":|@gmail", *[kd for _, kd, _ in kds]],
                         capture_output=True, text=True).stdout.strip()
    assert not bad, f"credential-like strings in {bad}"
    if a.push:
        for acc, kd, note in kds:
            r = subprocess.run([sys.executable, os.path.join(HERE, "push.py"), kd, "--note", note + " (user go)"],
                               capture_output=True, text=True)
            print(acc, (r.stdout.strip().splitlines() or [""])[-1], r.stderr.strip()[-200:], flush=True)


if __name__ == "__main__":
    main()

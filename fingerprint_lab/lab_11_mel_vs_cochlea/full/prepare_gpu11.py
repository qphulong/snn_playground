"""prepare_gpu11.py — lab_11 GPU runs (7 arms x 3 seeds), built ready to push; pushes only with --push (user's go).

Data: qphulong/vox1and2-fingerprints-tripletstdp, lab_11's FRESH version, filled wave by wave (latest version mounted):
fp_P2M_s{0,1,2}__*.npz (S-mel, C1-mel), fp_C0M__*.npz (C2-mel) from wave snn; <part>-zca__* (E2-mel, E4-mel) from
wave zca; <part>-mel0__* (E1, E3) from wave mel0. mel1 / mel2 are in qphulong/snn-lab-11-temp-dataset (adding them to
the main dataset gave a Kaggle internal server error): E1 / E3 notebooks mount both and glob <parent>/*/ (93 + 7 parts).
Times from lab_10 (T4): E1/E2 C1024 ~20-23 min/epoch -> 40 epochs ~13-15 h = 2 sessions; E3/E4 C184 ~7.5 min/epoch
-> ~5 h per seed; backend (S / C1 / C2) ~1 h per seed. One GPU session per account per round.

Round 1 (needs wave snn uploaded):
  longquanph S-mel s1234-1236 + C2-mel s1234-1236 (ann_backend, ~6 h) | jselena C1-mel (shuffled) s1234-1236 (~3 h)
  then leak_check.py on S-mel (local: keep the vox1 snn npz after the upload)
Round 2 (needs waves zca + mel0/1/2 uploaded):
  qphulong E1 s1234 | phlongquan E1 s1235 | phulongquan02 E1 s1236          (ECAPA C1024 log-mel 80, session 1 of 2)
  quanphulong03 E2-mel s1234 | selenajexin E2-mel s1235 | jexinselena E2-mel s1236   (ECAPA C1024 on the mel SNN input)
  jselena E3 s1234 + s1235 (~10 h) | longquanph E3 s1236 (~5 h)               (ECAPA C184 log-mel 80)
Round 3 (after round 2): the 6 E1 / E2-mel runs resume in l11-ecapa-cont (same account, mounts round 2's output);
  jselena E4-mel s1234 + s1235 | longquanph E4-mel s1236                      (ECAPA C184 on the mel SNN input)
Round 4 only if round 3 does not finish an E1 / E2-mel run: a 3rd session resuming from l11-ecapa-cont.

  python prepare_gpu11.py --round 1            # build only, print the plan
  python prepare_gpu11.py --round 1 --push     # USER'S GO ONLY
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
BIG = {"qphulong": ("mel80", 1234), "phlongquan": ("mel80", 1235), "phulongquan02": ("mel80", 1236),
       "quanphulong03": ("zca80", 1234), "selenajexin": ("zca80", 1235), "jexinselena": ("zca80", 1236)}
A1, A2 = "longquanph", "jselena"                    # the two accounts outside BIG
CONT, E4_NB = ("l11-ecapa-cont",) * 2, ("l11-ecapa-e4",) * 2
S_FLAGS = "--version P2M_s0 --join P2M_s1,P2M_s2 --per-session-epoch 2"        # = lab_09 arm B on the mel fingerprints
ARM = {"mel80": "E1", "zca80": "E2-mel"}


def build_round(rnd):
    kds = []
    if rnd == 1:
        runs = [f"{S_FLAGS} --seed {s}" for s in SEEDS] + [f"--version C0M --per-session-epoch 2 --seed {s}" for s in SEEDS]
        kds.append((A1, BA.build("F", False, 40, runs=runs, owner=A1), "lab_11 S-mel s1234-1236 + C2-mel s1234-1236"))
        kds.append((A2, BA.build("F", False, 40, runs=[f"{S_FLAGS} --shuffle-weights --seed {s}" for s in SEEDS],
                                 owner=A2), "lab_11 C1-mel (shuffled) s1234-1236"))
    elif rnd == 2:
        for acc, (inp, s) in BIG.items():
            kds.append((acc, BE.build([f"--input {inp} --arch c1024 --seed {s}"], acc, epochs=40),
                        f"lab_11 {ARM[inp]} s{s} session 1"))
        kds.append((A2, BE.build([f"--input mel80 --arch small --seed {s}" for s in SEEDS[:2]], A2, epochs=40),
                    "lab_11 E3 s1234 s1235"))
        kds.append((A1, BE.build(["--input mel80 --arch small --seed 1236"], A1, epochs=40), "lab_11 E3 s1236"))
    elif rnd in (3, 4):
        src = f"{{acc}}/{BE.SLUG}" if rnd == 3 else f"{{acc}}/{CONT[0]}"
        for acc, (inp, s) in BIG.items():
            kw = dict(slug=CONT[0], title=CONT[1]) if rnd == 3 else {}
            kds.append((acc, BE.build([f"--input {inp} --arch c1024 --seed {s}"], acc, resume_from=src.format(acc=acc),
                                      epochs=40, **kw), f"lab_11 {ARM[inp]} s{s} session {rnd - 1} (resume)"))
        if rnd == 3:
            kds.append((A2, BE.build([f"--input zca80 --arch small --seed {s}" for s in SEEDS[:2]], A2, epochs=40,
                                     slug=E4_NB[0], title=E4_NB[1]), "lab_11 E4-mel s1234 s1235"))
            kds.append((A1, BE.build(["--input zca80 --arch small --seed 1236"], A1, epochs=40, slug=E4_NB[0],
                                     title=E4_NB[1]), "lab_11 E4-mel s1236"))
    return kds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--round", type=int, choices=(1, 2, 3, 4), required=True)
    ap.add_argument("--push", action="store_true", help="push every notebook of the round (user's go only)")
    a = ap.parse_args()
    kds = build_round(a.round)
    for acc, kd, note in kds:
        meta = json.load(open(os.path.join(kd, "kernel-metadata.json")))
        print(f"{acc:14s} {meta['id']:48s} data {meta['dataset_sources']} kernels {meta['kernel_sources']} | {note}")
    bad = subprocess.run(["grep", "-rlE", r"KAGGLE_KEY|KGAT_|\"key\":|@gmail", *[kd for _, kd, _ in kds]],
                         capture_output=True, text=True).stdout.strip()
    assert not bad, f"credential-like strings in {bad}"
    if a.push:
        for acc, kd, note in kds:
            r = subprocess.run([sys.executable, os.path.join(HERE, "push.py"), kd, "--note", note + " (user go)"],
                               capture_output=True, text=True)
            print(acc, (r.stdout.strip().splitlines() or [""])[-1], r.stderr.strip()[-200:], flush=True)


if __name__ == "__main__":
    main()

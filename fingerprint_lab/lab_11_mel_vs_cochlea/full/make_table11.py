"""make_table11.py — lab_11 final 7-arm table (best vox1 EER / minDCF per seed, mean ± sd over 3 seeds) next to lab_10's
cochlea numbers, and the S -> E1 gap split into method x capacity x input (lab_10 DIARY's split).

Reads outputs_gpu/*/history_*.json (fetch_gpu11.py); per run tag the history with the most epochs (a resumed session
carries the earlier epochs). -> results/final_table11.json + markdown on stdout.
  python make_table11.py
"""
import glob
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ARMS = [("S-mel", "S", "P2M_s0_join3_pse2_s{}"), ("C1-mel", "C1", "P2M_s0_shufW_join3_pse2_s{}"),
        ("C2-mel", "C2", "C0M_pse2_s{}"), ("E1", "E1", "mel80_c1024_s{}"), ("E2-mel", "E2", "zca80_c1024_s{}"),
        ("E3", "E3", "mel80_small_s{}"), ("E4-mel", "E4", "zca80_small_s{}")]
SEEDS = (1234, 1235, 1236)
# lab_10 (cochlea front end), DIARY final table: EER mean ± sd (C1 one seed)
L10 = {"S": (0.0679, 0.0003), "C1": (0.1508, None), "C2": (0.0624, 0.0002), "E1": (0.0175, 0.0001),
       "E2": (0.0244, 0.0004), "E3": (0.0332, 0.0007), "E4": (0.0408, 0.0005)}


def runs():
    out = {}
    for f in glob.glob(os.path.join(HERE, "outputs_gpu", "*", "history_*.json")):
        tag = os.path.basename(f)[len("history_"):-len(".json")]
        h = json.load(open(f))
        if tag not in out or len(h["history"]) > len(out[tag]["history"]):
            out[tag] = h
    return out


def main():
    R, rows, res = runs(), [], {}
    for name, key, pat in ARMS:
        hs = [R.get(pat.format(s)) for s in SEEDS]
        missing = [s for s, h in zip(SEEDS, hs) if h is None]
        assert not missing, f"{name}: no history for seeds {missing}"
        ep = [len(h["history"]) for h in hs]
        eer = np.array([h["best"]["eer"] for h in hs])
        dcf = np.array([h["best"].get("mindcf01", np.nan) for h in hs])
        res[name] = dict(seeds=dict(zip(map(str, SEEDS), eer.round(4).tolist())), eer_mean=float(eer.mean()),
                         eer_sd=float(eer.std(ddof=1)), mindcf01_mean=float(np.nanmean(dcf)), epochs=ep,
                         lab10_eer=L10[key][0], lab10_sd=L10[key][1])
        l10 = f"{L10[key][0]:.4f}" + (f" ± {L10[key][1]:.4f}" if L10[key][1] else " (1 seed)")
        rows.append(f"| {name} | {' / '.join(f'{e:.4f}' for e in eer)} | {eer.mean():.4f} ± {eer.std(ddof=1):.4f} | "
                    f"{np.nanmean(dcf):.3f} | {l10} | {eer.mean() / L10[key][0]:.3f} | {min(ep)}-{max(ep)} |")
    m = {k: v["eer_mean"] for k, v in res.items()}
    split = dict(method=m["S-mel"] / m["E4-mel"], capacity=m["E4-mel"] / m["E2-mel"], input=m["E2-mel"] / m["E1"],
                 total=m["S-mel"] / m["E1"], gap_S_C1=m["C1-mel"] - m["S-mel"])
    res["_split"] = split
    json.dump(res, open(os.path.join(HERE, "results", "final_table11.json"), "w"), indent=1)
    print("| arm | best EER s1234 / s1235 / s1236 | mean ± sd | minDCF0.01 | lab_10 cochlea | mel / cochlea | epochs |")
    print("|---|---|---|---|---|---|---|")
    print("\n".join(rows))
    print(f"\nS-mel -> E1 gap x{split['total']:.2f} = method x{split['method']:.2f} (S-mel/E4-mel) x capacity "
          f"x{split['capacity']:.2f} (E4-mel/E2-mel) x input x{split['input']:.2f} (E2-mel/E1); "
          f"lab_10: x3.88 = 1.66 x 1.67 x 1.39. S-mel vs shuffled gap {split['gap_S_C1']:.4f} (lab_10 0.0829)")


if __name__ == "__main__":
    main()

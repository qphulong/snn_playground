"""summary.py — lab_11 screen table: every front end's 2-pass trio, the reproduction check and the PLAN rule.

  python summary.py   -> results/summary.md, results/summary.json (missing arms are listed as missing)
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "results")
ARMS = [("Z", "cochlea, exc fixed (lab_08 P2 reproduction)"), ("Zc", "cochlea, exc calibrated"),
        ("M20", "mel 20 bands"), ("M80p", "mel 80 pooled to 20"), ("G", "FFT gammatone (option B)")]
REF = "Zc"          # PLAN rule: every other front end vs the cochlea under the same calibration rule
WIN, TIE = 0.01, 0.005


def jl(p):
    p = os.path.join(R, p)
    return json.load(open(p)) if os.path.exists(p) else None


def main():
    out, lines = {}, []
    for tag, what in ARMS:
        seeds = [jl(f"wta_screen_{tag}_s{s}.json") for s in range(3)]
        join = jl(f"join_join{tag}.json")
        c0 = jl(f"c0_{tag}.json")
        out[tag] = dict(
            what=what, join=None if join is None else dict(mlp=join["mlp"]["eer"], mlp_sd=join["mlp"]["sd"],
                                                           lda=join["lda"]["eer"]),
            seeds=[None if s is None else dict(mlp=s["mlp"]["weights"]["eer"], lda=s["lda"]["weights"]["eer"],
                                               input_mlp=s["mlp"]["input"]["eer"], input_lda=s["lda"]["input"]["eer"],
                                               exc=s["exc_scale"], hid_hz=s["health"]["hz_mean"],
                                               in_gain=s.get("in_gain"), front=s.get("front")) for s in seeds],
            in_gain=jl(f"in_gain_cache_j6x8000_{ {'M20': 'mel20', 'M80p': 'mel80p', 'G': 'gtfft20'}.get(tag, '-') }.json"),
            c0=None if c0 is None else c0)
    ref = out[REF]["join"]
    lines.append("| arm | front end | trio mlp | trio lda | Δ mlp vs Zc | Δ lda vs Zc | verdict | per-seed weights mlp / lda | input reader mlp / lda (s0) | exc (s0) | hidden Hz (s0) | in_gain |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for tag, what in ARMS:
        a = out[tag]
        j = a["join"]
        if j is None:
            lines.append(f"| {tag} | {what} | missing | | | | | | | | | |")
            continue
        dm = dl = None
        verdict = ""
        if ref is not None and tag != REF:
            dm, dl = j["mlp"] - ref["mlp"], j["lda"] - ref["lda"]
            if dm <= -WIN and dl <= -WIN:
                verdict = "WIN"
            elif abs(dm) <= TIE and abs(dl) <= TIE:
                verdict = "TIE"
            elif dm >= WIN and dl >= WIN:
                verdict = "LOSS"
            else:
                verdict = "mixed"
        s0 = a["seeds"][0] or {}
        per = " ; ".join("-" if s is None else f"{s['mlp']:.4f} / {s['lda']:.4f}" for s in a["seeds"])
        fmt = lambda v: "" if v is None else f"{v:+.4f}"
        lines.append(f"| {tag} | {what} | {j['mlp']:.4f} ± {j['mlp_sd']:.4f} | {j['lda']:.4f} | {fmt(dm)} | {fmt(dl)} | {verdict} | {per} | "
                     f"{s0.get('input_mlp', float('nan')):.4f} / {s0.get('input_lda', float('nan')):.4f} | {s0.get('exc', float('nan')):.3f} | "
                     f"{s0.get('hid_hz', float('nan')):.2f} | {s0.get('in_gain') or float('nan'):.4f} |")
    # reproduction check: Z seeds vs lab_08_pass_protocol's P2 jsons
    rep = []
    for s in range(3):
        a, b = jl(f"wta_screen_Z_s{s}.json"), jl(f"reference_lab08pp/wta_screen_P2_s{s}.json")
        if a and b:
            rep.append(dict(seed=s, mlp=(a["mlp"]["weights"]["eer"], b["mlp"]["weights"]["eer"]),
                            lda=(a["lda"]["weights"]["eer"], b["lda"]["weights"]["eer"]),
                            identical=a["mlp"]["weights"]["seeds"] == b["mlp"]["weights"]["seeds"]
                            and a["lda"]["weights"]["eer"] == b["lda"]["weights"]["eer"]))
    jz, jr = jl("join_joinZ.json"), jl("reference_lab08pp/join_joinP2.json")
    lines.append("")
    lines.append("Reproduction (Z vs lab_08_pass_protocol P2, weights): " + "; ".join(
        f"s{r['seed']} mlp {r['mlp'][0]:.4f} vs {r['mlp'][1]:.4f}, lda {r['lda'][0]:.4f} vs {r['lda'][1]:.4f}, identical {r['identical']}"
        for r in rep) + (f"; join {jz['mlp']['eer']:.4f} / {jz['lda']['eer']:.4f} vs {jr['mlp']['eer']:.4f} / {jr['lda']['eer']:.4f}"
                         if jz and jr else ""))
    c0rows = [(t, out[t]["c0"]) for t, _ in ARMS if out[t]["c0"]]
    if c0rows:
        lines.append("")
        lines.append("C0 control per front end (input co-activation, no STDP; same readers): " + "; ".join(
            f"{t}: " + ", ".join(f"{k} {c['mlp'][k]['eer']:.4f}/{c['lda'][k]['eer']:.4f}" for k in ("rates", "c0all", "trio")
                                 if k in c["mlp"])
            for t, c in c0rows))
    open(os.path.join(R, "summary.md"), "w").write("\n".join(lines) + "\n")
    json.dump(dict(arms=out, reproduction=rep), open(os.path.join(R, "summary.json"), "w"), indent=1, default=str)
    print("\n".join(lines))


if __name__ == "__main__":
    main()

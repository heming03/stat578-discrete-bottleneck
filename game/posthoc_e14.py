"""POST HOC (after the E14 gate had run; descriptive): per-seed values, the R - P3 gaps at both lengths (the excess gap at 12,000 steps was not a registered rule), the word's and the backbone's class
trajectories (the word EXACT over the clean states, from codes_dyn.npz and codes.npy; the gate's recorded-step means of I used the trainer's shuffle-corrected estimate instead, although the registration
defines I as exact; no rule uses them), the Sender's probe bits for every factor, and the within-arm relation of word and backbone at 12,000 steps.  Also writes ../report/paper/tab_e14.tex.
    python posthoc_e14.py > runs_core/posthoc_e14.txt
"""
import json
import os

import numpy as np

import synth14_gate as G
import synthx_lib as L
from posthoc_e12 import word_exact

HERE = os.path.dirname(os.path.abspath(__file__))
FACTORS = ("shape", "colour", "pos", "scale", "bg")


def trajectories(T, arm):
    """per seed: {step: (backbone bits, exact word bits)}; the end of training is keyed by T"""
    out = []
    for s in G.SEEDS:
        r = L.rec(HERE, G.name(T, arm, s))
        w = word_exact(G.name(T, arm, s))
        steps = [d["step"] for d in r["dynamics"]]
        assert steps[-1] == T and set(w) == set(steps[:-1]) | {"final"}, (G.name(T, arm, s), steps, sorted(map(str, w)))
        out.append({st: (float(d["sender"]["shape"]), float(w["final" if st == T else st])) for st, d in zip(steps, r["dynamics"])})
    return out


def main():
    verdict = json.load(open(os.path.join(HERE, "runs_core", "synth14_verdict.json")))
    C = {(T, a): [G.run_stats(HERE, T, a, s) for s in G.SEEDS] for T in G.LENGTHS for a in G.ARMS}
    for (T, a), rows in C.items():
        cell = verdict["E14-D"]["cells"]["T%d_%s" % (T // 1000, a)]
        assert abs(np.mean([x["B"] for x in rows]) - cell["B"]) < 1e-9 and abs(np.mean([x["I_class"] for x in rows]) - cell["I_class"]) < 1e-9
    out = {"per_seed": {}, "gaps": {}, "trajectories": {}, "probes": {}, "within_12k": {}, "word_earlier_excess": {}}
    print("POST HOC, block E14 (B = the Sender's linear-probe class bits; I = the word's class information, exact over the 5,184 clean states; excess = B - I)")
    for (T, a), rows in C.items():
        key = "T%d_%s" % (T // 1000, a)
        out["per_seed"][key] = {k: [x[k] for x in rows] for k in ("k", "perplexity", "I_class", "B", "B_minus_I", "I_comp", "game")}
        print("  %-7s used %s  perplexity %s\n          I %s  B %s  excess %s" % (key, " ".join("%d" % x["k"] for x in rows), " ".join("%.1f" % x["perplexity"] for x in rows),
              " ".join("%.3f" % x["I_class"] for x in rows), " ".join("%.3f" % x["B"] for x in rows), " ".join("%+.3f" % x["B_minus_I"] for x in rows)))
    print("paired R - P3 (95% t intervals; B at 6,000 and 12,000 steps and the excess at 6,000 are the registered E14-1, E14-3 and E14-2; the excess at 12,000 steps is not registered)")
    for T in G.LENGTHS:
        for key in ("B", "I_class", "B_minus_I", "perplexity"):
            d = [x[key] - y[key] for x, y in zip(C[(T, "R")], C[(T, "P3")])]
            m, lo, hi = L.ci(d)
            out["gaps"]["%s_T%d" % (key, T // 1000)] = {"mean": m, "lo": lo, "hi": hi, "per_seed": d}
            print("  T%-2d %-10s %+.3f [%+.3f, %+.3f]  per seed %s" % (T // 1000, key, m, lo, hi, " ".join("%+.2f" % v for v in d)))
    print("class bits at the recorded steps, means over seeds: Sender backbone / word (exact)")
    for T in G.LENGTHS:
        for a in G.ARMS:
            tr = trajectories(T, a)
            steps = sorted(tr[0])
            mean = {st: (float(np.mean([t[st][0] for t in tr])), float(np.mean([t[st][1] for t in tr]))) for st in steps}
            key = "T%d_%s" % (T // 1000, a)
            out["trajectories"][key] = {"step": steps, "backbone": [mean[s][0] for s in steps], "word": [mean[s][1] for s in steps]}
            print("  %-7s %s" % (key, "  ".join("%d:%.2f/%.2f" % (s, mean[s][0], mean[s][1]) for s in steps)))
            excess = [max(v[1] for s, v in t.items() if s != T) - t[T][1] for t in tr]
            out["word_earlier_excess"][key] = excess
    print("largest excess of an earlier snapshot's word class bits over the final ones, any seed: %s" % ", ".join("%s %+.3f" % (k, max(v)) for k, v in out["word_earlier_excess"].items()))
    print("final Sender probe bits per factor (means; maxima: class 2.585, colour 3, position 3.170, size 1.585, background 2)")
    print("  %-7s %s" % ("cell", " ".join("%7s" % f for f in ("class", "colour", "pos", "size", "bg"))))
    for T in G.LENGTHS:
        for a in G.ARMS:
            recs = [L.rec(HERE, G.name(T, a, s)) for s in G.SEEDS]
            probe = {f: float(np.mean([r["sender"][f]["bits"] for r in recs])) for f in FACTORS}
            out["probes"]["T%d_%s" % (T // 1000, a)] = probe
            print("  T%-2d_%-3s %s" % (T // 1000, a, " ".join("%7.2f" % probe[f] for f in FACTORS)))
    print("12,000 steps, (I, B) per seed, and the correlation of B with I within each arm (five runs each: description only)")
    for a in ("R", "P3"):
        I, B = [x["I_class"] for x in C[(12000, a)]], [x["B"] for x in C[(12000, a)]]
        r = float(np.corrcoef(I, B)[0, 1])
        out["within_12k"][a] = {"I": I, "B": B, "pearson": r}
        print("  %-3s %s   r = %+.2f" % (a, " ".join("(%.3f, %.3f)" % p for p in zip(I, B)), r))
    lo_r, hi_r = min(out["within_12k"]["R"]["I"]), max(out["within_12k"]["R"]["I"])
    matched = [(i, b) for i, b in zip(out["within_12k"]["P3"]["I"], out["within_12k"]["P3"]["B"]) if lo_r <= i <= hi_r]
    out["within_12k"]["P3_matched_to_R_range"] = matched
    if matched:
        print("  balance runs whose word carries as much class as some revival run (%.3f-%.3f bit): %s; revival runs read %.3f-%.3f bit"
              % (lo_r, hi_r, ", ".join("(%.3f, %.3f)" % p for p in matched), min(out["within_12k"]["R"]["B"]), max(out["within_12k"]["R"]["B"])))
    json.dump(out, open(os.path.join(HERE, "runs_core", "posthoc_e14.json"), "w"), indent=1)
    paper_table(verdict)


def paper_table(verdict):
    path = os.path.join(HERE, "..", "report", "paper")
    if not os.path.isdir(path):
        return
    arms = {"B": "recipe", "R": "revival", "P3": "balance 0.3"}
    rows = [r"\begin{tabular}{llrrrrrr}", r"\toprule",
            r"steps & arm & used & perplexity & $I(M;c)$ (bit) & Sender class bits & difference & game acc. \\", r"\midrule"]
    for i, (T, label) in enumerate(((6000, "6{,}000"), (12000, "12{,}000"))):
        if i:
            rows.append(r"\midrule")
        for j, (a, an) in enumerate(arms.items()):
            c = verdict["E14-D"]["cells"]["T%d_%s" % (T // 1000, a)]
            rows.append("%s & %s & %.1f & %.1f & %.2f & %.2f & $%+.2f$ & %.3f \\\\" % (label if j == 0 else "", an, c["k"], c["perplexity"], c["I_class"], c["B"], c["B_minus_I"], c["game"]))
    rows += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(path, "tab_e14.tex"), "w").write("\n".join(rows) + "\n")


if __name__ == "__main__":
    main()

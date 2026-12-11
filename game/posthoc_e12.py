"""POST HOC (after the E12 gate had run): (1) where the capacity of the d4c codes goes, compared with the construction behind g72; (2) the filled arms R and P3 at similar utilisation; (3) the class
bits of d4c next to those of the negative control d4x; (4) the Sender's probe bits for every factor, the training snapshots of the class (backbone against word) and how long the prototype start stayed full.   python posthoc_e12.py > runs_core/posthoc_e12.txt

Codes are read on the 5,184 clean states (state index in mixed radix, shape slowest: shape 6, colour 8, position 9, size 3, background 4); all factors uniform and independent.  U = (class, colour, position),
the factors the d4c world copies into both views; comp = (colour, position), the 72 competitor states of g72 (size and background are redrawn with probability 0.3).  For k used symbols the following
identity holds exactly (every term in bits):
  log2 k = [log2 k - H(M)]  unequal symbol use
         + [H(M) - I(M;U)]  message variation outside U (it follows size or background, the two noisy factors)
         + I(M; comp)       competitor information kept
         + I(M; class)      class information
         + [I(M; class | comp) - I(M; class)]  class information readable only jointly with comp
g72(k) assumes I(M;comp) = log2 72 and no joint term.  B = the Sender's linear-probe class bits (eval.json).  Nothing here was registered; the R - P3 and d4c - d4x contrasts are descriptive only.
"""
import json
import math
import os

import numpy as np

import synthx_lib as L

HERE = os.path.dirname(os.path.abspath(__file__))
SEEDS = range(110, 115)


def entropy(*cols):
    key = np.zeros(len(cols[0]), np.int64)
    for c in cols:
        key = key * (int(c.max()) + 1) + c
    p = np.unique(key, return_counts=True)[1] / len(key)
    return float(-(p * np.log2(p)).sum())


def decompose(codes, cls, col, pos):
    m = np.unique(codes, return_inverse=True)[1].astype(np.int64)
    comp = col * 9 + pos
    k, hm = int(m.max()) + 1, entropy(m)
    i_u = hm + entropy(cls, comp) - entropy(m, cls, comp)
    i_comp = hm + entropy(comp) - entropy(m, comp)
    i_c = hm + entropy(cls) - entropy(m, cls)
    i_c_comp = i_u - i_comp                                    # I(M; class | comp)
    row = {"k": k, "log2k": float(np.log2(k)), "H_M": hm, "unequal_use": float(np.log2(k) - hm), "outside_U": hm - i_u, "I_comp": i_comp, "I_class": i_c,
           "joint": i_c_comp - i_c, "I_colour": hm + entropy(col) - entropy(m, col), "I_pos": hm + entropy(pos) - entropy(m, pos)}
    assert abs(row["unequal_use"] + row["outside_U"] + row["I_comp"] + row["I_class"] + row["joint"] - row["log2k"]) < 1e-9
    assert row["joint"] > -1e-9                                 # class and comp are independent, so I(M;class|comp) >= I(M;class)
    return row


def main():
    ix = np.arange(6 * 8 * 9 * 3 * 4)
    cls, col, pos = ix // 864, (ix // 108) % 8, (ix // 12) % 9
    verdict = json.load(open(os.path.join(HERE, "runs_core", "synth12_verdict.json")))
    out = {"runs": {}, "cells": {}, "contrasts": {}}
    per = {}
    for cell in ("d4c", "d4x"):
        for arm in ("B", "R", "I", "P3"):
            rows = []
            for s in SEEDS:
                name = "syn12_%s_%s_s%d" % (cell, arm, s)
                row = decompose(np.load(os.path.join(HERE, "runs_synth", name, "codes.npy")), cls, col, pos)
                row["B_bits"] = L.bits(L.rec(HERE, name))
                row["perplexity"] = float(2 ** row["H_M"])
                rows.append(row)
                out["runs"][name] = row
            per[(cell, arm)] = rows
            mean = {key: float(np.mean([r[key] for r in rows])) for key in rows[0]}
            stored = verdict["E12-D"]["cells"]["%s_%s" % (cell, arm)]
            assert abs(mean["I_class"] / np.log2(6) - stored["phi_c"]) < 1e-9 and abs(mean["B_bits"] - stored["B"]) < 1e-9    # same numbers as the gate
            out["cells"]["%s_%s" % (cell, arm)] = mean
    json_ci = lambda d: dict(zip(("mean", "lo", "hi"), L.ci(d)), per_seed=[float(x) for x in d])
    out["contrasts"]["d4c_R_minus_P3_B"] = json_ci([a["B_bits"] - b["B_bits"] for a, b in zip(per[("d4c", "R")], per[("d4c", "P3")])])
    out["contrasts"]["d4c_R_minus_P3_I_class"] = json_ci([a["I_class"] - b["I_class"] for a, b in zip(per[("d4c", "R")], per[("d4c", "P3")])])
    out["contrasts"]["d4c_R_minus_P3_perplexity"] = json_ci([a["perplexity"] - b["perplexity"] for a, b in zip(per[("d4c", "R")], per[("d4c", "P3")])])
    for arm in ("R", "P3"):
        shared = [a["B_bits"] - b["B_bits"] for a, b in zip(per[("d4c", arm)], per[("d4c", "B")])]
        redrawn = [a["B_bits"] - b["B_bits"] for a, b in zip(per[("d4x", arm)], per[("d4x", "B")])]
        out["contrasts"]["did_B_%s" % arm] = json_ci([x - y for x, y in zip(shared, redrawn)])       # same seed numbers in both cells
    json.dump(out, open(os.path.join(HERE, "runs_core", "posthoc_e12.json"), "w"), indent=1)
    print("POST HOC, block E12: log2 k = unequal use + outside U + I(M;comp) + I(M;class) + joint (bits, means over 5 seeds; k = used symbols; B = Sender's probe class bits)")
    print("%-7s %5s %7s | %7s %8s %8s %8s %6s | %7s %6s | %5s" % ("cell", "k", "log2 k", "unequal", "outsideU", "I(comp)", "I(class)", "joint", "I(col)", "I(pos)", "B"))
    for key, c in out["cells"].items():
        print("%-7s %5.1f %7.3f | %7.3f %8.3f %8.3f %8.3f %6.3f | %7.3f %6.3f | %5.2f" % (
            key, c["k"], c["log2k"], c["unequal_use"], c["outside_U"], c["I_comp"], c["I_class"], c["joint"], c["I_colour"], c["I_pos"], c["B_bits"]))
    print("the construction behind g72 keeps I(comp) = %.3f of log2 72 and has no joint term" % math.log2(72))
    for arm in ("R", "P3"):
        c = out["cells"]["d4c_%s" % arm]
        rows = per[("d4c", arm)]
        bound = float(np.mean([min(math.log2(6), r["log2k"] - r["I_comp"]) for r in rows]))
        print("d4c %s: competitor information kept %.3f of %.3f bits (lost %.3f); I(class) <= log2 k - I(comp) would allow up to %.3f bits (not necessarily attainable), the codes carry %.3f"
              % (arm, c["I_comp"], math.log2(72), math.log2(72) - c["I_comp"], bound, c["I_class"]))
    fmt = lambda x: "%+.3f [%+.3f, %+.3f]  per seed %s" % (x["mean"], x["lo"], x["hi"], " ".join("%+.2f" % v for v in x["per_seed"]))
    print("descriptive contrasts (unregistered; 95% t intervals over 5 seeds):")
    for key, x in out["contrasts"].items():
        print("  %-27s %s" % (key, fmt(x)))
    extra = more(out)
    json.dump(out, open(os.path.join(HERE, "runs_core", "posthoc_e12.json"), "w"), indent=1)
    print("\n".join(extra))
    paper_table(verdict)


def paper_table(verdict):
    """report/paper/tab_e12.tex from the gate's E12-D cells (the registered descriptive table)"""
    path = os.path.join(HERE, "..", "report", "paper")
    if not os.path.isdir(path):
        return
    cells = {"d4c": r"class shared, $V=128$", "d4x": r"class redrawn, $V=128$", "e60": r"colour noisy, $V=8$"}
    arms = {"B": "recipe", "R": "revival", "P3": "balance 0.3", "I": "prototype start"}
    rows = [r"\begin{tabular}{llrrrrrr}", r"\toprule",
            r"world & arm & used & perplexity & $I(M;c)$ (bit) & $\varphi_c$ & Sender class bits & game acc. \\", r"\midrule"]
    for i, (cell, label) in enumerate(cells.items()):
        if i:
            rows.append(r"\midrule")
        for j, (arm, an) in enumerate(arms.items()):
            c = verdict["E12-D"]["cells"]["%s_%s" % (cell, arm)]
            rows.append("%s & %s & %.1f & %.1f & %.2f & %.3f & %.2f & %.3f \\\\" % (label if j == 0 else "", an, c["k"], c["perplexity"], c["I_class"], c["phi_c"], c["B"], c["game"]))
    rows += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(path, "tab_e12.tex"), "w").write("\n".join(rows) + "\n")


def word_exact(name):
    """exact I(M; class) in bits over the clean states at every stored snapshot (codes_dyn.npz) and at the end (codes.npy); {step: bits}, the end under 'final'"""
    ix = np.arange(6 * 8 * 9 * 3 * 4)
    cls = ix // 864
    def info(codes):
        m = np.unique(codes.astype(np.int64), return_inverse=True)[1]
        return entropy(m) + entropy(cls) - entropy(m, cls)
    z = np.load(os.path.join(HERE, "runs_synth", name, "codes_dyn.npz"))
    out = {int(k[1:]): info(z[k]) for k in z.files}
    out["final"] = info(np.load(os.path.join(HERE, "runs_synth", name, "codes.npy")))
    return out


def more(out):
    """(4): final probe bits per factor; class bits of the Sender and of the word at the recorded steps; the prototype start's use of symbols.  The word's values are exact over the clean
    states (corrected 2026-11-28: a first version used the trainer's shuffle-corrected estimate on its evaluation sample)."""
    factors = ("shape", "colour", "pos", "scale", "bg")
    lines = ["final Sender probe bits per factor (means over 5 seeds; maxima: class 2.585, colour 3, position 3.170, size 1.585, background 2)",
             "  %-7s %s" % ("cell", " ".join("%7s" % f for f in ("class", "colour", "pos", "size", "bg")))]
    out["probes"], out["snapshots"], out["proto_start"] = {}, {}, {}
    for cell in ("d4c", "d4x", "e60"):
        for arm in ("B", "R", "I", "P3"):
            runs = [L.rec(HERE, "syn12_%s_%s_s%d" % (cell, arm, s)) for s in SEEDS]
            probe = {f: float(np.mean([r["sender"][f]["bits"] for r in runs])) for f in factors}
            out["probes"]["%s_%s" % (cell, arm)] = probe
            lines.append("  %-7s %s" % ("%s_%s" % (cell, arm), " ".join("%7.2f" % probe[f] for f in factors)))
            steps = [d["step"] for d in runs[0]["dynamics"]]
            assert all([d["step"] for d in r["dynamics"]] == steps for r in runs)
            words = [word_exact("syn12_%s_%s_s%d" % (cell, arm, s_)) for s_ in SEEDS]
            keys = steps[:-1] + ["final"]                                      # the last record of dynamics is the end of training
            assert all(set(w) == set(keys) for w in words)
            out["snapshots"]["%s_%s" % (cell, arm)] = {"step": steps,
                "backbone": [float(np.mean([r["dynamics"][i]["sender"]["shape"] for r in runs])) for i in range(len(steps))],
                "word": [float(np.mean([w[k] for w in words])) for k in keys]}
    lines.append("class bits at the recorded steps (means): Sender backbone / word")
    for arm in ("R", "P3"):
        excess = []
        for s_ in SEEDS:
            w = word_exact("syn12_d4c_%s_s%d" % (arm, s_))
            excess.append(max(v for k, v in w.items() if k != "final") - w["final"])
        out.setdefault("word_earlier_excess", {})["d4c_%s" % arm] = excess
        lines.append("  d4c_%s: largest excess of an earlier snapshot's word class bits over the final ones, any seed: %.3f (mean curve: %.3f)" % (
            arm, max(excess), max(out["snapshots"]["d4c_%s" % arm]["word"][:-1]) - out["snapshots"]["d4c_%s" % arm]["word"][-1]))
    for key in ("d4c_R", "d4c_P3", "d4x_R"):
        t = out["snapshots"][key]
        lines.append("  %-7s %s" % (key, "  ".join("%d:%.2f/%.2f" % (a, b, c) for a, b, c in zip(t["step"], t["backbone"], t["word"]))))
    lines.append("prototype start (arm I): symbols used on the training-mode probe before -> after setting the head; in training steps 1-100 and 101-200 (recipe in brackets); ranges over 5 seeds")
    for cell in ("d4c", "d4x", "e60"):
        runs = [L.rec(HERE, "syn12_%s_I_s%d" % (cell, s)) for s in SEEDS]
        base = [L.rec(HERE, "syn12_%s_B_s%d" % (cell, s)) for s in SEEDS]
        row = {"probe_before": [r["proto"]["used_before"] for r in runs], "probe_after": [r["proto"]["used_after"] for r in runs],
               "I_1_100": [r["util_trace"][0]["used"] for r in runs], "I_101_200": [r["util_trace"][1]["used"] for r in runs],
               "B_1_100": [r["util_trace"][0]["used"] for r in base], "B_101_200": [r["util_trace"][1]["used"] for r in base]}
        out["proto_start"][cell] = row
        rng = lambda x: "%d-%d" % (min(x), max(x))
        lines.append("  %s: probe %s -> %s; steps 1-100 %s (%s); steps 101-200 %s (%s)" % (cell, rng(row["probe_before"]), rng(row["probe_after"]), rng(row["I_1_100"]), rng(row["B_1_100"]),
                                                                                  rng(row["I_101_200"]), rng(row["B_101_200"])))
    return lines


if __name__ == "__main__":
    main()

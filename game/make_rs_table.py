"""Table and derived numbers of block RS for the paper (descriptive: the five rules were applied by rs_gate.py and are not recomputed here).

    python make_rs_table.py [--root DIR]       (from game/; standard library only)

Reads runs_core/rs_verdict.json (written by rs_gate.py) and writes
  report/paper/tab_rs.tex          the table of Appendix C: per run, symbols in use at the end, births, effective vocabulary, game accuracy, InfoNCE bound, Sender probe, the mean normalised Adam step of the
                                   Sender head's rows of the symbols that the parent did not / did use (epochs 50-59) and the median over the unused symbols of log10 of their mean probability
  runs_core/rs_table_numbers.txt   the derived numbers that the text quotes (contrasts of the probe between the restart and the original schedule, ranges of the columns)
audit/recompute_rs_table.py recomputes every number of the table from the raw per-run files without importing this file or the gate.
"""
import argparse
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ARMS = (("A1", "0.01", "original"), ("A2", "0.01", "restart"), ("A3", "0.3", "original"), ("A4", "0.3", "restart"))
SEEDS = (0, 1)


def num(x, fmt):
    return "--" if x is None else (fmt % x)


def neg(x, fmt):
    """a number with a typeset minus sign"""
    s = fmt % abs(x)
    return "$-$" + s if x < 0 else s


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=HERE)
    args = p.parse_args()
    v = json.load(open(os.path.join(args.root, "runs_core", "rs_verdict.json")))
    R = v["RS-D"]["runs"]
    rows = [r"\begin{tabular}{llrrrrrrrrrr}", r"\toprule",
            r"weight & schedule & seed & symbols & births & $e^{H}$ & acc. & InfoNCE & probe & \multicolumn{2}{c}{Adam step} & $\log_{10}p$ \\",
            r" & & & in use & & & & (bit) & (\%) & unused & used & unused \\", r"\midrule"]
    for s in SEEDS:
        rows.append(r"parent, epoch 50 & & %d & %s & -- & -- & -- & -- & -- & -- & -- & -- \\" % (s, num(R["parent_s%d" % s]["used"], "%.0f")))
    rows.append(r"\midrule")
    for a, w, sch in ARMS:
        for s in SEEDS:
            r = R["%s_s%d" % (a, s)]
            lead = "%s & %s" % (w, sch) if s == SEEDS[0] else " & "
            rows.append("%s & %d & %s & %s & %s & %s & %s & %s & %s & %s & %s \\\\" % (
                lead, s, num(r["used"], "%.0f"), num(r["births"], "%d"), num(r["exp_H"], "%.1f"), num(r["acc"], "%.3f"), num(r.get("nce_bits_end"), "%.2f"), num(r["probe"], "%.2f"),
                num(r.get("adam_unused_first10"), "%.4f"), num(r.get("adam_used_first10"), "%.3f"), neg(r["logp_unused_median_end"], "%.1f") if r.get("logp_unused_median_end") is not None else "--"))
    rows += [r"\bottomrule", r"\end{tabular}"]
    paper = os.path.join(args.root, "..", "report", "paper")
    if os.path.isdir(paper):
        open(os.path.join(paper, "tab_rs.tex"), "w").write("\n".join(rows) + "\n")

    arm_runs = {k: r for k, r in R.items() if not k.startswith("parent")}
    probe = lambda a, s: R["%s_s%d" % (a, s)]["probe"]
    up = [probe("A2", s) - probe("A1", s) for s in SEEDS] + [probe("A4", s) - probe("A3", s) for s in SEEDS]
    col = lambda key: [r[key] for r in arm_runs.values() if r.get(key) is not None]
    out = ["Derived numbers of block RS (from runs_core/rs_verdict.json; descriptive, two seeds, no interval)", "",
           "probe(restart) - probe(original), points: A2-A1 seed 0 %.2f, seed 1 %.2f; A4-A3 seed 0 %.2f, seed 1 %.2f; smallest %.2f, largest %.2f (every contrast is positive: %s)" % (
               up[0], up[1], up[2], up[3], min(up), max(up), all(u > 0 for u in up)),
           "symbols in use at the end: parent seed 0 %.0f, seed 1 %.0f; every arm has the number of its parent: %s" % (
               R["parent_s0"]["used"], R["parent_s1"]["used"], all(R["%s_s%d" % (a, s)]["used"] == R["parent_s%d" % s]["used"] for a, _, _ in ARMS for s in SEEDS)),
           "births and deaths over the eight arms: largest births %d, largest deaths %d" % (max(col("births")), max(col("deaths"))),
           "game accuracy over the eight arms: %.3f to %.3f; effective vocabulary %.1f to %.1f; InfoNCE bound %.2f to %.2f bit; Sender probe %.2f to %.2f %%" % (
               min(col("acc")), max(col("acc")), min(col("exp_H")), max(col("exp_H")), min(col("nce_bits_end")), max(col("nce_bits_end")), min(col("probe")), max(col("probe"))),
           "mean normalised Adam step of the rows of the unused symbols, epochs 50-59: %.4f to %.4f; of the used symbols: %.3f to %.3f" % (
               min(col("adam_unused_first10")), max(col("adam_unused_first10")), min(col("adam_used_first10")), max(col("adam_used_first10"))),
           "mean gradient norm of the unused rows, epochs 50-59: %.2e to %.2e" % (min(col("grad_unused_first10")), max(col("grad_unused_first10"))),
           "median over the unused symbols of log10 of their mean probability at the end: %.2f to %.2f" % (min(col("logp_unused_median_end")), max(col("logp_unused_median_end")))]
    open(os.path.join(args.root, "runs_core", "rs_table_numbers.txt"), "w").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()

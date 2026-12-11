"""Calibration of the probabilities that I wrote down before each block (audit/priors.csv) against the outcomes of the gates.   python audit/calibration.py   ->  audit/calibration.txt

Only rules whose outcome is SUPPORTED or REFUTED enter (VOID, INCOMPLETE and DESCRIPTIVE rules, and rules of blocks not yet judged, are listed as such).  Brier score = mean (prior - outcome)^2 with outcome 1 for SUPPORTED; reference:
0.25 for a prior of 0.5 on every rule, and the Brier score of always stating the observed base rate.  A reliability table groups the priors into bins.  The number of rules is small and the rules of one block are not
independent, so this describes my calibration; it is not a test of it.
"""
import csv
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CORE = os.path.join(HERE, "..", "game", "runs_core")


def main():
    rows = list(csv.DictReader(open(os.path.join(HERE, "priors.csv"))))
    used, pending = [], []
    cache = {}
    for r in rows:
        f = r["verdict_file"]
        if f not in cache:
            try:
                cache[f] = json.load(open(os.path.join(CORE, f)))
            except (OSError, ValueError):
                cache[f] = None
        v = cache[f]
        st = None if v is None else (v.get(r["rule"]) or {}).get("status")
        if st in ("SUPPORTED", "REFUTED"):
            used.append((r["block"], r["rule"], float(r["prior"]), 1.0 if st == "SUPPORTED" else 0.0))
        else:
            pending.append((r["block"], r["rule"], st or "block not judged"))
    lines = ["CALIBRATION OF MY PRE-REGISTERED PROBABILITIES (priors.csv against the gates' verdicts)", ""]
    if used:
        p = np.array([u[2] for u in used])
        y = np.array([u[3] for u in used])
        lines.append("rules used: %d (supported %d, refuted %d); mean prior %.3f; observed share supported %.3f" % (len(used), int(y.sum()), int(len(y) - y.sum()), p.mean(), y.mean()))
        lines.append("Brier score %.3f (0.250 for a prior of 0.5 on every rule; %.3f for always stating the observed share)" % (np.mean((p - y) ** 2), np.mean((y.mean() - y) ** 2)))
        lines.append("")
        lines.append("reliability (bin of prior: number of rules, mean prior, share supported)")
        for lo, hi in ((0, 0.5), (0.5, 0.7), (0.7, 0.85), (0.85, 1.01)):
            m = (p >= lo) & (p < hi)
            if m.any():
                lines.append("  %.2f-%.2f: %2d rules, mean prior %.2f, supported %.2f" % (lo, min(hi, 1.0), int(m.sum()), p[m].mean(), y[m].mean()))
        lines.append("")
        for b, rule, pr, out in used:
            lines.append("  %-3s %-5s prior %.2f -> %s" % (b, rule, pr, "SUPPORTED" if out else "REFUTED"))
    else:
        lines.append("no judged rule with a recorded prior yet")
    lines += ["", "not used: " + ", ".join("%s %s (%s)" % t for t in pending)]
    out = os.path.join(HERE, "calibration.txt")
    open(out, "w").write("\n".join(lines) + "\n")
    print("\n".join(lines[:8]))


if __name__ == "__main__":
    main()

"""Track record of the pre-registered rules: every rule of every gate that has been applied, with its mechanical verdict.   python audit/rule_ledger.py

Reads game/runs_core/*verdict*.json (each gate writes {RULE: {"status": ...}, ...}); the rules of block R, whose two rules were judged in the notes before gates were written as files, are listed by hand
(marked 'notes').  Writes audit/rule_ledger.csv and audit/rule_ledger_summary.txt.  Nothing is computed from the runs again: the ledger only reads what the gates wrote.
Statuses are counted as written (rules that the gate itself declared void are marked VOID): SUPPORTED, REFUTED, PARTIAL, UNRESOLVED, CAPACITY-LIKE, MATCHED (a pre-condition), SUPPLEMENTARY and DESCRIPTIVE (no prediction), INCOMPLETE (runs missing).
"""
import csv
import glob
import json
import os
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
CORE = os.path.join(HERE, "..", "game", "runs_core")
BLOCK_OF = {"gate_verdict": "first gate (HA, HB)", "exchange_verdict": "E (eta and the crop)", "sens_verdict": "S (intervention on the views)", "tag_verdict": "F (planted tag)",
            "ladder_verdict": "L (ladder from SimCLR)", "bp_verdict": "B (frozen-backbone attributes)", "bc_verdict": "BC (capacity dependence)", "het_verdict": "X (heterogeneous parties)",
            "tag2_verdict": "T (tag replication)", "mq_verdict": "MQ (matched quality)", "synth_verdict": "E1 (synthetic world)", "synth2_verdict": "E2 (visibility, second world)",
            "tag3_verdict": "T9 (clean tag against colour)", "simclr_verdict": "H (SimCLR 7 bits)", "interaction_verdict": "G (five-seed table)", "ladder2_verdict": "L2 (factorial ladder)",
            "f1_verdict": "F1 (quantised SimCLR profile)", "dose_verdict": "DR (dose-response on CIFAR)", "opt_verdict": "OPT (optimisation diagnostics)", "bc5_verdict": "BC5 (five seeds of BC)",
            "synth3_verdict": "E3 (shared class factor, duration)", "synth4_verdict": "E4 (exchange rate colour information vs background visibility)", "synth5_verdict": "E5 (class factor positive control)",
            "k100_verdict": "K100 (CIFAR-100 interaction)", "f2_verdict": "F2 (temperature-matched SimCLR profile)", "synth6_verdict": "E6 (interaction in a world with a takeable class factor)",
            "synth7_verdict": "E7 (what sets the capacity edge)", "synth8_verdict": "E8 (guided initialisation: accessibility as a cause)", "synth8b_verdict": "E8b (readability dose-response)", "synth9_verdict": "E9 (curriculum reversal and resets)", "synth9b_verdict": "E9b (curriculum with a restarted learning rate)", "cu_verdict": "CU (augmentation curriculum on CIFAR-10)", "synth7b_verdict": "E7b (E7 on extended grids)", "synth10_verdict": "E10 (revival of unused symbols)", "synth10b_verdict": "E10b (the competitors-first ceiling of the word)", "synth11_verdict": "E11 (the price of readability)", "synth12_verdict": "E12 (how the codebook is filled)", "synth13_verdict": "E13 (g with a hard-to-read competitor)", "synth14_verdict": "E14 (two fillings: the backbone against the word)", "cub_verdict": "CUb (CU with the learning rate restarted)", "cb_verdict": "CB (codebook use and the CIFAR interaction)", "lg_verdict": "LG (longitudinal: code stability and what a switch rewrites)", "tv_verdict": "TV (tie-breaking and the vocabulary)", "xt_verdict": "XT (cross-time play)", "bt_verdict": "BT (timing of the usage-balance weight)", "bw_verdict": "BW (window of a late balance push)", "xu_verdict": "XU (cross-time play under filled codebooks)", "bm_verdict": "BM (probability of the unused symbols at the push epoch)", "rs_verdict": "RS (learning-rate restart under the strong balance weight)"}
# rules that the gate itself declared void because a prerequisite rule failed (tag_verdict.json: "F1 refuted: the word did not take the shared tag, so F2-F7 are void")
VOID = {"tag_verdict": ("F2", "F3", "F4", "F5", "F6", "F7")}
MANUAL = [("R (relaxed checkpoints)", "R1", "REFUTED", "notes: the conjunction failed on perm6 (-3.1 against -5)"), ("R (relaxed checkpoints)", "R2", "SUPPORTED", "notes")]


def main():
    rows = []
    for path in sorted(glob.glob(os.path.join(CORE, "*verdict*.json"))):
        stem = os.path.basename(path)[:-5]
        try:
            d = json.load(open(path))
        except Exception:
            continue
        for k, v in d.items():
            if isinstance(v, dict) and "status" in v:
                status = "VOID (prerequisite refuted)" if k in VOID.get(stem, ()) else v["status"]
                rows.append((BLOCK_OF.get(stem, stem), k, status, os.path.basename(path)))
    rows += [(b, r, s, n) for b, r, s, n in MANUAL]
    with open(os.path.join(HERE, "rule_ledger.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["block", "rule", "status", "source"])
        w.writerows(rows)
    per = {}
    for b, r, s, _ in rows:
        per.setdefault(b, Counter())[s] += 1
    allc = Counter(s for _, _, s, _ in rows)
    out = ["Pre-registered rules that have been applied (read from the gates' verdict files)", ""]
    for b in per:
        out.append("%-34s %s" % (b, ", ".join("%d %s" % (n, s.lower()) for s, n in per[b].most_common())))
    out += ["", "TOTAL %d rules: %s" % (len(rows), ", ".join("%d %s" % (n, s.lower()) for s, n in allc.most_common()))]
    pred = [(b, r, s) for b, r, s, _ in rows if s in ("SUPPORTED", "REFUTED", "PARTIAL")]
    sup = sum(s == "SUPPORTED" for _, _, s in pred)
    out.append("Of the %d rules that made a prediction (supported, refuted or partial), %d were supported (%.0f%%), %d refuted, %d partial." % (len(pred), sup, 100.0 * sup / max(1, len(pred)), sum(s == "REFUTED" for _, _, s in pred), sum(s == "PARTIAL" for _, _, s in pred)))
    open(os.path.join(HERE, "rule_ledger_summary.txt"), "w").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()

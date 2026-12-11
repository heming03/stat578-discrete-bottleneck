"""INDEPENDENT RECOMPUTATION of the numbers of the table of block RS (Appendix C, tab:rs) and of the derived numbers that the text quotes from it.

    python audit/recompute_rs_table.py        (from the repository root; numpy only, to read the .npy files)

It reads the raw per-run files (game/runs/rs_V128_full_E50_*/: codes_e50.npy of the parents, codes_e100.npy, metrics.csv, readouts.json, rslog.csv) and does NOT import rs_gate.py, cb_gate.py, make_rs_table.py or any other
module of game/.  Per run it recomputes the symbols in use, births and deaths (set differences of the saved symbol arrays), the effective vocabulary, the game accuracy, the Sender's linear probe, the mean normalised Adam step
and the mean gradient norm of the unused rows over epochs 50-59, the last InfoNCE bound and the last median log10 probability of the unused symbols; compares each with game/runs_core/rs_verdict.json (what rs_gate.py wrote
and what the table prints) and prints OK or MISMATCH; it also checks that every derived number quoted in the text (game/runs_core/rs_table_numbers.txt) is the recomputed one, and re-derives the five rules RS0-RS4 from
the raw files.  Exit status 1 if anything differs.
"""
import csv
import json
import math
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = os.path.join(ROOT, "game", "runs")
CORE = os.path.join(ROOT, "game", "runs_core")
SEEDS = (0, 1)
ARMS = ("A1", "A2", "A3", "A4")
bad = 0


def name(a, s):
    return "rs_V128_full_E50_%s_s%d" % (a, s)


def symbols(run, epoch):
    return set(int(x) for x in np.load(os.path.join(RUNS, run, "codes_e%d.npy" % epoch), allow_pickle=False).tolist())


def last_metric(run, key):
    rows = [r for r in csv.DictReader(open(os.path.join(RUNS, run, "metrics.csv"))) if r.get(key) not in (None, "")]
    assert int(rows[-1]["epoch"]) == 99, run
    return float(rows[-1][key])


def raw(a, s):
    run = name(a, s)
    parent = symbols("rs_V128_full_E50_parent_s%d" % s, 50)
    end = symbols(run, 100)
    log = list(csv.DictReader(open(os.path.join(RUNS, run, "rslog.csv"))))
    first = [r for r in log if 50 <= int(r["epoch"]) <= 59]
    ev = [r for r in log if r["nce_bits"] != ""]
    mean = lambda key: sum(float(r[key]) for r in first) / len(first)
    return {"used": last_metric(run, "used"), "births": len(end - parent), "deaths": len(parent - end), "exp_H": last_metric(run, "exp_H"), "acc": last_metric(run, "test_acc"),
            "probe": 100.0 * json.load(open(os.path.join(RUNS, run, "readouts.json")))["sender"]["linear"]["acc"],
            "adam_unused_first10": mean("adam_unused"), "adam_used_first10": mean("adam_used"), "grad_unused_first10": mean("grad_unused"), "disp_unused_first10": mean("disp_unused"),
            "nce_bits_end": float(ev[-1]["nce_bits"]), "logp_unused_median_end": float(ev[-1]["logp_unused_median"]), "n_first": len(first), "end_set_size": len(end)}


def check(what, got, want, tol=1e-9):
    global bad
    ok = (got == want) if isinstance(got, (int, str)) and isinstance(want, (int, str)) else abs(got - want) <= tol * max(1.0, abs(want))
    bad += 0 if ok else 1
    print("%-9s %-62s recomputed %14.8g  stored %14.8g" % ("OK" if ok else "MISMATCH", what, got, want))


def main():
    stored = json.load(open(os.path.join(CORE, "rs_verdict.json")))
    R = stored["RS-D"]["runs"]
    mine = {}
    for s in SEEDS:
        p = symbols("rs_V128_full_E50_parent_s%d" % s, 50)
        check("parent seed %d: symbols in use at epoch 50" % s, len(p), R["parent_s%d" % s]["used"])
        for a in ARMS:
            r = raw(a, s)
            mine[(a, s)] = r
            assert r["n_first"] == 10, "epochs 50-59 are not all in rslog.csv of %s" % name(a, s)
            for key in ("used", "births", "deaths", "exp_H", "acc", "probe", "adam_unused_first10", "adam_used_first10", "grad_unused_first10", "disp_unused_first10", "nce_bits_end", "logp_unused_median_end"):
                check("%s seed %d: %s" % (a, s, key), r[key], R["%s_s%d" % (a, s)][key])
            # the count in metrics.csv at epoch 99 and the set saved at the end must agree
            check("%s seed %d: symbols in the saved end set = used" % (a, s), float(r["end_set_size"]), r["used"])
    # the five rules, re-derived from the raw numbers
    b = lambda a: [mine[(a, s)]["births"] for s in SEEDS]
    rs0 = all(x <= 3 for x in b("A1") + b("A3"))
    rs1 = all(mine[("A4", s)]["births"] - mine[("A3", s)]["births"] >= 10 for s in SEEDS)
    rs2 = all(x <= 3 for x in b("A2"))
    rs3 = all(x >= 20 for x in b("A4"))
    rs4 = all(abs(mine[("A4", s)]["probe"] - mine[("A3", s)]["probe"]) <= 2.0 for s in SEEDS)
    for k, val in (("RS0", rs0), ("RS1", rs1), ("RS2", rs2), ("RS3", rs3), ("RS4", rs4)):
        check("rule %s re-derived (1 = supported)" % k, float(val), 1.0 if stored[k]["status"] == "SUPPORTED" else 0.0, 0)
    # the derived numbers of the text
    text = open(os.path.join(CORE, "rs_table_numbers.txt")).read()
    up = [mine[("A2", s)]["probe"] - mine[("A1", s)]["probe"] for s in SEEDS] + [mine[("A4", s)]["probe"] - mine[("A3", s)]["probe"] for s in SEEDS]
    col = lambda key: [mine[k][key] for k in mine]
    wanted = ["%.2f" % x for x in up] + ["%.2f" % min(up), "%.2f" % max(up),
              "%.3f to %.3f" % (min(col("acc")), max(col("acc"))), "%.1f to %.1f" % (min(col("exp_H")), max(col("exp_H"))), "%.2f to %.2f bit" % (min(col("nce_bits_end")), max(col("nce_bits_end"))),
              "%.2f to %.2f %%" % (min(col("probe")), max(col("probe"))), "%.4f to %.4f" % (min(col("adam_unused_first10")), max(col("adam_unused_first10"))),
              "%.3f to %.3f" % (min(col("adam_used_first10")), max(col("adam_used_first10"))), "%.2e to %.2e" % (min(col("grad_unused_first10")), max(col("grad_unused_first10"))),
              "%.2f to %.2f" % (min(col("logp_unused_median_end")), max(col("logp_unused_median_end")))]
    global bad
    for w in wanted:
        ok = w in text
        bad += 0 if ok else 1
        print("%-9s derived number '%s' is in runs_core/rs_table_numbers.txt" % ("OK" if ok else "MISMATCH", w))
    print("")
    print("every number of the RS table and its derived numbers agree with the stored ones" if bad == 0 else "%d MISMATCH(ES)" % bad)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())

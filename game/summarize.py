"""One-screen summary of a set of runs.   python summarize.py runs_pilot

For every run directory: seconds per epoch, the last evaluated game row of metrics.csv, and the readouts
(sender / receiver backbone, symbols) from readouts.json.
"""
import csv
import glob
import json
import os
import sys


def last_eval_row(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    done = [r for r in rows if r["test_acc"] != ""]
    secs = [float(r["sec"]) for r in rows]
    return (done[-1] if done else None), (sum(secs) / len(secs) if secs else float("nan")), len(rows)


def main(root):
    for run in sorted(glob.glob(os.path.join(root, "*"))):
        name = os.path.basename(run)
        print("=== %s" % name)
        metrics = os.path.join(run, "metrics.csv")
        if os.path.exists(metrics):
            row, sec, n = last_eval_row(metrics)
            print("  %d epochs, %.1f s/epoch" % (n, sec))
            if row:
                game = "  game: test_acc=%.3f  rank_s=%.1f rank_r=%.1f" % (
                    float(row["test_acc"]), float(row["rank_s"]), float(row["rank_r"]))
                if row["A_V"]:
                    game += "  A_V=%.3f A_phat=%.3f eta=%.2f exp_H=%.1f used=%s" % (
                        float(row["A_V"]), float(row["A_phat"]), float(row["eta"]), float(row["exp_H"]), row["used"])
                    if row.get("H_pol"):
                        game += "  H_pol=%.2f" % float(row["H_pol"])
                print(game)
        path = os.path.join(run, "readouts.json")
        if not os.path.exists(path):
            continue
        with open(path) as f:
            rec = json.load(f)
        for who in ("sender", "receiver"):
            r = rec[who]
            print("  %-8s linear %5.2f  mlp %5.2f  knn %5.2f  knn_std %5.2f  | erank %5.1f  color_r2 %.3f"
                  "  | nats lin %.3f mlp %.3f" % (who, 100 * r["linear"]["acc"], 100 * r["mlp"]["acc"],
                                                  100 * r["knn"], 100 * r["knn_std"], r["eff_rank"],
                                                  r["color_r2"], r["linear"]["nats"], r["mlp"]["nats"]))
        if "symbol" in rec:
            s = rec["symbol"]
            print("  symbols  lookup acc %5.2f  nats %.3f (cap %.3f)  exp_H %.1f  used %d%s"
                  % (100 * s["lookup_acc"], s["nats"], s["cap_nats"], s["exp_H"], s["used"],
                     "  ami %.3f" % s["ami"] if "ami" in s else ""))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "runs_pilot")

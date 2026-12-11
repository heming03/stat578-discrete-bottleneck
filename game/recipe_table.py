"""LaTeX table of the V = 2048 recipe search (report Section 5.1).   python recipe_table.py > table_recipes.tex

One row per recipe: the last evaluated epoch of its metrics.csv.  'train' is the accuracy of the channel used in
training (for the relaxed recipe that is the soft vector), 'test' is the accuracy with hard symbols; the gap between
them is what a relaxed channel leaks.  Runs that were stopped early show the epoch they reached.
"""
import csv
import os

ROWS = [
    ("Gumbel noise, hard forward, $\\tau=5$", "runs_pilot/V2048_s0"),
    ("argmax forward, $\\tau=1$", "runs_tune/argmax_tau1"),
    ("argmax, balance 0.1, whole network", "runs_tune/argmax_tau1_bal0.1"),
    ("argmax, balance 0.01, whole network", "runs_tune/argmax_tau1_bal0.01"),
    ("argmax, balance 0.1, biases only", "runs_tune2/argmax_balbias0.1"),
    ("argmax, balance 1, biases only", "runs_tune2/argmax_balbias1"),
    ("Gumbel noise, balance 1, biases only", "runs_tune2/sample_balbias1"),
    ("relaxed Gumbel-Softmax, $\\tau=5$ (leaky)", "runs_tune/relaxed_tau5"),
]


def last_row(run):
    path = os.path.join(run, "metrics.csv")
    if not os.path.exists(path):
        return None
    with open(path, newline="") as f:
        done = [r for r in csv.DictReader(f) if r["test_acc"] != ""]
    return done[-1] if done else None


def main():
    print("\\begin{tabular}{lrrrrrr}\\toprule")
    print("recipe ($V=2048$) & epochs & used & eff.\\ vocab. & train acc. & test acc. & $A(\\hat p,N)$ \\\\\\midrule")
    for label, run in ROWS:
        r = last_row(run)
        if r is None:
            print("%s & \\multicolumn{6}{c}{(not available)} \\\\" % label)
            continue
        print("%s & %d & %s & %.0f & %.1f\\%% & %.1f\\%% & %.1f\\%% \\\\" % (
            label, int(r["epoch"]) + 1, r["used"], float(r["exp_H"]), 100 * float(r["train_acc"]),
            100 * float(r["test_acc"]), 100 * float(r["A_phat"])))
    print("\\bottomrule\\end{tabular}")


if __name__ == "__main__":
    main()

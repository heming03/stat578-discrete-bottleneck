"""report/paper/tab_xu.tex: the arm means of block XU (descriptive part of the gate's verdict).   python xu_table.py     (reads runs_core/xu_verdict.json; no number is typed in)"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROWS = (("EP_full", "early pulse, full"), ("EP_crop", "early pulse, crop"), ("LP_full", "late pulse, full"), ("LP_crop", "late pulse, crop"), ("FF", "recipe, full"), ("CC", "recipe, crop"), ("B03", "0.3 throughout, full"))


def main():
    arms = json.load(open(os.path.join(HERE, "runs_core", "xu_verdict.json")))["XU-D"]["arms"]
    fmt = lambda x: ("$-$%.2f" % -x) if x < -0.005 else "%.2f" % abs(x) if abs(x) < 0.005 else "%.2f" % x
    rows = [r"\begin{tabular}{lrrrrr}", r"\toprule", r" & game & \multicolumn{3}{c}{epoch 25 $\to$ end} & $50\to$ end \\", r"balance weight & accuracy (\%) & as spoken & translated & strangers & as spoken \\", r"\midrule"]
    for key, label in ROWS:
        a = arms[key]
        rows.append("%s & %.1f & %s & %s & %s & %s \\\\" % (label, 100 * a["W"], fmt(a["kappa_25"]), fmt(a["kappa_T_25"]), fmt(a["floor_25"]), fmt(a["kappa_50"])))
    rows += [r"\bottomrule", r"\end{tabular}"]
    path = os.path.join(HERE, "..", "report", "paper", "tab_xu.tex")
    open(path, "w").write("\n".join(rows) + "\n")
    print("wrote", os.path.relpath(path, HERE))


if __name__ == "__main__":
    main()

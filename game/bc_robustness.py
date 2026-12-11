"""Robustness of the block BC result (exploratory; the pre-registered verdict of bc_gate.py is not touched).   python bc_robustness.py [--root DIR] > runs_core/bc_robustness_report.txt

The extended protocol asks for more than a nine-attribute rank correlation: absolute effects, rank changes, intervals, grouping of related attributes, sensitivity to the metric, and the denominator
of the saturation share.  Everything is computed from the stored backbone-probe files (runs_core/<run>/backbone_probes.json) and the model-free shared-bit change (view_shared_info.json).

  rho        Spearman between the model-free change of shared bits (crop-only minus full) and the change of the backbone's probe bits (seed means), over the nine attributes.
  seed bootstrap  resample the seeds of the full cell and of the crop-only cell with replacement (2,000 draws), recompute rho and the saturation share: percentile intervals.  With two seeds in a cell the
                  bootstrap can only reproduce the observed seed pairs: those intervals are wide and discrete and are reported as such.
  leave-one-out   rho after dropping each attribute in turn (minimum and maximum, and which attribute moves it most): is the result carried by one attribute (saturation)?
  groups     the nine attributes are correlated pixel statistics.  Colour group = mean_r, mean_g, mean_b, brightness, contrast, saturation; layout group = edges, top_minus_bottom, left_minus_right.
             Mean change of probe bits per group (not nine independent replications), and colour minus layout.
  metrics    rho recomputed with Pearson and with the change of probe ACCURACY instead of bits (a different, bounded scale), and with bits normalised by log2 5 (all nine attributes have five
             equal-frequency bins, so the entropy of every target is log2 5 and the normalisation leaves every rank unchanged: stated, not computed).
  permutation  two-sided p-value of rho against random re-pairings of the nine attributes (20,000 draws): a benchmark that treats the attributes as exchangeable, which they are not (the colour attributes are strongly
               correlated), so the p-values are optimistic and the group means below are the units to quote.
  denominator  the saturation share is saturation's positive change divided by the sum of the positive changes: the sum (in bits) is reported, and a share is flagged unstable when it is below 1 bit.
"""
import argparse
import json
import math
import os

import numpy as np

from bc_gate import ATTRS, CHANNELS, CHANNELS5, bits
from exchange_analysis import jload, spearman

HERE = os.path.dirname(os.path.abspath(__file__))
COLOUR = ["mean_r", "mean_g", "mean_b", "brightness", "contrast", "saturation"]
LAYOUT = ["edges", "top_minus_bottom", "left_minus_right"]
N_BOOT = 2000


def pearson(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def sat_share(d):
    pos = np.maximum(d, 0)
    return float(pos[ATTRS.index("saturation")] / pos.sum()) if pos.sum() > 0 else float("nan")


def stats(full, crop, dS):
    """full, crop: lists of per-seed attribute vectors."""
    d = np.mean(crop, axis=0) - np.mean(full, axis=0)
    return d, spearman(dS, d), sat_share(d)


def interval(x):
    x = np.asarray([v for v in x if not math.isnan(v)])
    return (float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))) if len(x) else (float("nan"), float("nan"))


def analyse(root, channels=None):
    sv = jload(os.path.join(root, "runs_core", "view_shared_info.json"))
    dS = np.array([sv["policies"]["crop"][a]["shared_bits"] - sv["policies"]["full"][a]["shared_bits"] for a in ATTRS])
    rng = np.random.default_rng(0)
    out = {"dS": dict(zip(ATTRS, dS.tolist())), "channels": {}}
    for lab, (fp, cp, nf, nc) in (CHANNELS if channels is None else channels).items():
        f, c = bits(root, fp, nf), bits(root, cp, nc)
        if len(f) < nf or len(c) < nc:
            out["channels"][lab] = {"status": "INCOMPLETE"}
            continue
        d, rho, share = stats(f, c, dS)
        boot_rho, boot_sh = [], []
        for _ in range(N_BOOT):
            fi = [f[i] for i in rng.integers(0, len(f), len(f))]
            ci = [c[i] for i in rng.integers(0, len(c), len(c))]
            _, r, sh = stats(fi, ci, dS)
            boot_rho.append(r)
            boot_sh.append(sh)
        loo = {}
        for k, a in enumerate(ATTRS):
            keep = [i for i in range(len(ATTRS)) if i != k]
            loo[a] = spearman(dS[keep], d[keep])
        worst = min(loo, key=lambda a: loo[a])
        acc_f = [np.array([jload(os.path.join(root, "runs_core", "%s_s%d" % (fp, s), "backbone_probes.json"))["attr"][a]["acc"] for a in ATTRS]) for s in range(nf)]
        acc_c = [np.array([jload(os.path.join(root, "runs_core", "%s_s%d" % (cp, s), "backbone_probes.json"))["attr"][a]["acc"] for a in ATTRS]) for s in range(nc)]
        dacc = np.mean(acc_c, axis=0) - np.mean(acc_f, axis=0)
        pos = np.maximum(d, 0)
        perm = [spearman(dS, d[rng.permutation(len(d))]) for _ in range(20000)]
        p_two = float(np.mean([abs(q) >= abs(rho) - 1e-12 for q in perm]))
        out["channels"][lab] = {
            "n_full": len(f), "n_crop": len(c), "delta_bits": dict(zip(ATTRS, d.tolist())), "rho": rho, "rho_seed_bootstrap_95": interval(boot_rho), "rho_permutation_p_two_sided": p_two,
            "rho_leave_one_out": {"min": min(loo.values()), "max": max(loo.values()), "most_influential_dropped": worst, "values": loo},
            "rho_pearson": pearson(dS, d), "rho_accuracy_change": spearman(dS, dacc),
            "saturation_share": share, "saturation_share_bootstrap_95": interval(boot_sh), "sum_positive_change_bits": float(pos.sum()), "share_stable": bool(pos.sum() >= 1.0),
            "group_mean_change": {"colour": float(np.mean([d[ATTRS.index(a)] for a in COLOUR])), "layout": float(np.mean([d[ATTRS.index(a)] for a in LAYOUT]))},
            "group_colour_minus_layout": float(np.mean([d[ATTRS.index(a)] for a in COLOUR]) - np.mean([d[ATTRS.index(a)] for a in LAYOUT])),
            "colour_group_all_positive": bool(all(d[ATTRS.index(a)] > 0 for a in COLOUR)),
        }
    return out


def report(o):
    L = ["BLOCK BC ROBUSTNESS (exploratory; the pre-registered verdict is unchanged)", ""]
    L.append("%-11s %-5s %-6s %-23s %-14s %-7s %-26s %-8s %-12s %-19s %s" % ("channel", "n f/c", "rho", "seed-bootstrap 95%", "Pearson / acc", "perm. p", "leave-one-out [min, max]", "most infl.", "sat. share", "share 95%", "sum of positive change (bits)"))
    for lab, x in o["channels"].items():
        if x.get("status") == "INCOMPLETE":
            L.append("%-11s INCOMPLETE" % lab)
            continue
        loo = x["rho_leave_one_out"]
        L.append("%-11s %d/%d   %+.2f  [%+.2f, %+.2f]            %+.2f / %+.2f   %.3f   [%+.2f, %+.2f]                 %-8s %.2f         [%.2f, %.2f]        %.2f%s" % (
            lab, x["n_full"], x["n_crop"], x["rho"], x["rho_seed_bootstrap_95"][0], x["rho_seed_bootstrap_95"][1], x["rho_pearson"], x["rho_accuracy_change"], x["rho_permutation_p_two_sided"], loo["min"], loo["max"],
            loo["most_influential_dropped"][:8], x["saturation_share"], x["saturation_share_bootstrap_95"][0], x["saturation_share_bootstrap_95"][1], x["sum_positive_change_bits"], "" if x["share_stable"] else "  (below 1 bit: unstable)"))
    L.append("")
    L.append("group means of the change of probe bits (colour group of six, layout group of three): " + "  ".join("%s colour %+.2f layout %+.2f" % (lab, x["group_mean_change"]["colour"], x["group_mean_change"]["layout"]) for lab, x in o["channels"].items() if "group_mean_change" in x))
    L.append("colour group all positive: " + ", ".join("%s %s" % (lab, x["colour_group_all_positive"]) for lab, x in o["channels"].items() if "group_mean_change" in x))
    L.append("")
    L.append("Reading: see report/REPORT_NOTES.md (BC robustness). The nine attributes are correlated pixel statistics; the group means are the units of replication to quote, the rank correlation a summary.")
    return "\n".join(L)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=HERE)
    p.add_argument("--five", action="store_true", help="five seeds in every cell (after block G; the cells of bc_gate.CHANNELS5); writes bc_robustness5.json instead of bc_robustness.json")
    args = p.parse_args()
    o = analyse(args.root, CHANNELS5 if args.five else None)
    core = os.path.join(args.root, "runs_core")
    if os.path.isdir(core):
        json.dump(o, open(os.path.join(core, "bc_robustness5.json" if args.five else "bc_robustness.json"), "w"), indent=1, default=float)
    print(report(o))


if __name__ == "__main__":
    main()

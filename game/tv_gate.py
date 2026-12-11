"""Block TV of the pre-registration (report/REPORT_NOTES.md, "Pre-registration, block TV"), applied mechanically.      python tv_gate.py [--root DIR] > runs_core/tv_report.txt     # also writes runs_core/tv_verdict.json

Part T asks whether the hard code's change from one epoch to the next in block LG is a flipping between the two leading symbols of nearly tied images.  Inputs: runs_core/stability/tv_ties.npz (tv_export.py)
and lg_codes.npz (the audit's reference codes).  For a pair of epochs, "changed" are the clean test images whose top symbol differs.
  T0   in every LG run and at each of the epochs 25, 26, 50 and final, the top symbol recomputed by tv_export equals the audit's reference code on >= 99% of the images.  A failure voids T1-T4.
  T1   in every arm of LG, the mean over its runs of the median gap between the two largest logits after epoch 25 is <= 0.01.
  T2   arms FFr and CCr, epochs 25 -> 26: among changed images, the share whose new top symbol is the old second symbol, averaged over the arm's runs, is >= 0.5, in both arms.
  T3   arms FFr and CCr, 25 -> 26: (share of images with the same unordered pair of two leading symbols) - (share with the same top symbol), paired per run: mean >= +0.15 with the lower end of the
       95% t interval above 0, in both arms.
  T4   arms FFr and CCr, 25 -> 26: per run, the share changing among the quarter of images with the largest gaps after epoch 25, divided by the share among the quarter with the smallest gaps; the arm's
       mean of this ratio is <= 0.8, in both arms.
Part V asks whether the vocabulary in use stops gaining symbols early outside block LG.
  V1   in each of the four hard V = 128 runs of block OPT (200 epochs; codes of the audit), no symbol used after epoch 50, 100 or at the end was unused after epoch 20.
  V2   over the 35 synthetic runs at the recipe's weight with stored snapshots (the base arms of E12, E13 and E14): the end uses no symbol unused at step 1,000 in >= 90% of runs, and the new symbols,
       summed over runs, are <= 2% of the symbols used at the end, summed over runs.
Descriptive: T-D per LG arm and pair (25-26, 50-51, 99-final): gap quartiles, logit spread, change rate, runner-up share among changed, same-pair and same-top shares, change rate by gap quartile, soft
agreement of the softmax distributions and their self-agreement.  V-D: per OPT run the symbols used at each epoch, new and lost against epoch 20; per synthetic run new and lost against steps 100, 300,
1000 and 2500; the same for the revival and balance-weight arms of E12-E14 (described only: they are built to bring symbols back).
A rule with a missing input is INCOMPLETE; the gate refuses to overwrite a complete verdict file with an all-INCOMPLETE one.
"""
import argparse
import json
import os

import numpy as np

import synthx_lib as L

HERE = os.path.dirname(os.path.abspath(__file__))
LG_ARMS = {"FFr": range(5, 10), "CCr": range(5, 10), "FCr": range(5, 10), "CFr": range(5, 10), "FF": range(3), "CC": range(3), "full_b0.3": range(3)}
T0_EPOCHS = ("25", "26", "50", "final")
PAIRS = (("25", "26"), ("50", "51"), ("99", "final"))
MAIN_ARMS = ("FFr", "CCr")
AGREE, GAP_MAX, RUNNER, MARGIN, RATIO, NEW_RUNS, NEW_SHARE = 0.99, 0.01, 0.5, 0.15, 0.8, 0.9, 0.02
OPT_RUNS = ("opt_V128_full_s0", "opt_V128_full_s1", "opt_V128_crop_s0", "opt_V128_crop_s1")
SYN_BASE = (["syn12_%s_B_s%d" % (c, s) for c in ("d4c", "d4x", "e60") for s in range(110, 115)] + ["syn13_cs_V%d_B_s%d" % (v, s) for v in (48, 96) for s in range(120, 125)]
            + ["syn14_d4c_T%d_B_s%d" % (t, s) for t in (6, 12) for s in range(130, 135)])
SYN_FILLED = (["syn12_%s_%s_s%d" % (c, a, s) for c in ("d4c", "d4x", "e60") for a in ("R", "P3") for s in range(110, 115)] + ["syn13_cs_V%d_R_s%d" % (v, s) for v in (48, 96) for s in range(120, 125)]
              + ["syn14_d4c_T%d_%s_s%d" % (t, a, s) for t in (6, 12) for a in ("R", "P3") for s in range(130, 135)])
RULES = ["T0", "T1", "T2", "T3", "T4", "V1", "V2"]


def lg_run(arm, s):
    return "lg_V128_%s_s%d" % (arm, s)


def npz(root, *parts):
    p = os.path.join(root, *parts)
    return np.load(p, allow_pickle=False) if os.path.exists(p) else None


def pair_ids(z, run, e):
    a, b = z["%s:%s:top1" % (run, e)].astype(np.int64), z["%s:%s:top2" % (run, e)].astype(np.int64)
    return np.minimum(a, b) * 1000 + np.maximum(a, b)


def tie_stats(z, run, ea, eb):
    t1a, t2a, t1b = (z["%s:%s:%s" % (run, e, k)] for e, k in ((ea, "top1"), (ea, "top2"), (eb, "top1")))
    gap = z["%s:%s:gap" % (run, ea)]
    change = t1a != t1b
    order = np.argsort(gap, kind="stable")
    q = len(gap) // 4
    by_quarter = [float(change[order[i * q:(i + 1) * q]].mean()) for i in range(4)]
    lo, hi = by_quarter[0], by_quarter[3]
    same_pair = float((pair_ids(z, run, ea) == pair_ids(z, run, eb)).mean())
    key = "%s:%s-%s:" % (run, ea, eb)
    return {"change": float(change.mean()), "runner_up_share": float((t1b[change] == t2a[change]).mean()) if change.any() else float("nan"), "same_top": float(1 - change.mean()), "same_pair": same_pair,
            "change_by_gap_quarter": by_quarter, "ratio_top_bottom": float(hi / lo) if lo > 0 else (1.0 if hi == 0 else float("inf")),
            "gap_quartiles": [float(v) for v in np.percentile(gap, (25, 50, 75))], "spread": float(z["%s:%s:spread" % (run, ea)].mean()),
            "soft": float(z[key + "soft"].mean()), "self_a": float(z[key + "self_a"].mean()), "self_b": float(z[key + "self_b"].mean())}


def part_t(root, v):
    z, ref = npz(root, "runs_core", "stability", "tv_ties.npz"), npz(root, "runs_core", "stability", "lg_codes.npz")
    runs = [lg_run(a, s) for a, ss in LG_ARMS.items() for s in ss]
    if z is None or ref is None or any("%s:%s:top1" % (r, e) not in z.files for r in runs for e in T0_EPOCHS + ("51", "99")) or any("%s:%s" % (r, e) not in ref.files for r in runs for e in T0_EPOCHS):
        for k in ("T0", "T1", "T2", "T3", "T4"):
            v[k] = L.inc("the exports of part T are missing or incomplete")
        return None
    agree = {"%s:%s" % (r, e): float((z["%s:%s:top1" % (r, e)] == ref["%s:%s" % (r, e)]).mean()) for r in runs for e in T0_EPOCHS}
    v["T0"] = {"status": "SUPPORTED" if min(agree.values()) >= AGREE else "REFUTED", "min_agreement": min(agree.values()), "cells": len(agree)}
    stats = {a: {"%s-%s" % p: [tie_stats(z, lg_run(a, s), *p) for s in ss] for p in PAIRS} for a, ss in LG_ARMS.items()}
    if v["T0"]["status"] != "SUPPORTED":
        for k in ("T1", "T2", "T3", "T4"):
            v[k] = {"status": "VOID", "why": "T0 failed: the recomputed symbols do not match the audit's"}
        return stats
    medians = {a: float(np.mean([np.median(z["%s:25:gap" % lg_run(a, s)].astype(np.float64)) for s in ss])) for a, ss in LG_ARMS.items()}
    v["T1"] = {"status": "SUPPORTED" if max(medians.values()) <= GAP_MAX else "REFUTED", "arm_mean_median_gap": medians}
    run = {a: stats[a]["25-26"] for a in MAIN_ARMS}
    ru = {a: float(np.mean([x["runner_up_share"] for x in run[a]])) for a in MAIN_ARMS}
    v["T2"] = {"status": "SUPPORTED" if all(m >= RUNNER for m in ru.values()) else "REFUTED", "runner_up_share": ru, "threshold": RUNNER}
    t3 = {a: L.rule_ge([x["same_pair"] - x["same_top"] for x in run[a]], MARGIN, "%s pair minus top" % a) for a in MAIN_ARMS}
    v["T3"] = {"status": "SUPPORTED" if all(t3[a]["status"] == "SUPPORTED" for a in MAIN_ARMS) else "REFUTED", "arms": {a: {k: t3[a][k] for k in ("mean", "ci95")} for a in MAIN_ARMS}, "threshold": MARGIN}
    ra = {a: float(np.mean([x["ratio_top_bottom"] for x in run[a]])) for a in MAIN_ARMS}
    v["T4"] = {"status": "SUPPORTED" if all(m <= RATIO for m in ra.values()) else "REFUTED", "ratio_top_bottom": ra, "threshold": RATIO}
    return stats


def used_set(codes):
    return set(np.unique(codes).tolist())


def synth_sets(root, name):
    d = os.path.join(root, "runs_synth", name)
    dyn, end = npz(root, "runs_synth", name, "codes_dyn.npz"), os.path.join(d, "codes.npy")
    if dyn is None or not os.path.exists(end):
        return None
    out = {int(k[1:]): used_set(dyn[k]) for k in dyn.files}
    out["end"] = used_set(np.load(end))
    return out


def new_lost(sets, step):
    return {"new": len(sets["end"] - sets[step]), "lost": len(sets[step] - sets["end"]), "used_then": len(sets[step]), "used_end": len(sets["end"])}


def part_v(root, v):
    opt = npz(root, "runs_core", "stability", "tv_opt_codes.npz")
    desc = {"opt": {}, "synth_base": {}, "synth_filled": {}}
    if opt is None or any("%s:%s" % (r, e) not in opt.files for r in OPT_RUNS for e in ("20", "50", "100", "final")):
        v["V1"] = L.inc("the OPT codes are missing")
    else:
        news = {}
        for r in OPT_RUNS:
            s = {e: used_set(opt["%s:%s" % (r, e)]) for e in ("20", "50", "100", "final")}
            news[r] = len((s["50"] | s["100"] | s["final"]) - s["20"])
            desc["opt"][r] = {"used": {e: len(s[e]) for e in s}, "new_after_20": news[r], "lost_20_to_end": len(s["20"] - s["final"])}
        v["V1"] = {"status": "SUPPORTED" if max(news.values()) == 0 else "REFUTED", "new_after_epoch_20": news}
    base = {n: synth_sets(root, n) for n in SYN_BASE}
    if any(x is None for x in base.values()):
        v["V2"] = L.inc("%d synthetic base runs are missing" % sum(x is None for x in base.values()))
    else:
        new = {n: new_lost(base[n], 1000)["new"] for n in SYN_BASE}
        none_new = sum(1 for n in SYN_BASE if new[n] == 0)
        share = sum(new.values()) / float(sum(len(base[n]["end"]) for n in SYN_BASE))
        v["V2"] = {"status": "SUPPORTED" if (none_new >= NEW_RUNS * len(SYN_BASE) and share <= NEW_SHARE) else "REFUTED", "runs": len(SYN_BASE), "runs_without_new": none_new, "new_share": share}
    for key, names in (("synth_base", SYN_BASE), ("synth_filled", SYN_FILLED)):
        for n in names:
            s = synth_sets(root, n)
            if s is not None:
                desc[key][n] = {str(st): new_lost(s, st) for st in (100, 300, 1000, 2500) if st in s}
    return desc


def decide(root):
    v = {}
    stats = part_t(root, v)
    vdesc = part_v(root, v)
    v["TV-D"] = {"status": "DESCRIPTIVE", "ties": stats, "vocabulary": vdesc}
    v["may_claim"], v["never_claim"] = claims(v), ["that the loss's gradient (proportional to a symbol's probability) is why symbols stay out of use: this block does not test it",
                                                   "anything beyond CIFAR-10 with one word of V = 128 under the recipe (part T, V1) or beyond these synthetic worlds (V2)",
                                                   "that the protocol is stable at the level of the pair of leading symbols unless T2 and T3 are both supported"]
    return v


def claims(v):
    st = {k: v[k]["status"] for k in RULES}
    out = []
    if st["T1"] == "SUPPORTED":
        out.append("in every arm of block LG the two leading symbols of a typical image are nearly tied (median gap at most 0.01)")
    elif st["T1"] == "REFUTED":
        out.append("the near ties seen in earlier runs do not hold for every arm of block LG")
    if st["T2"] == st["T3"] == "SUPPORTED":
        out.append("much of the epoch-to-epoch change of the hard code is a switch between the two leading symbols: the leading pair is more stable than the winner (LG1-LG3 stand as statements about the hard code, not as a reorganisation of the protocol)")
    elif st["T2"] == st["T3"] == "REFUTED":
        out.append("the changes are not confined to switches between the two leading symbols: the near ties do not account for the epoch-to-epoch change")
    elif st["T2"] in ("SUPPORTED", "REFUTED") and st["T3"] in ("SUPPORTED", "REFUTED"):
        out.append("mixed evidence on whether the epoch-to-epoch change is tie-breaking: both numbers are reported and no summary is claimed")
    if st["T4"] == "SUPPORTED":
        out.append("the changes concentrate on the nearly tied images")
    elif st["T4"] == "REFUTED":
        out.append("the changes do not concentrate on the most nearly tied images (as measured by gap quarters)")
    if st["V1"] == "SUPPORTED" and st["V2"] == "SUPPORTED":
        out.append("under the recipe's weight the vocabulary in use stops gaining symbols early, in 200-epoch CIFAR-10 runs and in the synthetic worlds (a description across runs)")
    elif st["V1"] == "SUPPORTED":
        out.append("the 200-epoch CIFAR-10 runs gain no symbol after epoch 20; the synthetic worlds do not meet the registered bar")
    elif st["V2"] == "SUPPORTED":
        out.append("the synthetic base runs meet the registered bar; the 200-epoch CIFAR-10 runs gain symbols after epoch 20")
    elif st["V1"] == st["V2"] == "REFUTED":
        out.append("outside block LG the vocabulary does gain symbols: the observation stays a post hoc one about LG")
    return out


def rules():
    return list(RULES)


def report(v):
    out = ["BLOCK TV OF THE PRE-REGISTRATION (is the epoch-to-epoch change tie-breaking, and does the vocabulary stop gaining symbols early?), applied mechanically", ""]
    for k in RULES:
        out.append("%s: %s  %s" % (k, v[k]["status"], L.short(v[k])))
    d = v["TV-D"]
    if d.get("ties"):
        out += ["", "T-D (means over runs; gap = difference of the two largest logits at the first epoch of the pair; spread = std of the 128 logits)",
                "  %-10s %-8s %9s %9s %9s %7s %7s %8s %9s %8s | change by gap quarter (smallest..largest) | soft  self" % ("arm", "pair", "gap q25", "gap q50", "gap q75", "spread", "change", "runnerup", "same pair", "same top")]
        for arm, per in d["ties"].items():
            for pair, rows in per.items():
                m = lambda k: float(np.mean([r[k] for r in rows]))
                q = [float(np.mean([r["gap_quartiles"][i] for r in rows])) for i in range(3)]
                c = [float(np.mean([r["change_by_gap_quarter"][i] for r in rows])) for i in range(4)]
                out.append("  %-10s %-8s %9.2g %9.2g %9.2g %7.2f %7.3f %8.3f %9.3f %8.3f | %s | %.3f %.3f" % (
                    arm, pair, q[0], q[1], q[2], m("spread"), m("change"), m("runner_up_share"), m("same_pair"), m("same_top"), " ".join("%.3f" % x for x in c), m("soft"), 0.5 * (m("self_a") + m("self_b"))))
    vd = d.get("vocabulary") or {}
    if vd.get("opt"):
        out += ["", "V-D OPT (symbols used after epochs 20, 50, 100, end; new after 20; lost 20 -> end)"]
        for r, x in vd["opt"].items():
            out.append("  %-18s %s  new %d  lost %d" % (r, " ".join(str(x["used"][e]) for e in ("20", "50", "100", "final")), x["new_after_20"], x["lost_20_to_end"]))
    for key, title in (("synth_base", "V-D synthetic base arms: runs with a new symbol, and total new / lost symbols, from step t to the end"),
                       ("synth_filled", "V-D synthetic revival and balance arms (described only)")):
        if vd.get(key):
            out += ["", title]
            for t in ("100", "300", "1000", "2500"):
                rows = [x[t] for x in vd[key].values() if t in x]
                if rows:
                    out.append("  from step %-5s runs %3d  with new %3d  new total %4d  lost total %4d  used at end (total) %5d" % (
                        t, len(rows), sum(r["new"] > 0 for r in rows), sum(r["new"] for r in rows), sum(r["lost"] for r in rows), sum(r["used_end"] for r in rows)))
    out += ["", "May claim: " + ("; ".join(v["may_claim"]) if v["may_claim"] else "nothing beyond the descriptive table"), "Never claim: " + "; ".join(v["never_claim"])]
    return "\n".join(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=HERE)
    args = p.parse_args()
    v = decide(args.root)
    L.write_verdict(args.root, "tv_verdict.json", v, rules())
    print(report(v))


if __name__ == "__main__":
    main()

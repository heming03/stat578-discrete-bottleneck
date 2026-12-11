"""Block ST summary (EXPLORATORY; the analysis plan is in report/REPORT_NOTES.md).  Written 2026-11-28 before any stability number was read (only the pipeline checks had been looked at).

    python posthoc_st_summary.py [--root DIR] > runs_core/st_summary.txt         # also runs_core/st_summary.json

Reads runs_core/stability/<run>.json and floors_<name>.json.  A  pipeline checks.  B  the OPT arms (two seeds, 200 epochs) at the initial model and epochs 20, 50, 100 and 200: the code (usage, entropy,
class information, agreement across augmented views), the representation, and every checkpoint against the final one (partition: ARI, variation of information, matched and literal agreement, the Receiver's
decoding; features: linear CKA, 10-neighbour overlap, k-means at the code's granularity with its retest ARI).  C  the plan's reading: progress of each measure towards the final checkpoint, normalised (i) from
the between-seed floor of the arm to its ceiling (1; 0 bit for VI; the retest ARI for k-means) and (ii) from the initial model's value to the ceiling; the probe from the initial model's probe to the final one
(undefined if they differ by less than 3 points).  'code first' at an epoch only if the code's progress (ARI) exceeds that of every defined representation measure (CKA, neighbours, k-means, probe) under
both normalisations on the two-seed means; 'representation first' only if it is below all of them under both; else 'depends on the measure'; whether each seed alone says the same is printed.  D  the final
checkpoints of every arm (probe from the registered readouts.json): code statistics, excess class and attribute information of the code, agreement across views, the Receiver, the game on the fixed views, and
the between-seed floors.  E  per symbol: how concentrated the code's class information is.
"""
import argparse
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SEEDS5 = range(5)
OPT_ARMS = ["opt_V128_full", "opt_V128_crop", "opt_V128relaxed_full", "opt_cont_full", "opt_cont_crop"]
EPOCHS = ["0", "20", "50", "100", "final"]
FINAL_ARMS = [("main_full", "V128", SEEDS5), ("main_crop", "crop_V128", SEEDS5), ("cb_V128_full_b0.1", None, SEEDS5), ("cb_V128_full_b0.3", None, SEEDS5), ("cb_V128_crop_b0.1", None, SEEDS5),
              ("cb_V128_crop_b0.3", None, SEEDS5), ("cu_V128_FC", None, SEEDS5), ("cu_V128_CF", None, SEEDS5), ("cub_V128_FFr", None, SEEDS5), ("cub_V128_CCr", None, SEEDS5),
              ("cub_V128_FCr", None, SEEDS5), ("cub_V128_CFr", None, SEEDS5)]
ATTRS = ["mean_r", "mean_g", "mean_b", "saturation", "brightness", "contrast", "edges", "top_minus_bottom", "left_minus_right"]
COLOUR = ["mean_r", "mean_g", "mean_b", "saturation"]


def jload(p):
    return json.load(open(p))


def own_policy(arm):
    """the training augmentation of an arm's final epochs (crop arms and curricula that end on crop-and-flip are judged on the crop views)"""
    if arm.endswith("_crop") or "_crop_" in arm or arm in ("cu_V128_FC", "cub_V128_CCr", "cub_V128_FCr"):
        return "crop"
    return "full"


def res(root, run):
    return jload(os.path.join(root, "runs_core", "stability", run + ".json"))


def floors(root, name):
    return jload(os.path.join(root, "runs_core", "stability", "floors_%s.json" % name))["pairs"]


def get(d, *keys):
    for k in keys:
        if d is None or k not in d:
            return None
        d = d[k]
    return d


def mean(v):
    v = [x for x in v if x is not None]
    return None if not v else float(np.mean(v))


def fmt(x, p="%.3f"):
    return "-" if x is None else p % x


def pipeline(root, out):
    print("A. Pipeline checks (final checkpoint: game accuracy within .005 of metrics.csv, probe within .3 points of readouts.json)")
    # the runs of block ST only (later blocks write into the same folder)
    names = sorted(set(r for a_, p_, s_ in FINAL_ARMS for r in final_runs(a_, p_, s_)) | set("%s_s%d" % (a_, s_) for a_ in OPT_ARMS for s_ in (0, 1)))
    bad, n, mp, mg = [], 0, 0.0, 0.0
    for run in names:
        r = res(root, run)
        ch = r.get("pipeline_checks") or {}
        n += 1
        mg = max([mg] + [abs(v) for k, v in ch.items() if k.startswith("game")])
        mp = max([mp] + [abs(v) for k, v in ch.items() if k.startswith("probe")])
        if r.get("pipeline_ok") is not True:
            rd = jload(os.path.join(root, "runs", run, "readouts.json"))
            bad.append((run, {k: round(v, 4) for k, v in ch.items()}, r["per_checkpoint"]["final"]["probe"]["wd"], rd["sender"]["linear"]["wd"]))
    print("  runs %d; max |game - metrics| %.5f; max |probe - readouts| %.3f points; failing runs: %d" % (n, mg, mp, len(bad)))
    for run, ch, wd_a, wd_r in bad:
        print("  FAILED %s %s (weight decay chosen: audit %g, readouts %g); its audit probe is not used" % (run, ch, wd_a, wd_r))
    out["pipeline"] = {"runs": n, "max_game": mg, "max_probe_points": mp, "failed": [b[0] for b in bad]}


def opt_rows(root, arm):
    runs = ["%s_s%d" % (arm, s) for s in (0, 1)]
    return runs, [res(root, r) for r in runs]


def opt_value(R, t, which, key, sub=None):
    vals = []
    for r in R:
        if which == "ck":
            d = r["per_checkpoint"][t]
        else:
            if t == r["reference"]:
                return None
            d = r["to_reference"][t]
        vals.append(get(d, key) if sub is None else get(d, key, sub))
    return vals


def section_b(root, out):
    print("\nB. OPT arms (seeds 0 and 1; 'final' = epoch 200): means over the two seeds")
    out["opt"] = {}
    for arm in OPT_ARMS:
        runs, R = opt_rows(root, arm)
        pol = own_policy(arm)
        disc = R[0]["per_checkpoint"]["final"].get("used") is not None
        print("\n  %s (own views: %s)" % (arm, pol))
        print("    epoch  used  H(M)  2^H   I_class  view_ref view_ari | probe  erank  totvar  game_clean game_own")
        tab = {}
        for t in EPOCHS:
            row = {
                "used": mean(opt_value(R, t, "ck", "used")), "H": mean(opt_value(R, t, "ck", "entropy_bits")), "eff": mean(opt_value(R, t, "ck", "effective_vocabulary")),
                "I_class": mean(opt_value(R, t, "ck", "excess_mi_bits", "class")),
                "view_ref": mean([get(r["per_checkpoint"][t], "augmentation", pol, "agree_with_reference") for r in R]),
                "view_ari": mean([get(r["per_checkpoint"][t], "augmentation", pol, "view_ari") for r in R]),
                "probe": mean([100 * r["per_checkpoint"][t]["probe"]["linear_acc"] for r in R]), "erank": mean(opt_value(R, t, "ck", "effective_rank")),
                "totvar": mean(opt_value(R, t, "ck", "total_variance")), "game_clean": mean([r["per_checkpoint"][t]["game_acc"]["clean"] for r in R]),
                "game_own": mean([r["per_checkpoint"][t]["game_acc"][pol] for r in R]),
            }
            tab[t] = row
            print("    %-5s %5s %5s %5s %7s  %7s %7s | %5s %6s %7s  %9s %8s" % (t, fmt(row["used"], "%.0f"), fmt(row["H"], "%.2f"), fmt(row["eff"], "%.1f"), fmt(row["I_class"]), fmt(row["view_ref"]),
                  fmt(row["view_ari"]), fmt(row["probe"], "%.2f"), fmt(row["erank"], "%.1f"), fmt(row["totvar"], "%.3g"), fmt(row["game_clean"]), fmt(row["game_own"])))
        print("    against the final checkpoint:  epoch   ARI  VI(bit) matched literal recvARI |  CKA   kNN  kmARI (retest)")
        for t in EPOCHS[:-1]:
            cmpv = {k: mean(opt_value(R, t, "ref", k)) for k in ("ari", "vi_bits", "matched_agreement", "literal_agreement", "receiver_ari", "receiver_literal", "cka", "knn10_overlap", "kmeans_ari", "kmeans_retest_ari")}
            tab[t].update(cmpv)
            print("    %31s %5s %7s %7s %7s %7s | %5s %5s %5s (%s)" % (t, fmt(cmpv["ari"]), fmt(cmpv["vi_bits"], "%.2f"), fmt(cmpv["matched_agreement"]), fmt(cmpv["literal_agreement"]),
                  fmt(cmpv["receiver_ari"]), fmt(cmpv["cka"]), fmt(cmpv["knn10_overlap"]), fmt(cmpv["kmeans_ari"]), fmt(cmpv["kmeans_retest_ari"])))
        fl = floors(root, arm)
        flo = {k: mean([p.get(k) for p in fl]) for k in ("ari", "vi_bits", "matched_agreement", "literal_agreement", "receiver_ari", "cka", "knn10_overlap", "kmeans_ari", "kmeans_retest_ari")}
        print("    between-seed floor (final vs final):    %5s %7s %7s %7s %7s | %5s %5s %5s (%s)" % (fmt(flo["ari"]), fmt(flo["vi_bits"], "%.2f"), fmt(flo["matched_agreement"]), fmt(flo["literal_agreement"]),
              fmt(flo["receiver_ari"]), fmt(flo["cka"]), fmt(flo["knn10_overlap"]), fmt(flo["kmeans_ari"]), fmt(flo["kmeans_retest_ari"])))
        out["opt"][arm] = {"table": tab, "floor": flo, "discrete": disc}


def progress(x, base, ceil):
    if x is None or base is None or ceil is None or abs(ceil - base) < 1e-9:
        return None
    return (x - base) / (ceil - base)


def per_arm_progress(R, flo, t, seed=None):
    """progress of every measure at checkpoint t; seed None = two-seed means"""
    Rs = R if seed is None else [R[seed]]

    def tr(k):
        return mean([r["to_reference"][t].get(k) for r in Rs])

    def t0(k):
        return mean([r["to_reference"]["0"].get(k) for r in Rs])

    retest = mean([r["to_reference"][t].get("kmeans_retest_ari") for r in Rs])
    probe_t = mean([100 * r["per_checkpoint"][t]["probe"]["linear_acc"] for r in Rs])
    probe_0 = mean([100 * r["per_checkpoint"]["0"]["probe"]["linear_acc"] for r in Rs])
    probe_T = mean([100 * r["per_checkpoint"]["final"]["probe"]["linear_acc"] for r in Rs])
    probe_p = progress(probe_t, probe_0, probe_T) if abs(probe_T - probe_0) >= 3.0 else None
    out = {}
    for norm in ("floor", "init"):
        base = (lambda k: flo[k]) if norm == "floor" else (lambda k: t0(k))
        code = {"ARI": progress(tr("ari"), base("ari"), 1.0), "matched": progress(tr("matched_agreement"), base("matched_agreement"), 1.0),
                "VI": progress(tr("vi_bits"), base("vi_bits"), 0.0)}
        rep = {"CKA": progress(tr("cka"), base("cka"), 1.0), "kNN": progress(tr("knn10_overlap"), base("knn10_overlap"), 1.0),
               "kmeans": progress(tr("kmeans_ari"), base("kmeans_ari"), retest), "probe": probe_p}
        out[norm] = {"code": code, "rep": rep}
    return out


def verdict_at(pg):
    signs = []
    for norm in ("floor", "init"):
        c = pg[norm]["code"]["ARI"]
        reps = [v for v in pg[norm]["rep"].values() if v is not None]
        if c is None or not reps:
            signs.append("undefined")
        elif all(c > v for v in reps):
            signs.append("code first")
        elif all(c < v for v in reps):
            signs.append("representation first")
        else:
            signs.append("depends")
    return signs[0] if signs[0] == signs[1] and signs[0] != "depends" else "depends on the measure"


def section_c(root, out):
    print("\nC. The plan's reading (discrete OPT arms): progress towards the final checkpoint, normalised from the between-seed floor ('floor') and from the initial model ('init')")
    out["ordering"] = {}
    for arm in OPT_ARMS:
        runs, R = opt_rows(root, arm)
        if R[0]["per_checkpoint"]["final"].get("used") is None:
            continue
        flo = out["opt"][arm]["floor"]
        print("\n  %s" % arm)
        out["ordering"][arm] = {}
        for t in EPOCHS[1:-1]:
            pg = per_arm_progress(R, flo, t)
            v = verdict_at(pg)
            per_seed = [verdict_at(per_arm_progress(R, flo, t, s)) for s in (0, 1)]
            out["ordering"][arm][t] = {"progress": pg, "verdict": v, "per_seed": per_seed}
            for norm in ("floor", "init"):
                print("    epoch %-4s %-5s code ARI %s matched %s VI %s | CKA %s kNN %s kmeans %s probe %s" % ((t, norm) + tuple(fmt(pg[norm]["code"][k], "%.2f") for k in ("ARI", "matched", "VI"))
                      + tuple(fmt(pg[norm]["rep"][k], "%.2f") for k in ("CKA", "kNN", "kmeans", "probe"))))
            print("    -> %s (seed 0 alone: %s; seed 1 alone: %s)" % (v, per_seed[0], per_seed[1]))


def final_runs(arm, prefix, seeds):
    p = prefix if prefix else arm
    return ["%s_s%d" % (p, s) for s in seeds]


def section_d(root, out):
    print("\nD. Final checkpoints, every arm: means over the seeds (probe = registered readouts.json); excess information of the code in bits (plug-in minus shuffled)")
    out["final"] = {}
    arms = [(a, p, s) for a, p, s in FINAL_ARMS] + [(a, None, (0, 1)) for a in OPT_ARMS]
    print("  %-22s n  used   H(M)  I_cls  I_R    I_G    I_B    I_sat  I_bri  I_edge I_tmb  | ref=view(own) view_ari | recv_agree | game clean full crop | probe erank" % "arm")
    for arm, prefix, seeds in arms:
        runs = final_runs(arm, prefix, seeds)
        R = [res(root, r) for r in runs]
        ck = [r["per_checkpoint"]["final"] for r in R]
        pol = own_policy(arm)
        probe = mean([100 * jload(os.path.join(root, "runs", r, "readouts.json"))["sender"]["linear"]["acc"] for r in runs])
        row = {"n": len(runs), "used": mean([c.get("used") for c in ck]), "H": mean([c.get("entropy_bits") for c in ck]),
               "I": {k: mean([get(c, "excess_mi_bits", k) for c in ck]) for k in ["class"] + ATTRS},
               "view_ref": mean([get(c, "augmentation", pol, "agree_with_reference") for c in ck]), "view_ari": mean([get(c, "augmentation", pol, "view_ari") for c in ck]),
               "recv": mean([get(c, "receiver", "agree_in_use") for c in ck]), "game": {k: mean([c["game_acc"][k] for c in ck]) for k in ("clean", "full", "crop")},
               "probe": probe, "erank": mean([c["effective_rank"] for c in ck]), "flip": mean([c.get("memory_format_flip") for c in ck])}
        out["final"][arm] = row
        I = row["I"]
        print("  %-22s %d %5s %6s %6s %6s %6s %6s %6s %6s %6s %6s | %8s %12s | %10s | %6s %5s %5s | %5s %5s" % (
            arm, row["n"], fmt(row["used"], "%.1f"), fmt(row["H"], "%.2f"), fmt(I["class"]), fmt(I["mean_r"]), fmt(I["mean_g"]), fmt(I["mean_b"]), fmt(I["saturation"]), fmt(I["brightness"]),
            fmt(I["edges"]), fmt(I["top_minus_bottom"]), fmt(row["view_ref"]), fmt(row["view_ari"]), fmt(row["recv"]), fmt(row["game"]["clean"]), fmt(row["game"]["full"]), fmt(row["game"]["crop"]),
            fmt(row["probe"], "%.2f"), fmt(row["erank"], "%.1f")))
    print("\n  other attributes (contrast, left_minus_right) and the share of reference images whose symbol flips between the two memory formats")
    for arm, row in out["final"].items():
        if row["used"] is not None:
            print("    %-22s I_contrast %s I_lmr %s  flip %s" % (arm, fmt(row["I"]["contrast"]), fmt(row["I"]["left_minus_right"]), fmt(row["flip"], "%.4f")))
    print("\n  between-seed floors of the final checkpoints (means over the pairs)")
    print("    %-22s pairs  ARI   VI    matched literal recvARI  CKA   kNN  kmARI (retest)" % "arm")
    out["floors"] = {}
    for arm in [a for a, _, _ in FINAL_ARMS] + OPT_ARMS:
        fl = floors(root, arm)
        f = {k: mean([p.get(k) for p in fl]) for k in ("ari", "vi_bits", "matched_agreement", "literal_agreement", "receiver_ari", "cka", "knn10_overlap", "kmeans_ari", "kmeans_retest_ari")}
        out["floors"][arm] = dict(f, pairs=len(fl))
        print("    %-22s %5d %5s %5s %7s %7s %7s %5s %5s %5s (%s)" % (arm, len(fl), fmt(f["ari"]), fmt(f["vi_bits"], "%.2f"), fmt(f["matched_agreement"]), fmt(f["literal_agreement"]),
              fmt(f["receiver_ari"]), fmt(f["cka"]), fmt(f["knn10_overlap"]), fmt(f["kmeans_ari"]), fmt(f["kmeans_retest_ari"])))


def section_e(root, out):
    print("\nE. Per symbol (final checkpoints): the code's class information I(M; class) is the sum of the symbols' contributions p_m KL(P(class|m) || P(class)) (plug-in, not shuffle-corrected)")
    out["per_symbol"] = {}
    arms = [(a, p, s) for a, p, s in FINAL_ARMS]
    for arm, prefix, seeds in arms:
        stats = []
        for r in final_runs(arm, prefix, seeds):
            ps = res(root, r)["per_checkpoint"]["final"]["per_symbol"]
            use = np.array([p["use"] for p in ps])
            pur = np.array([p["purity"] for p in ps])
            con = np.array([p["mi_contrib"] for p in ps])
            k = max(1, int(round(0.1 * len(ps))))
            top = np.sort(con)[::-1]
            stats.append(dict(sum_bits=float(con.sum()), purity_w=float((use * pur).sum()), pure50=float((pur >= 0.5).mean()), top10_share=float(top[:k].sum() / max(con.sum(), 1e-12)),
                              classes_covered=len({p["top_class"] for p in ps if p["purity"] >= 0.3})))
        agg = {k: mean([s[k] for s in stats]) for k in stats[0]}
        out["per_symbol"][arm] = agg
        print("  %-22s plug-in I %.3f bit; use-weighted majority share %.3f; symbols with majority share >= .5: %.2f; share of I from the top 10%% symbols %.2f; classes that lead some symbol with share >= .3: %.1f of 10"
              % (arm, agg["sum_bits"], agg["purity_w"], agg["pure50"], agg["top10_share"], agg["classes_covered"]))


def paired(root, a, b, f):
    """per seed (0-4) f(run of arm a) - f(run of arm b); arms as in FINAL_ARMS names or prefixes; the pairing is by initialisation only"""
    pref = {n: (p if p else n) for n, p, _ in FINAL_ARMS}
    d = np.array([f(res(root, "%s_s%d" % (pref[a], s_))) - f(res(root, "%s_s%d" % (pref[b], s_))) for s_ in SEEDS5], float)
    h = 2.776445105 * d.std(ddof=1) / np.sqrt(len(d))
    return float(d.mean()), float(d.mean() - h), float(d.mean() + h), [float(x) for x in d]


def section_f(root, out):
    """ADDED 2026-11-28 AFTER sections A-E had been read (post hoc)."""
    print("\nF. POST HOC paired contrasts (added after A-E were read): code symbols used, excess information of the code in bits, agreement of own-policy views with the reference symbol; per-seed differences, 95% t")
    ck = lambda r: r["per_checkpoint"]["final"]
    q = {"used": lambda r: ck(r)["used"], "I_class": lambda r: ck(r)["excess_mi_bits"]["class"], "I_saturation": lambda r: ck(r)["excess_mi_bits"]["saturation"],
         "I_mean_b": lambda r: ck(r)["excess_mi_bits"]["mean_b"], "I_brightness": lambda r: ck(r)["excess_mi_bits"]["brightness"]}
    groups = [
        ("codebook filled (w 0.3 - w 0.01), full", "cb_V128_full_b0.3", "main_full"), ("codebook filled (w 0.3 - w 0.01), crop", "cb_V128_crop_b0.3", "main_crop"),
        ("restart, same second half crop, first half full - crop (FCr - CCr)", "cub_V128_FCr", "cub_V128_CCr"), ("restart, same second half full, first half crop - full (CFr - FFr)", "cub_V128_CFr", "cub_V128_FFr"),
        ("restart, same first half full, second half crop - full (FCr - FFr)", "cub_V128_FCr", "cub_V128_FFr"), ("restart, same first half crop, second half full - crop (CFr - CCr)", "cub_V128_CFr", "cub_V128_CCr"),
        ("one cosine, same second half crop, first half full - crop (FC - CC)", "cu_V128_FC", "main_crop"), ("one cosine, same second half full, first half crop - full (CF - FF)", "cu_V128_CF", "main_full"),
        ("one cosine, same first half full, second half crop - full (FC - FF)", "cu_V128_FC", "main_full"), ("one cosine, same first half crop, second half full - crop (CF - CC)", "cu_V128_CF", "main_crop")]
    out["paired"] = {}
    for label, a_, b_ in groups:
        line = []
        out["paired"][label] = {}
        for name, f in q.items():
            m, lo, hi, per = paired(root, a_, b_, f)
            out["paired"][label][name] = {"mean": m, "ci95": [lo, hi], "per_seed": per}
            line.append("%s %+.3f [%+.3f, %+.3f]" % (name, m, lo, hi) if name != "used" else "used %+.1f [%+.1f, %+.1f]" % (m, lo, hi))
        print("  %s\n      %s" % (label, "; ".join(line)))
    print("\n  OPT arms per seed: ARI of the epoch-100 code to the final code (between-seed floor of the arm in brackets)")
    for arm in OPT_ARMS[:3]:
        v = [res(root, "%s_s%d" % (arm, s_))["to_reference"]["100"]["ari"] for s_ in (0, 1)]
        fl = floors(root, arm)[0]["ari"]
        print("    %-22s seed 0 %.3f  seed 1 %.3f  (floor %.3f)" % (arm, v[0], v[1], fl))


def section_f2(root, out):
    """ADDED 2026-11-28 with section F (post hoc): the snapshot pairs (posthoc_st_pairs.py), the attribute information of the code at every snapshot, and the late rise of the perplexity in the 100-epoch runs."""
    print("\n  Pairs of snapshots (hard and relaxed OPT arms, two-seed means; from runs_core/stability/st_pairs.json): code ARI / literal agreement / feature CKA")
    pp = os.path.join(root, "runs_core", "stability", "st_pairs.json")
    pairs = jload(pp) if os.path.exists(pp) else None
    out["pairs"] = {}
    for arm in OPT_ARMS[:3]:
        if pairs is None:
            break
        row = {}
        for key in pairs[arm + "_s0"]:
            row[key] = {k: (pairs[arm + "_s0"][key][k] + pairs[arm + "_s1"][key][k]) / 2 for k in ("ari", "literal", "cka")}
        out["pairs"][arm] = row
        print("    %-22s " % arm + "  ".join("%s %.3f/%.3f/%.3f" % (k, v["ari"], v["literal"], v["cka"]) for k, v in row.items()))
        hard = [v["ari"] for v in row.values()]
        print("    %-22s smallest and largest ARI over the pairs: %.3f %.3f" % ("", min(hard), max(hard)))
    print("\n  OPT arms: excess information of the code (bits) at the snapshots 20 / 50 / 100 / final, two-seed means")
    out["opt_attr"] = {}
    for arm in OPT_ARMS[:3]:
        R = [res(root, "%s_s%d" % (arm, s_)) for s_ in (0, 1)]
        row = {k: [mean([r["per_checkpoint"][t]["excess_mi_bits"][k] for r in R]) for t in EPOCHS[1:]] for k in ["class"] + ATTRS}
        out["opt_attr"][arm] = row
        print("    %-22s " % arm + "  ".join("%s %s" % (k, "/".join("%.3f" % x for x in v)) for k, v in row.items() if k in ("class", "saturation", "mean_b", "brightness")))
    print("\n  100-epoch runs: perplexity of the code (metrics.csv, mean of five seeds) at epochs 80, 90, 95 and 100")
    import csv as _csv
    out["late_perplexity"] = {}
    for pat in ("V128_s%d", "crop_V128_s%d", "cb_V128_full_b0.3_s%d", "cb_V128_crop_b0.3_s%d"):
        vals = []
        for e in (79, 89, 94, 99):
            v = []
            for s_ in SEEDS5:
                rows = {int(x["epoch"]): x for x in _csv.DictReader(open(os.path.join(root, "runs", pat % s_, "metrics.csv"))) if x.get("exp_H")}
                v.append(float(rows[e]["exp_H"]))
            vals.append(float(np.mean(v)))
        out["late_perplexity"][pat[:-3]] = vals
        print("    %-22s %s" % (pat[:-3], "  ".join("%.1f" % x for x in vals)))


def write_tex(out, folder):
    """the two tables of the report appendix, from the numbers computed above (no number typed by hand)"""
    lines = ["% written by game/posthoc_st_summary.py --tex (do not edit by hand)", r"\begin{tabular}{lrrr}\toprule", r"snapshots & full augmentation & crop-and-flip & soft word, full \\\midrule"]
    names = {"20-50": "epochs 20 and 50", "20-100": "20 and 100", "20-final": "20 and 200", "50-100": "50 and 100", "50-final": "50 and 200", "100-final": "100 and 200"}
    for key, lab in names.items():
        lines.append("%s & %.3f & %.3f & %.3f\\\\" % ((lab,) + tuple(out["pairs"][arm][key]["ari"] for arm in OPT_ARMS[:3])))
    lines.append(r"\midrule final codes of the two seeds & %.3f & %.3f & %.3f\\" % tuple(out["opt"][arm]["floor"]["ari"] for arm in OPT_ARMS[:3]))
    lines.append(r"\bottomrule\end{tabular}")
    open(os.path.join(folder, "tab_st_pairs.tex"), "w").write("\n".join(lines) + "\n")
    rows = [("restart, same first half full: second half crop $-$ full", "restart, same first half full, second half crop - full (FCr - FFr)"),
            ("restart, same first half crop: second half full $-$ crop", "restart, same first half crop, second half full - crop (CFr - CCr)"),
            ("restart, same second half crop: first half full $-$ crop", "restart, same second half crop, first half full - crop (FCr - CCr)"),
            ("restart, same second half full: first half crop $-$ full", "restart, same second half full, first half crop - full (CFr - FFr)"),
            ("one cosine, same first half full: second half crop $-$ full", "one cosine, same first half full, second half crop - full (FC - FF)"),
            ("one cosine, same first half crop: second half full $-$ crop", "one cosine, same first half crop, second half full - crop (CF - CC)"),
            ("one cosine, same second half crop: first half full $-$ crop", "one cosine, same second half crop, first half full - crop (FC - CC)"),
            ("one cosine, same second half full: first half crop $-$ full", "one cosine, same second half full, first half crop - full (CF - FF)")]
    lines = ["% written by game/posthoc_st_summary.py --tex (do not edit by hand)", r"\begin{tabular}{lrrr}\toprule", r"contrast (paired seeds) & symbols used & saturation (bit) & class (bit) \\\midrule"]
    for i, (lab, key) in enumerate(rows):
        c = out["paired"][key]
        cell = lambda q, f: (f % c[q]["mean"])
        lines.append("%s & $%s$ & $%s$ & $%s$\\\\" % (lab, cell("used", "%+.1f"), cell("I_saturation", "%+.3f"), cell("I_class", "%+.3f")))
        if i == 3:
            lines.append(r"\midrule")
    lines.append(r"\bottomrule\end{tabular}")
    open(os.path.join(folder, "tab_st_curricula.tex"), "w").write("\n".join(lines) + "\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=HERE)
    p.add_argument("--tex", default=None, help="also write the report tables into this folder")
    args = p.parse_args()
    out = {}
    pipeline(args.root, out)
    section_b(args.root, out)
    section_c(args.root, out)
    section_d(args.root, out)
    section_e(args.root, out)
    section_f(args.root, out)
    section_f2(args.root, out)
    json.dump(out, open(os.path.join(args.root, "runs_core", "st_summary.json"), "w"), indent=1)
    if args.tex:
        write_tex(out, args.tex)


if __name__ == "__main__":
    main()

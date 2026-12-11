"""Block XU of the pre-registration (report/REPORT_NOTES.md, "Pre-registration, block XU"), applied mechanically.      python xu_gate.py [--root DIR] > runs_core/xu_report.txt     # also writes runs_core/xu_verdict.json

Does a filled codebook keep the names of its symbols, and the intelligibility of its early code to the Receiver at the end, better than the recipe's?  Cross-time play as in block XT (xt_gate.py: kappa(a -> b) = the
accuracy of the Sender at snapshot a with the Receiver at snapshot b, above chance, divided by what that Receiver reaches with its own Sender; literal, and translated: each symbol of a replaced by the symbol of the
end code that it most often shares images with).  Inputs: runs_core/stability/xu_raw.npz (xu_export.py: the 20 runs of block BT: symbols after epochs 25, 50 and at the end, the end Receiver) and xt_raw.npz (block
XT's export: the runs FF and CC of the recipe and full_b0.3, weight 0.3 throughout).  Arms: EP / LP (full, crop; five seeds each, block BT), FF, CC, B03 = full_b0.3 (seeds 0-2).
  XU0  pipeline (prerequisite): in every BT run |the end game accuracy recomputed from the export - the accuracy in metrics.csv at the last epoch| <= 0.005.  A failure voids XU1-XU5.
  XU1  the mean kappa(25 -> end) as spoken of EP full is >= that of FF + 0.15.
  XU2  the mean kappa(25 -> end) as spoken of EP crop is >= that of CC + 0.10.
  XU3  the mean kappa(25 -> end) as spoken of LP full is >= that of FF + 0.15.
  XU4  the early pulse reproduces 0.3 throughout: |mean kappa(25 -> end) as spoken of EP full - that of B03| <= 0.10.
  XU5  in EP full, kappa_T(25 -> end) minus the strangers' floor (the translated epoch-25 symbols of the other seeds of the arm, as in rule XT5) has a mean >= 0.05 with the lower end of its 95% t interval above 0.
  XU-D descriptive: every arm's mean kappa and kappa_T from epochs 25 and 50, as spoken and translated, the strangers' floors, and the share of epoch-25 symbols still in use at the end.
A rule with a missing input, or a denominator at or below 0.005, is INCOMPLETE; the gate refuses to overwrite a complete verdict file with an all-INCOMPLETE one.
"""
import argparse
import os

import numpy as np
from scipy.stats import t as student_t

import synthx_lib as L
import xt_gate as X

HERE = os.path.dirname(os.path.abspath(__file__))
SEEDS = range(5)
BT_ARMS = {"EP_full": ("full", "ep"), "EP_crop": ("crop", "ep"), "LP_full": ("full", "lp"), "LP_crop": ("crop", "lp")}
REF_ARMS = {"FF": range(3), "CC": range(3), "B03": range(3)}
REF_NAME = {"FF": "lg_V128_FF_s%d", "CC": "lg_V128_CC_s%d", "B03": "lg_V128_full_b0.3_s%d"}
PIPE_TOL, EP_FULL_GAIN, EP_CROP_GAIN, LP_FULL_GAIN, B03_TOL, KIN_MIN = 0.005, 0.15, 0.10, 0.15, 0.10, 0.05
RULES = ["XU0", "XU1", "XU2", "XU3", "XU4", "XU5"]


def bt_run(arm, s):
    pol, kind = BT_ARMS[arm]
    return "bt_V128_%s_%s_s%d" % (pol, kind, s)


def arm_runs():
    out = {a: [(bt_run(a, s), "bt") for s in SEEDS] for a in BT_ARMS}
    out.update({a: [(REF_NAME[a] % s, "xt") for s in seeds] for a, seeds in REF_ARMS.items()})
    return out


def run_values(z, run):
    """kappa (as spoken) and kappa_T from epochs 25 and 50 to the end, the end game accuracy, and the share of the epoch-25 symbols still in use at the end"""
    perms = z["perms"].astype(np.int64)
    zf, Ef = X.load_listener(z, run, "final")
    c = {e: X.codes(z, run, e) for e in ("25", "50", "final")}
    own = X.hits(Ef[:, c["final"]].T, zf, perms)
    W = X.rate(own)
    out = {"W": W}
    for a in ("25", "50"):
        h = X.hits(Ef[:, c[a]].T, zf, perms)
        out["kappa_%s" % a] = X.kappa(X.rate(h), W)
        out["kappa_T_%s" % a] = X.kappa(X.rate(X.hits(Ef[:, X.translate(c[a], c["final"])[c[a]]].T, zf, perms)), W)
    used25, used_end = set(np.unique(c["25"]).tolist()), set(np.unique(c["final"]).tolist())
    out["share_symbols_kept"] = float(len(used25 & used_end) / len(used25))
    return out


def stranger_floor(z, run, others, W):
    perms = z["perms"].astype(np.int64)
    zf, Ef = X.load_listener(z, run, "final")
    own = X.codes(z, run, "final")
    vals = []
    for other in others:
        theirs = X.codes(z, other, "25")
        words = X.translate(theirs, own)[theirs]
        vals.append(X.kappa(X.rate(X.hits(Ef[:, words].T, zf, perms)), W))
    return float(np.mean(vals))


def needed(runs, kind):
    return ["%s:%s" % (r, k) for r in runs for k in ("codes:25", "codes:50", "codes:final", "z:final", "E:final")] + (["%s:metrics_acc:final" % r for r in runs] if kind == "bt" else [])


def decide(root):
    v = {}
    st = os.path.join(root, "runs_core", "stability")
    paths = {"bt": os.path.join(st, "xu_raw.npz"), "xt": os.path.join(st, "xt_raw.npz")}
    z = {k: (np.load(p, allow_pickle=False) if os.path.exists(p) else None) for k, p in paths.items()}
    arms = arm_runs()
    missing = any(z[k] is None for k in z) or any(n not in z[kind].files for a, rs in arms.items() for r, kind in rs for n in needed([r], kind)) or any("perms" not in z[k].files for k in z if z[k] is not None)
    if missing:
        for k in RULES:
            v[k] = L.inc("an export is missing or incomplete")
        v["XU-D"] = {"status": "DESCRIPTIVE", "arms": {}}
        v["may_claim"], v["never_claim"] = [], never()
        return v
    per = {}
    for a, rs in arms.items():
        for r, kind in rs:
            per[r] = run_values(z[kind], r)
    pipe = max(abs(per[r]["W"] - float(z["bt"]["%s:metrics_acc:final" % r])) for a in BT_ARMS for r, _ in arms[a])
    v["XU0"] = {"status": "SUPPORTED" if pipe <= PIPE_TOL else "REFUTED", "largest_difference": float(pipe), "tolerance": PIPE_TOL}
    for a, rs in arms.items():
        kind = rs[0][1]
        names = [r for r, _ in rs]
        for r in names:
            per[r]["floor_25"] = stranger_floor(z[kind], r, [o for o in names if o != r], per[r]["W"])
    mean = {a: {k: float(np.mean([per[r][k] for r, _ in rs])) for k in ("kappa_25", "kappa_T_25", "kappa_50", "kappa_T_50", "floor_25", "share_symbols_kept", "W")} for a, rs in arms.items()}
    if v["XU0"]["status"] != "SUPPORTED":
        for k in RULES[1:]:
            v[k] = {"status": "VOID", "why": "XU0 failed: the recomputed end game does not reproduce the trainer's"}
    elif not all(np.isfinite(mean[a]["kappa_25"]) for a in mean):
        for k in RULES[1:]:
            v[k] = L.inc("a denominator is at or below %.3f" % X.MIN_DEN)
    else:
        def gain(rule, a, ref, thr):
            d = mean[a]["kappa_25"] - mean[ref]["kappa_25"]
            v[rule] = {"status": "SUPPORTED" if d >= thr else "REFUTED", "difference": float(d), "threshold": thr, "means": {a: mean[a]["kappa_25"], ref: mean[ref]["kappa_25"]}}

        gain("XU1", "EP_full", "FF", EP_FULL_GAIN)
        gain("XU2", "EP_crop", "CC", EP_CROP_GAIN)
        gain("XU3", "LP_full", "FF", LP_FULL_GAIN)
        d = mean["EP_full"]["kappa_25"] - mean["B03"]["kappa_25"]
        v["XU4"] = {"status": "SUPPORTED" if abs(d) <= B03_TOL else "REFUTED", "difference": float(d), "tolerance": B03_TOL, "means": {"EP_full": mean["EP_full"]["kappa_25"], "B03": mean["B03"]["kappa_25"]}}
        diffs = [per[r]["kappa_T_25"] - per[r]["floor_25"] for r, _ in arms["EP_full"]]
        m = float(np.mean(diffs))
        h = float(student_t.ppf(0.975, len(diffs) - 1) * np.std(diffs, ddof=1) / np.sqrt(len(diffs)))
        v["XU5"] = {"status": "SUPPORTED" if (m >= KIN_MIN and m - h > 0) else "REFUTED", "mean": m, "ci95": [m - h, m + h], "per_run": dict(zip([r for r, _ in arms["EP_full"]], diffs)), "threshold": KIN_MIN}
    v["XU-D"] = {"status": "DESCRIPTIVE", "arms": mean, "runs": per}
    v["may_claim"], v["never_claim"] = claims(v), never()
    return v


def never():
    return ["that a Receiver understanding a word means that its meaning did not change", "that the filled codebook, rather than the strong weight that filled it, keeps the names (the pulse also changes the early gradient)",
            "anything beyond CIFAR-10, one word of V = 128, the runs of blocks BT and LG and this clean-image game", "a mechanism"]


def claims(v):
    st = {k: v[k]["status"] for k in RULES}
    out = []
    if st["XU1"] == "SUPPORTED":
        out.append("a codebook filled in the warm-up keeps more of the names of its epoch-25 symbols to the end than the recipe's (full augmentation)")
    elif st["XU1"] == "REFUTED":
        out.append("a codebook filled in the warm-up is not shown to keep more of its epoch-25 names than the recipe's (full augmentation)")
    if st["XU2"] == "SUPPORTED":
        out.append("the same under crop-and-flip")
    if st["XU3"] == "SUPPORTED":
        out.append("a codebook filled after the warm-up keeps more of its names too")
    elif st["XU3"] == "REFUTED":
        out.append("a codebook filled after the warm-up is not shown to keep more of its names than the recipe's")
    if st["XU4"] == "SUPPORTED":
        out.append("the early pulse keeps names as 0.3 throughout does")
    if st["XU5"] == "SUPPORTED":
        out.append("in filled codebooks, after renaming, a run's own epoch-25 code is understood better than a stranger's")
    elif st["XU5"] == "REFUTED":
        out.append("even in filled codebooks no continuity beyond what independent runs share is shown after renaming")
    return out


def rules():
    return list(RULES)


def report(v):
    out = ["BLOCK XU OF THE PRE-REGISTRATION (do filled codebooks keep the names of their symbols?), applied mechanically", ""]
    for k in RULES:
        out.append("%s: %s  %s" % (k, v[k]["status"], L.short(v[k])))
    arms = v["XU-D"].get("arms") or {}
    if arms:
        cols = [("W", "W end"), ("kappa_25", "k25>end"), ("kappa_T_25", "kT25>end"), ("floor_25", "floor25"), ("kappa_50", "k50>end"), ("kappa_T_50", "kT50>end"), ("share_symbols_kept", "kept25")]
        out += ["", "XU-D, arm means (k: as spoken; kT: translated; floor: the strangers' translated epoch-25 code; kept25: share of the epoch-25 symbols in use at the end)", "  %-9s " % "arm" + " ".join("%8s" % c[1] for c in cols)]
        for a, m in arms.items():
            out.append("  %-9s " % a + " ".join("%8.3f" % m[c[0]] for c in cols))
    out += ["", "May claim: " + ("; ".join(v["may_claim"]) if v["may_claim"] else "nothing beyond the descriptive table"), "Never claim: " + "; ".join(v["never_claim"])]
    return "\n".join(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=HERE)
    args = p.parse_args()
    v = decide(args.root)
    L.write_verdict(args.root, "xu_verdict.json", v, rules())
    print(report(v))


if __name__ == "__main__":
    main()

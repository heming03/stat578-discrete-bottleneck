"""Block DR of the pre-registration (report/REPORT_NOTES.md, "Pre-registration, block DR"), applied mechanically.

    python dose_gate.py [--root DIR] > runs_core/dose_report.txt          # also writes runs_core/dose_verdict.json

Sender linear probe (%), seed means over seeds 0-2, of the continuous channel and of one word V = 128 under a graded augmentation: the colour axis s (jit<s>: 0 = crop and flip only, 0.25, 0.5, 1 = the full
pipeline) and the crop axis m (cs<m>: random resized crop restricted to scales m..1; 0.2 = the full pipeline, 0.5, 0.8, 1 = no crop).  drop_ch(s) = p(ch, full) - p(ch, s); I(s) = drop_V128(s) - drop_cont(s)
(positive: the narrow channel loses more).  S_col(policy) and S_lay(policy) are the model-free shared bits (view_shared_info_dose.json) averaged over the six colour attributes (red, green, blue, brightness,
contrast, saturation) and over the three layout attributes (edges, top-bottom, left-right).
  DR1  I(0) > I(0.25) > I(0.5) > I(1) = 0 (strictly, in seed means) and I(0) - I(0.5) >= 3.0 points.
  DR2  the continuous channel degrades gracefully: p(cont, s) is non-decreasing in s over {0, 0.25, 0.5, 1} within 0.5 point.
  DR3  S_col falls with s over the four colour policies, and Spearman(S_col(s), drop_V128(s)) >= 0.90 over them.
  DR4  crop axis: p(V128, m) falls strictly as m rises over {0.2, 0.5, 0.8, 1}, by at least 15 points in total, and the continuous channel falls by less: p(cont,0.2) - p(cont,1) < p(V128,0.2) - p(V128,1).
  DR5  S_lay rises with m, and Spearman(S_lay(m), p(V128, 0.2) - p(V128, m)) >= 0.90 over the four crop policies.
  DR6  (descriptive, no prediction) twice the default colour strength jit2: p(V128), p(cont) against jit1.
A rule with a missing cell is INCOMPLETE.
"""
import argparse
import json
import os

import numpy as np

from exchange_analysis import jload, spearman

HERE = os.path.dirname(os.path.abspath(__file__))
COLOUR = ["mean_r", "mean_g", "mean_b", "brightness", "contrast", "saturation"]
LAYOUT = ["edges", "top_minus_bottom", "left_minus_right"]
SEEDS = (0, 1, 2)
COLOUR_AXIS = [(0.0, "crop", "crop"), (0.25, "dose_jit0.25", "jit0.25"), (0.5, "dose_jit0.5", "jit0.5"), (1.0, "", "full")]       # (s, run-name prefix, model-free policy)
CROP_AXIS = [(0.2, "", "full"), (0.5, "dose_cs0.5", "cs0.5"), (0.8, "dose_cs0.8", "cs0.8"), (1.0, "color", "color")]
JIT2 = ("dose_jit2", "jit2")


def name(prefix, ch):
    return "%s_%s" % (prefix, ch) if prefix else ch


def cell(root, prefix, ch):
    out = []
    for s in SEEDS:
        r = jload(os.path.join(root, "runs", "%s_s%d" % (name(prefix, ch), s), "readouts.json"))
        out.append(None if r is None else 100.0 * r["sender"]["linear"]["acc"])
    return out


def mean(x):
    return None if any(v is None for v in x) else float(np.mean(x))


def shared(sv, policy, attrs):
    p = sv["policies"].get(policy) if sv else None
    return None if p is None else float(np.mean([p[a]["shared_bits"] for a in attrs]))


def inc(why):
    return {"status": "INCOMPLETE", "why": why}


def decide(root):
    sv = jload(os.path.join(root, "runs_core", "view_shared_info_dose.json"))
    P = {}
    for axis, levels in (("colour", COLOUR_AXIS), ("crop", CROP_AXIS)):
        for lev, prefix, _ in levels:
            for ch in ("V128", "cont"):
                P[(axis, lev, ch)] = mean(cell(root, prefix, ch))
    v = {"probes": {"%s %s %s" % k: val for k, val in P.items()}}
    # colour axis
    col = [lev for lev, _, _ in COLOUR_AXIS]
    if all(P[("colour", s, ch)] is not None for s in col for ch in ("V128", "cont")):
        drop = {ch: {s: P[("colour", 1.0, ch)] - P[("colour", s, ch)] for s in col} for ch in ("V128", "cont")}
        I = {s: drop["V128"][s] - drop["cont"][s] for s in col}
        seq = [I[0.0], I[0.25], I[0.5], I[1.0]]
        v["DR1"] = {"status": "SUPPORTED" if (all(seq[i] > seq[i + 1] for i in range(3)) and seq[0] - seq[2] >= 3.0) else "REFUTED", "I": {str(s): I[s] for s in col}}
        pc = [P[("colour", s, "cont")] for s in col]
        v["DR2"] = {"status": "SUPPORTED" if all(pc[i + 1] >= pc[i] - 0.5 for i in range(3)) else "REFUTED", "p_cont": {str(s): P[("colour", s, "cont")] for s in col}}
        scol = [shared(sv, pol, COLOUR) for _, _, pol in COLOUR_AXIS]
        if any(x is None for x in scol):
            v["DR3"] = inc("model-free shared bits of the colour policies missing")
        else:
            rho = spearman(scol, [drop["V128"][s] for s in col])
            v["DR3"] = {"status": "SUPPORTED" if (all(scol[i] > scol[i + 1] for i in range(3)) and rho >= 0.90) else "REFUTED", "S_col": dict(zip(map(str, col), scol)), "spearman": rho,
                        "drop_V128": {str(s): drop["V128"][s] for s in col}}
    else:
        for k in ("DR1", "DR2", "DR3"):
            v[k] = inc("colour-axis cells incomplete")
    # crop axis
    ms = [lev for lev, _, _ in CROP_AXIS]
    if all(P[("crop", m, ch)] is not None for m in ms for ch in ("V128", "cont")):
        pv = [P[("crop", m, "V128")] for m in ms]
        fall_v, fall_c = pv[0] - pv[-1], P[("crop", 0.2, "cont")] - P[("crop", 1.0, "cont")]
        v["DR4"] = {"status": "SUPPORTED" if (all(pv[i] > pv[i + 1] for i in range(3)) and fall_v >= 15.0 and fall_c < fall_v) else "REFUTED", "p_V128": dict(zip(map(str, ms), pv)),
                    "fall_V128": fall_v, "fall_cont": fall_c}
        slay = [shared(sv, pol, LAYOUT) for _, _, pol in CROP_AXIS]
        if any(x is None for x in slay):
            v["DR5"] = inc("model-free shared bits of the crop policies missing")
        else:
            rho = spearman(slay, [pv[0] - x for x in pv])
            v["DR5"] = {"status": "SUPPORTED" if (all(slay[i] < slay[i + 1] for i in range(3)) and rho >= 0.90) else "REFUTED", "S_lay": dict(zip(map(str, ms), slay)), "spearman": rho}
    else:
        v["DR4"] = inc("crop-axis cells incomplete")
        v["DR5"] = inc("crop-axis cells incomplete")
    # descriptive
    j2 = {ch: mean(cell(root, JIT2[0], ch)) for ch in ("V128", "cont")}
    v["DR6"] = {"status": "DESCRIPTIVE", "jit2": j2, "jit1": {ch: P[("colour", 1.0, ch)] for ch in ("V128", "cont")}}
    v["may_claim"], v["never_claim"] = [], ["a dose-response law (two channels, four levels, three seeds)", "that colour and layout are the only shared factors", "a new principle (InfoMin's reverse-U and SimCLR's colour conjecture)"]
    if v["DR1"]["status"] == "SUPPORTED" and v["DR3"]["status"] == "SUPPORTED":
        v["may_claim"].append("the extra loss of the narrow channel grows as the colour augmentation is weakened, in step with the colour information that the two views share")
    if v["DR4"]["status"] == "SUPPORTED" and v["DR5"]["status"] == "SUPPORTED":
        v["may_claim"].append("the narrow channel's probe falls as the crop is weakened, in step with the layout information that the two views share")
    return v


def report(v):
    L = ["BLOCK DR OF THE PRE-REGISTRATION (dose-response of the augmentation), applied mechanically", ""]
    for k, val in v["probes"].items():
        L.append("  %-26s %s" % (k, "-" if val is None else "%.2f" % val))
    for k, t in (("DR1", "I(s) strictly decreasing in s, I(0) - I(0.5) >= 3"), ("DR2", "continuous channel degrades gracefully"), ("DR3", "model-free colour sharing explains the narrow-channel drop"),
                 ("DR4", "crop axis: V = 128 falls with m, more than the continuous channel"), ("DR5", "model-free layout sharing explains the crop axis"), ("DR6", "twice the default colour strength")):
        d = v[k]
        L.append("%s  %s: %s  %s" % (k, t, d["status"], json.dumps({a: (round(b, 3) if isinstance(b, float) else b) for a, b in d.items() if a != "status"}, default=float)[:400]))
    L += ["", "May claim: " + ("; ".join(v["may_claim"]) if v["may_claim"] else "nothing beyond the table"), "Never claim: " + "; ".join(v["never_claim"])]
    return "\n".join(L)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=HERE)
    args = p.parse_args()
    v = decide(args.root)
    core = os.path.join(args.root, "runs_core")
    out = os.path.join(core, "dose_verdict.json")
    if os.path.isdir(core) and all(v[k]["status"] == "INCOMPLETE" for k in ("DR1", "DR2", "DR3", "DR4", "DR5")) and os.path.exists(out):
        print("NOT overwriting %s: the runs needed are missing here" % out)
    elif os.path.isdir(core):
        json.dump(v, open(out, "w"), indent=1, default=float)
    print(report(v))


if __name__ == "__main__":
    main()

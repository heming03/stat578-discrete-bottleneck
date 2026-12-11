"""Block E6 of the pre-registration (MECHANISM_EXPERIMENTS.md, "Block E6"), applied mechanically to runs_synth/syn6_*/eval.json.

    python synth6_gate.py [--root DIR] > runs_core/synth6_report.txt          # also writes runs_core/synth6_verdict.json

The channel-by-augmentation interaction in a world where the class factor can be taken.  U = world W5 (class factor shared; colour and position drawn separately in each view; size and background eps 0.3),
S = the same with the colour copied into both views (the analogue of removing the colour augmentation).  B(w, ch, c, s) = the Sender backbone's linear-probe bits about the class factor (sender.shape.bits,
at most log2 6 = 2.585), seed s, world w, channel ch (one word of V symbols, or 'cont'), background contrast c.  The interaction at a channel is
      I_s(ch, c) = [B(U, ch, c, s) - B(S, ch, c, s)] - [B(U, cont, c, s) - B(S, cont, c, s)]       (bit; the same sign convention as the CIFAR interaction: positive = the channel loses more class information
when the colour becomes shared than the continuous channel does), reported as the mean over the five seeds 20-24 with a 95% t interval.  phi_f = the share of factor f's entropy identified by the word (word.mi_frac).
  EI1  at c = 0.05, V = 8: mean I >= +0.30 bit and the lower end of its 95% interval is above 0.
  EI2  the mechanism, at c = 0.05, V = 8: mean phi_colour(S) >= 0.50, mean phi_shape(S) <= 0.15 and mean phi_shape(U) >= 0.50 (the word is captured by the colour when it is shared, and takes the class factor when it is not).
  EI3  negative control, at c = 1, V = 8 (the background is visible: the class factor is not taken in either world): mean I <= +0.10 bit.
  EI4  capacity, at c = 0.05: I(V = 64) <= I(V = 8) - 0.50 bit (a word that can hold both factors loses less).
  EI5  the backbone follows the word: Spearman(phi_shape, B) >= 0.60 over the 40 discrete runs at c = 0.05 (V = 4, 8, 16, 64; both worlds; five seeds).
  EI6  prerequisite of the reference: at c = 0.05 the continuous channel in U holds at least 1.0 bit about the class factor (mean over seeds): otherwise the reference is floor-limited.
  EI7  descriptive: I at V = 4 and 16 (c = 0.05) with intervals, the cell means of B and of phi.
A rule with a missing cell is INCOMPLETE; the gate refuses to overwrite a complete verdict file with an all-INCOMPLETE one.
"""
import argparse
import json
import math
import os

import numpy as np

import synth_data as S
from exchange_analysis import spearman

HERE = os.path.dirname(os.path.abspath(__file__))
FACTORS = list(S.FACTORS)
SEEDS = tuple(range(20, 25))
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}
C_MAIN, C_CTRL = 0.05, 1.0
VS = (4, 8, 16, 64)


def run_name(w, ch, c, s):
    return "syn6_%s_%s_c%02d_s%d" % (w, "cont" if ch == "cont" else "V%d" % ch, round(100 * c), s)


def rec(root, name):
    try:
        return json.load(open(os.path.join(root, "runs_synth", name, "eval.json")))
    except (OSError, ValueError):
        return None


def bits(r):
    return r["sender"]["shape"]["bits"]


def ci(x):
    x = np.asarray(x, float)
    n = len(x)
    m = float(x.mean())
    if n < 2:
        return m, float("nan"), float("nan")
    h = T975.get(n - 1, 1.96) * float(x.std(ddof=1)) / math.sqrt(n)
    return m, m - h, m + h


def cells(root, ch, c):
    out = {}
    for w in ("u", "s"):
        rs = [rec(root, run_name(w, ch, c, s)) for s in SEEDS]
        out[w] = None if any(r is None for r in rs) else rs
    return out


def interaction(root, ch, c):
    """Per-seed interaction at channel ch and contrast c, or None when a cell is missing."""
    a, b = cells(root, ch, c), cells(root, "cont", c)
    if any(v is None for v in (a["u"], a["s"], b["u"], b["s"])):
        return None
    return [(bits(a["u"][i]) - bits(a["s"][i])) - (bits(b["u"][i]) - bits(b["s"][i])) for i in range(len(SEEDS))]


def mean_phi(rs, f):
    return float(np.mean([r["word"]["mi_frac"][f] for r in rs]))


def inc(why):
    return {"status": "INCOMPLETE", "why": why}


def decide(root):
    v = {}
    I8 = interaction(root, 8, C_MAIN)
    if I8 is not None:
        m, lo, hi = ci(I8)
        v["EI1"] = {"status": "SUPPORTED" if (m >= 0.30 and lo > 0) else "REFUTED", "I_V8": m, "ci95": [lo, hi], "per_seed": I8}
    else:
        v["EI1"] = inc("cells of V = 8 or the continuous channel at c = 0.05 missing")
    c8 = cells(root, 8, C_MAIN)
    if c8["u"] is not None and c8["s"] is not None:
        pcs, pss, pcu = mean_phi(c8["s"], "colour"), mean_phi(c8["s"], "shape"), mean_phi(c8["u"], "shape")
        v["EI2"] = {"status": "SUPPORTED" if (pcs >= 0.50 and pss <= 0.15 and pcu >= 0.50) else "REFUTED", "phi_colour_S": pcs, "phi_shape_S": pss, "phi_shape_U": pcu}
    else:
        v["EI2"] = inc("cells of V = 8 at c = 0.05 missing")
    Ic = interaction(root, 8, C_CTRL)
    if Ic is not None:
        m, lo, hi = ci(Ic)
        v["EI3"] = {"status": "SUPPORTED" if m <= 0.10 else "REFUTED", "I_V8_c1": m, "ci95": [lo, hi], "per_seed": Ic}
    else:
        v["EI3"] = inc("cells of V = 8 or the continuous channel at c = 1 missing")
    I64 = interaction(root, 64, C_MAIN)
    if I64 is not None and I8 is not None:
        m64, m8 = float(np.mean(I64)), float(np.mean(I8))
        v["EI4"] = {"status": "SUPPORTED" if m64 <= m8 - 0.50 else "REFUTED", "I_V64": m64, "I_V8": m8, "difference": m64 - m8}
    else:
        v["EI4"] = inc("cells of V = 64 at c = 0.05 missing")
    ph, bb = [], []
    miss = False
    for w in ("u", "s"):
        for V in VS:
            rs = [rec(root, run_name(w, V, C_MAIN, s)) for s in SEEDS]
            if any(r is None for r in rs):
                miss = True
                continue
            ph += [r["word"]["mi_frac"]["shape"] for r in rs]
            bb += [bits(r) for r in rs]
    v["EI5"] = inc("some of the 40 discrete runs at c = 0.05 are missing") if miss else {"status": "SUPPORTED" if spearman(ph, bb) >= 0.60 else "REFUTED", "spearman": float(spearman(ph, bb)), "n_runs": len(ph)}
    cu = cells(root, "cont", C_MAIN)["u"]
    if cu is not None:
        m = float(np.mean([bits(r) for r in cu]))
        v["EI6"] = {"status": "SUPPORTED" if m >= 1.0 else "REFUTED", "B_continuous_U": m, "needed_at_least": 1.0}
    else:
        v["EI6"] = inc("the continuous cell of U at c = 0.05 missing")
    desc = {"status": "DESCRIPTIVE", "interaction": {}, "B": {}, "phi": {}}
    for V in (4, 8, 16, 64):
        I = interaction(root, V, C_MAIN)
        if I is not None:
            m, lo, hi = ci(I)
            desc["interaction"]["V%d c0.05" % V] = {"mean": m, "ci95": [lo, hi]}
    for c in (C_MAIN, C_CTRL):
        for ch in (4, 8, 16, 64, "cont"):
            for w in ("u", "s"):
                rs = cells(root, ch, c)[w]
                if rs is None:
                    continue
                key = "%s %s c%g" % (w, "cont" if ch == "cont" else "V%d" % ch, c)
                desc["B"][key] = float(np.mean([bits(r) for r in rs]))
                if ch != "cont":
                    desc["phi"][key] = {f: mean_phi(rs, f) for f in FACTORS}
    v["EI7"] = desc
    v["may_claim"], v["never_claim"] = [], ["that this explains the CIFAR interaction (one synthetic world, a small CNN)", "anything about natural images from this world alone", "a capacity law", "a new principle"]
    if v["EI1"]["status"] == "SUPPORTED" and v["EI2"]["status"] == "SUPPORTED":
        v["may_claim"].append("in a world where the class factor can be taken, the channel-by-augmentation interaction appears: the narrow word that takes the class factor when the colour is unshared is captured by the colour when it is shared, and the Sender's backbone loses more class information than the continuous channel's")
    if v["EI1"]["status"] == "REFUTED":
        v["may_claim"].append("the interaction does not appear in this world even where the class factor can be taken")
    return v


def report(v):
    L = ["BLOCK E6 OF THE PRE-REGISTRATION (the channel-by-augmentation interaction in a world where the class factor can be taken), applied mechanically", ""]
    for k, t in (("EI1", "interaction at V = 8, c = 0.05"), ("EI2", "the word is captured by the shared colour"), ("EI3", "negative control: no interaction at c = 1"), ("EI4", "the interaction shrinks at V = 64"),
                 ("EI5", "the backbone follows the word"), ("EI6", "the continuous reference holds class bits"), ("EI7", "descriptive")):
        d = v[k]
        L.append("%s  %s: %s  %s" % (k, t, d["status"], json.dumps({a: (round(b, 3) if isinstance(b, float) else b) for a, b in d.items() if a != "status"}, default=float)[:700]))
    L += ["", "May claim: " + ("; ".join(v["may_claim"]) if v["may_claim"] else "nothing beyond the tables"), "Never claim: " + "; ".join(v["never_claim"])]
    return "\n".join(L)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=HERE)
    args = p.parse_args()
    v = decide(args.root)
    core = os.path.join(args.root, "runs_core")
    out = os.path.join(core, "synth6_verdict.json")
    if os.path.isdir(core) and all(v[k]["status"] == "INCOMPLETE" for k in ("EI1", "EI2", "EI3", "EI4", "EI5", "EI6")) and os.path.exists(out):
        print("NOT overwriting %s: the runs needed are missing here" % out)
    elif os.path.isdir(core):
        json.dump(v, open(out, "w"), indent=1, default=float)
    print(report(v))


if __name__ == "__main__":
    main()

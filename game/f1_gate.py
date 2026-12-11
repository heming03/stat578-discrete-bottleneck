"""Block F1 of the pre-registration (report/REPORT_NOTES.md, "Pre-registration, block F1"), applied mechanically.

    python f1_gate.py [--root DIR] > runs_core/f1_report.txt          # also writes runs_core/f1_verdict.json

Does the capacity-dependent selection of the backbone (block BC) and the capacity-dependent interaction belong to the referential game, or do they persist when the bottleneck is placed inside SimCLR?
SimCLR (shared encoder, MLP head, symmetric NT-Xent, temperature 0.5) whose 128-d projection is cut to k signs (k = 7: block H; 32, 128: block F1) or left continuous (simclr_T0.5), full and crop-only augmentation,
seeds 0-2.  p(ch, aug) = Sender (encoder) linear probe (%), seed means; the backbone's attribute bits from backbone_probes.py; the model-free change of shared bits from view_shared_info.json.
  F1a  the interaction falls with capacity: I_S(k) = [p(k, full) - p(k, crop)] - [p(cont, full) - p(cont, crop)] satisfies I_S(7) >= I_S(32) - 1.0 >= I_S(128) - 2.0 (a descending order within one point
       per step) and I_S(7) - I_S(128) >= 2.0 points.
  F1b  the colour group is gained only by wide channels: the mean change (crop-only minus full) of the backbone's probe bits over the six colour attributes is lower at 7 bits than at 128 bits and than for the
       continuous projection, each by at least 0.20 bit.
  F1c  rho(7 bits) < rho(128 bits) and rho(128 bits) >= 0.6, rho being the Spearman correlation over the nine attributes between the model-free change of shared bits and the change of the backbone's probe bits
       (the two statements of BC1 and BC2 for SimCLR; seed means).
  F1d  (descriptive) rho and the colour-group change for 32 bits; per-seed values; whether the 7-bit cell of this profile shows the interaction of block H (HS1).
A rule with a missing run is INCOMPLETE.
"""
import argparse
import json
import os

import numpy as np

from exchange_analysis import jload, spearman

HERE = os.path.dirname(os.path.abspath(__file__))
ATTRS = ["mean_r", "mean_g", "mean_b", "brightness", "contrast", "saturation", "edges", "top_minus_bottom", "left_minus_right"]
COLOUR = ["mean_r", "mean_g", "mean_b", "brightness", "contrast", "saturation"]
CH = {"7 bits": "simclrb7sig", "32 bits": "simclrb32sig", "128 bits": "simclrb128sig", "continuous": "simclr_T0.5"}
SEEDS = (0, 1, 2)


def name(ch, aug, s):
    return "%s%s_s%d" % (CH[ch], "_crop" if aug == "crop" else "", s)


def probe(root, n):
    r = jload(os.path.join(root, "runs", n, "readouts.json"))
    return None if r is None else 100.0 * r["sender"]["linear"]["acc"]


def bits(root, n):
    b = jload(os.path.join(root, "runs_core", n, "backbone_probes.json"))
    return None if b is None else np.array([b["attr"][a]["bits"] for a in ATTRS])


def inc(why):
    return {"status": "INCOMPLETE", "why": why}


def decide(root):
    sv = jload(os.path.join(root, "runs_core", "view_shared_info.json"))
    v = {}
    P = {(ch, aug): [probe(root, name(ch, aug, s)) for s in SEEDS] for ch in CH for aug in ("full", "crop")}
    B = {(ch, aug): [bits(root, name(ch, aug, s)) for s in SEEDS] for ch in CH for aug in ("full", "crop")}
    pm = {k: (None if any(x is None for x in val) else float(np.mean(val))) for k, val in P.items()}
    v["probes"] = {"%s %s" % k: x for k, x in pm.items()}
    if all(x is not None for x in pm.values()):
        drop = {ch: pm[(ch, "full")] - pm[(ch, "crop")] for ch in CH}
        I = {ch: drop[ch] - drop["continuous"] for ch in ("7 bits", "32 bits", "128 bits")}
        ok = I["7 bits"] >= I["32 bits"] - 1.0 >= I["128 bits"] - 2.0 and I["7 bits"] - I["128 bits"] >= 2.0
        v["F1a"] = {"status": "SUPPORTED" if ok else "REFUTED", "interaction": I, "drop": drop}
    else:
        v["F1a"] = inc("probe cells incomplete")
    have = all(all(x is not None for x in val) for val in B.values()) and sv is not None
    if have:
        dS = np.array([sv["policies"]["crop"][a]["shared_bits"] - sv["policies"]["full"][a]["shared_bits"] for a in ATTRS])
        d = {ch: np.mean(B[(ch, "crop")], axis=0) - np.mean(B[(ch, "full")], axis=0) for ch in CH}
        col = {ch: float(np.mean([d[ch][ATTRS.index(a)] for a in COLOUR])) for ch in CH}
        rho = {ch: spearman(dS, d[ch]) for ch in CH}
        v["F1b"] = {"status": "SUPPORTED" if (col["7 bits"] <= col["128 bits"] - 0.20 and col["7 bits"] <= col["continuous"] - 0.20) else "REFUTED", "colour_group_change": col}
        v["F1c"] = {"status": "SUPPORTED" if (rho["7 bits"] < rho["128 bits"] and rho["128 bits"] >= 0.6) else "REFUTED", "rho": rho}
        v["F1d"] = {"status": "DESCRIPTIVE", "rho_32": rho["32 bits"], "colour_group_change_32": col["32 bits"],
                    "per_seed_rho": {ch: [spearman(dS, B[(ch, "crop")][i] - B[(ch, "full")][i]) for i in range(len(SEEDS))] for ch in CH}}
    else:
        v["F1b"] = inc("backbone probes or the model-free file missing")
        v["F1c"] = inc("backbone probes or the model-free file missing")
        v["F1d"] = {"status": "DESCRIPTIVE", "why": "incomplete"}
    v["may_claim"], v["never_claim"] = [], ["a capacity law (four channels, three seeds)", "that SimCLR and the game share a mechanism (they share a measured pattern)", "anything about other backbones, datasets or temperatures"]
    if v["F1b"]["status"] == "SUPPORTED" and v["F1c"]["status"] == "SUPPORTED":
        v["may_claim"].append("the capacity-dependent selection of the backbone persists when the bottleneck is placed inside SimCLR: it is not specific to the two-agent game")
    if v["F1b"]["status"] == "REFUTED" or v["F1c"]["status"] == "REFUTED":
        v["may_claim"].append("the capacity-dependent selection of the game does not carry over to the quantised SimCLR cells measured here (Outcome D in part)")
    return v


def report(v):
    L = ["BLOCK F1 OF THE PRE-REGISTRATION (the capacity profile of SimCLR with a quantised projection), applied mechanically", ""]
    for k, val in v["probes"].items():
        L.append("  %-18s %s" % (k, "-" if val is None else "%.2f" % val))
    for k, t in (("F1a", "interaction falls with capacity"), ("F1b", "the colour group is gained only by wide channels"), ("F1c", "rho(7 bits) < rho(128 bits), rho(128 bits) >= 0.6"), ("F1d", "descriptive")):
        d = v[k]
        L.append("%s  %s: %s  %s" % (k, t, d["status"], json.dumps({a: (round(b, 3) if isinstance(b, float) else b) for a, b in d.items() if a != "status"}, default=float)[:420]))
    L += ["", "May claim: " + ("; ".join(v["may_claim"]) if v["may_claim"] else "nothing beyond the tables"), "Never claim: " + "; ".join(v["never_claim"])]
    return "\n".join(L)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=HERE)
    args = p.parse_args()
    v = decide(args.root)
    core = os.path.join(args.root, "runs_core")
    out = os.path.join(core, "f1_verdict.json")
    if os.path.isdir(core) and all(v[k]["status"] == "INCOMPLETE" for k in ("F1a", "F1b", "F1c")) and os.path.exists(out):
        print("NOT overwriting %s: the runs needed are missing here" % out)
    elif os.path.isdir(core):
        json.dump(v, open(out, "w"), indent=1, default=float)
    print(report(v))


if __name__ == "__main__":
    main()

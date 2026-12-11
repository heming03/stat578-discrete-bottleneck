"""Block F2 of the pre-registration (report/REPORT_NOTES.md, "Pre-registration, block F2"), applied mechanically.

    python f2_gate.py [--root DIR] > runs_core/f2_report.txt          # also writes runs_core/f2_verdict.json

The temperature-matched replication of block F1.  SimCLR (shared encoder, MLP head, symmetric NT-Xent) at temperature 0.1, the game's score temperature, whose 128-d projection is cut to k signs (k = 7, 32, 128,
'sigmoid' backward pass) or left continuous (full augmentation: simclr_T0.1, existing; crop-only: new), full and crop-only augmentation, seeds 0-2.  Block F1 (temperature 0.5) refuted its three registered rules and a
post hoc look at the nine changes of the backbone's probe bits found a pattern that this block tests on new runs at the game's temperature.
  p(ch, aug)  = Sender (encoder) linear probe (%), seed means.   I_S(k) = [p(k, full) - p(k, crop)] - [p(continuous, full) - p(continuous, crop)].
  G5(ch)      = mean over the five colour attributes other than saturation (mean_r, mean_g, mean_b, brightness, contrast) of the change of the backbone's probe bits (crop-only minus full, seed means;
                backbone_probes.py): the part of the 'colour group' that is not hidden by saturation's gain.
  F2a  the narrow-channel loss replicates: G5(7 bits) <= -0.05.                                   (F1, temperature 0.5: -0.16; the game's 7-bit code: -0.25)
  F2b  G5 rises with capacity: G5(128 bits) >= G5(7 bits) + 0.10 and G5(continuous) >= G5(7 bits) + 0.20.   (F1: differences 0.20 and 0.40)
  F2c  the temperature explains the wide-channel gap: G5(continuous) >= +0.40.                       (F1: +0.24; the game's continuous channel: +0.56; 0.40 is the midpoint)
  F2d  the temperature explains the continuous reference's loss: p(continuous, full) - p(continuous, crop) <= 19.7 points.   (F1: 21.9; the game: 17.4; 19.7 is the midpoint)
  F2e  the channel's own loss falls with capacity: [p(7, full) - p(7, crop)] - [p(128, full) - p(128, crop)] >= 1.0 point.   (F1: 0.05; the game: 2.6)
  F2f  (descriptive) probes, I_S, rho (Spearman over nine attributes with the model-free change), saturation share, G5 at 32 bits, per-seed G5.
A rule with a missing run is INCOMPLETE; the gate does not overwrite a complete verdict file with an all-INCOMPLETE one.
"""
import argparse
import json
import os

import numpy as np

from exchange_analysis import jload, spearman

HERE = os.path.dirname(os.path.abspath(__file__))
ATTRS = ["mean_r", "mean_g", "mean_b", "brightness", "contrast", "saturation", "edges", "top_minus_bottom", "left_minus_right"]
COLOUR5 = ["mean_r", "mean_g", "mean_b", "brightness", "contrast"]
CH = ("7 bits", "32 bits", "128 bits", "continuous")
PREFIX = {"7 bits": "simclrT01b7sig", "32 bits": "simclrT01b32sig", "128 bits": "simclrT01b128sig", "continuous": "simclr_T0.1"}
SEEDS = (0, 1, 2)
# the game's 7-bit code and continuous channel (block BC5, five seeds) and the F1 values, for the descriptive comparison only
F1_REF = {"G5": {"7 bits": -0.16, "32 bits": 0.11, "128 bits": 0.04, "continuous": 0.24}, "game_G5": {"7 bits": -0.25, "128 bits": 0.48, "continuous": 0.56}}


def name(ch, aug, s):
    return "%s%s_s%d" % (PREFIX[ch], "_crop" if aug == "crop" else "", s)


def probe(root, n):
    r = jload(os.path.join(root, "runs", n, "readouts.json"))
    return None if r is None else 100.0 * r["sender"]["linear"]["acc"]


def bits(root, n):
    b = jload(os.path.join(root, "runs_core", n, "backbone_probes.json"))
    return None if b is None else np.array([b["attr"][a]["bits"] for a in ATTRS])


def inc(why):
    return {"status": "INCOMPLETE", "why": why}


def sat_share(d):
    pos = np.maximum(d, 0)
    return float(pos[ATTRS.index("saturation")] / pos.sum()) if pos.sum() > 0 else float("nan")


def decide(root):
    sv = jload(os.path.join(root, "runs_core", "view_shared_info.json"))
    P = {(ch, aug): [probe(root, name(ch, aug, s)) for s in SEEDS] for ch in CH for aug in ("full", "crop")}
    B = {(ch, aug): [bits(root, name(ch, aug, s)) for s in SEEDS] for ch in CH for aug in ("full", "crop")}
    pm = {k: (None if any(x is None for x in val) else float(np.mean(val))) for k, val in P.items()}
    v = {"probes": {"%s %s" % k: x for k, x in pm.items()}}
    # rules on the probes
    if all(pm[(ch, aug)] is not None for ch in ("7 bits", "128 bits", "continuous") for aug in ("full", "crop")):
        drop = {ch: pm[(ch, "full")] - pm[(ch, "crop")] for ch in ("7 bits", "128 bits", "continuous")}
        v["F2d"] = {"status": "SUPPORTED" if drop["continuous"] <= 19.7 else "REFUTED", "drop_continuous": drop["continuous"], "needed_at_most": 19.7}
        v["F2e"] = {"status": "SUPPORTED" if drop["7 bits"] - drop["128 bits"] >= 1.0 else "REFUTED", "drop_7_bits_minus_drop_128_bits": drop["7 bits"] - drop["128 bits"], "needed_at_least": 1.0,
                    "drop": drop}
    else:
        v["F2d"] = inc("probe cells incomplete")
        v["F2e"] = inc("probe cells incomplete")
    # rules on the backbone probes
    have = all(all(x is not None for x in val) for val in B.values()) and sv is not None
    if have:
        dS = np.array([sv["policies"]["crop"][a]["shared_bits"] - sv["policies"]["full"][a]["shared_bits"] for a in ATTRS])
        d = {ch: np.mean(B[(ch, "crop")], axis=0) - np.mean(B[(ch, "full")], axis=0) for ch in CH}
        g5 = {ch: float(np.mean([d[ch][ATTRS.index(a)] for a in COLOUR5])) for ch in CH}
        v["F2a"] = {"status": "SUPPORTED" if g5["7 bits"] <= -0.05 else "REFUTED", "G5_7_bits": g5["7 bits"], "needed_at_most": -0.05}
        ok_b = g5["128 bits"] >= g5["7 bits"] + 0.10 and g5["continuous"] >= g5["7 bits"] + 0.20
        v["F2b"] = {"status": "SUPPORTED" if ok_b else "REFUTED", "G5": g5, "needed": "G5(128) >= G5(7) + 0.10 and G5(continuous) >= G5(7) + 0.20"}
        v["F2c"] = {"status": "SUPPORTED" if g5["continuous"] >= 0.40 else "REFUTED", "G5_continuous": g5["continuous"], "needed_at_least": 0.40}
        per_seed = {ch: [float(np.mean([(B[(ch, "crop")][i] - B[(ch, "full")][i])[ATTRS.index(a)] for a in COLOUR5])) for i in range(len(SEEDS))] for ch in CH}
        v["F2f"] = {"status": "DESCRIPTIVE", "G5": g5, "G5_per_seed": per_seed, "rho": {ch: spearman(dS, d[ch]) for ch in CH}, "saturation_share": {ch: sat_share(d[ch]) for ch in CH},
                    "saturation_gain": {ch: float(d[ch][ATTRS.index("saturation")]) for ch in CH}, "f1_reference": F1_REF}
        if all(pm[(ch, aug)] is not None for ch in CH for aug in ("full", "crop")):
            dr = {ch: pm[(ch, "full")] - pm[(ch, "crop")] for ch in CH}
            v["F2f"]["interaction_I_S"] = {ch: dr[ch] - dr["continuous"] for ch in ("7 bits", "32 bits", "128 bits")}
            v["F2f"]["drop"] = dr
    else:
        for k in ("F2a", "F2b", "F2c"):
            v[k] = inc("backbone probes or the model-free file missing")
        v["F2f"] = {"status": "DESCRIPTIVE", "why": "incomplete"}
    v["may_claim"], v["never_claim"] = [], ["a capacity law (four channels, three seeds)", "that SimCLR and the game share a mechanism (they share a measured pattern)", "anything about other backbones, datasets or the sign quantiser's alternatives"]
    if v["F2a"]["status"] == "SUPPORTED" and v["F2b"]["status"] == "SUPPORTED":
        v["may_claim"].append("the narrow-channel pattern (the other colour attributes are lost and regained with capacity) replicates in SimCLR at the game's temperature on new runs: a property of the bottleneck common to both objectives")
    if v["F2a"]["status"] == "REFUTED":
        v["may_claim"].append("the narrow-channel loss seen post hoc at temperature 0.5 does not replicate at temperature 0.1")
    if v["F2c"]["status"] == "SUPPORTED" or v["F2d"]["status"] == "SUPPORTED":
        v["may_claim"].append("part of the difference between SimCLR and the game at wide channels is the temperature")
    if v["F2c"]["status"] == "REFUTED" and v["F2d"]["status"] == "REFUTED":
        v["may_claim"].append("the difference between SimCLR and the game at wide channels persists at matched temperature")
    return v


def report(v):
    L = ["BLOCK F2 OF THE PRE-REGISTRATION (the temperature-matched capacity profile of SimCLR with a quantised projection), applied mechanically", ""]
    for k, val in v["probes"].items():
        L.append("  %-22s %s" % (k, "-" if val is None else "%.2f" % val))
    for k, t in (("F2a", "G5(7 bits) <= -0.05"), ("F2b", "G5 rises with capacity"), ("F2c", "G5(continuous) >= +0.40"), ("F2d", "the continuous channel's loss <= 19.7 points"),
                 ("F2e", "the channel's own loss falls with capacity by >= 1.0 point"), ("F2f", "descriptive")):
        d = v[k]
        L.append("%s  %s: %s  %s" % (k, t, d["status"], json.dumps({a: (round(b, 3) if isinstance(b, float) else b) for a, b in d.items() if a != "status"}, default=float)[:520]))
    L += ["", "May claim: " + ("; ".join(v["may_claim"]) if v["may_claim"] else "nothing beyond the tables"), "Never claim: " + "; ".join(v["never_claim"])]
    return "\n".join(L)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=HERE)
    args = p.parse_args()
    v = decide(args.root)
    core = os.path.join(args.root, "runs_core")
    out = os.path.join(core, "f2_verdict.json")
    if os.path.isdir(core) and all(v[k]["status"] == "INCOMPLETE" for k in ("F2a", "F2b", "F2c", "F2d", "F2e")) and os.path.exists(out):
        print("NOT overwriting %s: the runs needed are missing here" % out)
    elif os.path.isdir(core):
        json.dump(v, open(out, "w"), indent=1, default=float)
    print(report(v))


if __name__ == "__main__":
    main()

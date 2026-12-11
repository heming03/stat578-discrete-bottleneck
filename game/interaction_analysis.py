"""The channel-by-augmentation experiment: tables for the three quantities and the pre-registered tests.   python interaction_analysis.py

Reads runs/<run>/readouts.json and metrics.csv (probes, game accuracy), runs_core/<run>/attributes.json (validated protocol v2: certified
bits, word reliability, word-attribute information, transformation probes, collapse diagnostics) and runs_core/view_shared_info.json
(model-free shared bits per attribute).  Cells: channel (continuous, one-hot V = 4 / 128 / 2048, 128 bits, 7 bits) x augmentation (full,
crop and flip only).  The interaction of a channel is its drop (full minus crop) minus the drop of the continuous channel, per seed,
on three scales; intervals are paired over seeds (t distribution).  Seeds 2-4 of the crop arms are the CONFIRMATORY seeds of the
pre-registration (REPORT_NOTES.md); seeds 0-1 had been seen.
"""
import csv
import json
import math
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS, CORE = os.path.join(HERE, "runs"), os.path.join(HERE, "runs_core")
SUMMARY_OUT = os.environ.get("CORE_SUMMARY") or os.path.join(CORE, "core_summary.json")      # CORE_SUMMARY: write the summary elsewhere (reproduce_figures.sh key compares it with the stored one)
CHANNELS = [("continuous", "cont"), ("one-hot V=4", "V4"), ("one-hot V=128", "V128"), ("one-hot V=2048", "V2048"),
            ("7 bits", "sigk7"), ("128 bits", "sigk128")]
ATTRS = ["mean_r", "mean_g", "mean_b", "brightness", "contrast", "saturation", "edges", "top_minus_bottom", "left_minus_right"]
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571}                  # two-sided 95% t quantiles, df = n - 1


def jload(path):
    try:
        return json.load(open(path))
    except (OSError, ValueError):
        return None


def readouts(name):
    r = jload(os.path.join(RUNS, name, "readouts.json"))
    return None if r is None else r["sender"]


def game_metrics(name):
    try:
        rows = [r for r in csv.DictReader(open(os.path.join(RUNS, name, "metrics.csv"))) if r.get("test_acc")]
        return rows[-1]
    except (OSError, IndexError):
        return None


def attrs(name):
    return jload(os.path.join(CORE, name, "attributes.json"))


def logit(p):
    p = min(max(p, 1e-4), 1 - 1e-4)
    return math.log(p / (1 - p))


def interval(x):
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n == 0:
        return None
    m = float(x.mean())
    if n == 1:
        return m, float("nan"), float("nan"), 1
    se = float(x.std(ddof=1)) / math.sqrt(n)
    h = T975.get(n - 1, 1.96) * se
    return m, m - h, m + h, n


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def cell_runs(base, aug):
    pre = "crop_" if aug == "crop" else ""
    return {s: "%s%s_s%d" % (pre, base, s) for s in range(5)}


def probe_cell(base, aug, key="linear"):
    out = {}
    for s, name in cell_runs(base, aug).items():
        r = readouts(name)
        if r is not None:
            out[s] = 100 * (r["linear"]["acc"] if key == "linear" else r[key] if key == "knn" else r["mlp"]["acc"])
    return out


def main():
    floors = {s: readouts("floor_s%d" % s) for s in range(5)}
    floor = {s: 100 * f["linear"]["acc"] for s, f in floors.items() if f is not None}
    shared = jload(os.path.join(CORE, "view_shared_info.json"))
    summary = {"cells": {}, "interaction": {}, "selection": {}}

    print("=== Sender linear probe (%), per cell: seeds present ===")
    table = {}
    for label, base in CHANNELS:
        for aug in ("full", "crop"):
            d = probe_cell(base, aug)
            table[(base, aug)] = d
            if d:
                print("%-16s %-5s n=%d  mean %.1f  sd %.1f  seeds %s" % (label, aug, len(d), np.mean(list(d.values())), np.std(list(d.values()), ddof=1) if len(d) > 1 else float("nan"), sorted(d)))
    print("untrained floor: %s" % ", ".join("s%d %.1f" % kv for kv in sorted(floor.items())))

    print("\n=== Interaction: drop(channel) - drop(continuous), per seed, three scales; confirmatory seeds 2-4, exploratory 0-1, all ===")
    ref_full, ref_crop = table.get(("cont", "full"), {}), table.get(("cont", "crop"), {})
    for label, base in CHANNELS[1:]:
        full, crop = table.get((base, "full"), {}), table.get((base, "crop"), {})
        seeds = sorted(set(full) & set(crop) & set(ref_full) & set(ref_crop) & set(floor))
        if not seeds:
            continue
        per = {"raw": {}, "norm": {}, "logit": {}}
        for s in seeds:
            den = ref_full[s] - floor[s]
            drop = full[s] - crop[s]
            drop_c = ref_full[s] - ref_crop[s]
            per["raw"][s] = drop - drop_c
            per["norm"][s] = ((full[s] - crop[s]) - (ref_full[s] - ref_crop[s])) / den
            per["logit"][s] = (logit(full[s] / 100) - logit(crop[s] / 100)) - (logit(ref_full[s] / 100) - logit(ref_crop[s] / 100))
        summary["interaction"].setdefault(label, {})["per_seed"] = {scale: {str(s): v for s, v in per[scale].items()} for scale in per}
        for scale in ("raw", "norm", "logit"):
            for tag, sel in (("confirmatory s2-4", [s for s in seeds if s >= 2]), ("exploratory s0-1", [s for s in seeds if s < 2]), ("all", seeds)):
                iv = interval([per[scale][s] for s in sel])
                if iv:
                    summary["interaction"].setdefault(label, {}).setdefault(scale, {})[tag] = iv
        for scale in ("raw", "norm", "logit"):
            parts = []
            for tag in ("confirmatory s2-4", "exploratory s0-1", "all"):
                iv = summary["interaction"].get(label, {}).get(scale, {}).get(tag)
                if iv:
                    parts.append("%s: %+.2f [%+.2f, %+.2f] n=%d" % (tag.split()[0][:5], iv[0], iv[1], iv[2], iv[3]))
            print("%-16s %-5s  %s" % (label, scale, " | ".join(parts)))
        print("%-16s signs of the raw interaction by seed: %s" % (label, " ".join("s%d %+.1f" % (s, per["raw"][s]) for s in seeds)))

    # capacity or format
    i128 = summary["interaction"].get("one-hot V=128", {}).get("raw", {}).get("exploratory s0-1")
    i7 = summary["interaction"].get("7 bits", {}).get("raw", {}).get("exploratory s0-1")
    if i128 and i7:
        print("\nHA' (capacity or format), seeds 0-1: I(7 bits) = %+.1f, I(V=128) = %+.1f, ratio %.2f  (capacity-like if >= 0.5, format-like if <= 0.33)" % (i7[0], i128[0], i7[0] / i128[0]))

    print("\n=== Three quantities per cell (seed means).  S = model-free shared bits (policy), C = Sender word information, R = backbone ===")
    for label, base in CHANNELS:
        for aug in ("full", "crop"):
            names = [n for s, n in cell_runs(base, aug).items() if attrs(n) is not None]
            if not names:
                continue
            A = [attrs(n) for n in names]
            line = "%-16s %-5s n=%d" % (label, aug, len(A))
            if "channel" in A[0]:
                own = aug
                nce = np.mean([a["channel"][own]["test"]["bits_all"] for a in A])
                nce_cross = np.mean([a["channel"]["crop" if aug == "full" else "full"]["test"]["bits_all"] for a in A])
                ker = np.mean([a["words"][own].get("kappa", float("nan")) for a in A])
                hw = [a["word_info"]["H_word"] for a in A if a.get("word_info")]
                line += " | NCE bound on own views %.2f bits (other views %.2f) kappa %.2f%s" % (nce, nce_cross, ker, (" H(word) %.2f" % np.mean(hw)) if hw else "")
            sd = lambda k: np.mean([a["sender"]["tasks"][k] for a in A])
            line += " | perm6 %.2f bright3 %.2f rot4 %.2f zoom3 %.2f quad4 %.2f flip2 %.2f | reid(own) %.3f | nc1 %.1f" % (
                sd("perm6"), sd("bright3"), sd("rot4"), sd("zoom3"), sd("quad4"), sd("flip2"),
                np.mean([a["sender"]["reid"][aug]["top1"] for a in A]), np.mean([a["sender"]["nc1"] for a in A]))
            print(line)

    print("\n=== HB: information selection.  Delta S(a) = shared bits crop - full (model-free); Delta C(a) = word information crop - full ===")
    if shared:
        dS = np.array([shared["policies"]["crop"][a]["shared_bits"] - shared["policies"]["full"][a]["shared_bits"] for a in ATTRS])
        print("Delta S: " + " ".join("%s %+.2f" % (a[:9], v) for a, v in zip(ATTRS, dS)))
        summary["delta_S"] = dict(zip(ATTRS, dS.tolist()))
        for tier, seeds_for in (("strict", lambda base, aug: [2, 3, 4]), ("all", lambda base, aug: list(range(5)))):
            summary["selection_" + tier] = {}
            for label, base in CHANNELS[1:]:
                wf = [attrs(cell_runs(base, "full")[s]) for s in seeds_for(base, "full") if attrs(cell_runs(base, "full")[s]) is not None]
                wc = [attrs(cell_runs(base, "crop")[s]) for s in seeds_for(base, "crop") if attrs(cell_runs(base, "crop")[s]) is not None]
                wf, wc = [a for a in wf if a.get("word_info")], [a for a in wc if a.get("word_info")]
                if not wf or not wc:
                    continue
                cf = {a: np.mean([w["word_info"][a] for w in wf]) for a in ATTRS + ["class", "H_word"]}
                cc = {a: np.mean([w["word_info"][a] for w in wc]) for a in ATTRS + ["class", "H_word"]}
                dC = np.array([cc[a] - cf[a] for a in ATTRS])
                rho = spearman(dS, dC)
                d_probe = {k: float(np.mean([w["sender"]["tasks"][k] for w in wc]) - np.mean([w["sender"]["tasks"][k] for w in wf])) for k in ("perm6", "bright3")}
                print("[%s] %-16s n(full)=%d n(crop)=%d  Delta C: %s | class %.3f -> %.3f (%+.3f)  H(word) %.2f -> %.2f | Spearman(Delta S, Delta C) = %+.2f | backbone probes crop-full: perm6 %+.3f bright3 %+.3f" % (
                    tier, label, len(wf), len(wc), " ".join("%s %+.3f" % (a[:9], v) for a, v in zip(ATTRS, dC)), cf["class"], cc["class"],
                    cc["class"] - cf["class"], cf["H_word"], cc["H_word"], rho, d_probe["perm6"], d_probe["bright3"]))
                summary["selection_" + tier][label] = {"spearman": rho, "d_class": cc["class"] - cf["class"], "dC": dict(zip(ATTRS, dC.tolist())), "n": [len(wf), len(wc)],
                                                       "word_info_full": cf, "word_info_crop": cc, "d_probe": d_probe}
    json.dump(summary, open(SUMMARY_OUT, "w"), indent=1, default=float)
    print("\nwrote", os.path.relpath(SUMMARY_OUT, HERE))


if __name__ == "__main__":
    main()

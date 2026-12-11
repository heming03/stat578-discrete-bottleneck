"""Block C of the pre-registration (report/REPORT_NOTES.md, "Pre-registration, block C"), applied mechanically.

    python pop_gate.py [--root DIR] > runs_core/pop_report.txt         # also writes runs_core/pop_verdict.json

Populations of 3 Senders and 3 Receivers (V = 128, pairing without fixed points), full and crop-only augmentation, seeds 0 and 1, against independent triples
of single pairs (seeds 0, 1, 2).  Reads runs_core/<run>_eval.json (population_eval.py) and the Sender probes runs/<run>/agent<k>/readouts.json.
  HP1  mean word kappa between Senders >= 0.30 in the full and in the crop-only populations.
  HP2  accuracy of the never-met pairs (the diagonal) >= 0.8 x that of the trained pairs (off the diagonal), in every population run.
  HP3  mean Sender probe of the full populations >= single-pair probe (mean of V128 seeds 0-4) - 1.0.
  HP4  mean CKA of the Senders of a population > that of the independent triple, for full and for crop-only augmentation.
  HP5  mean Sender probe of the crop-only populations >= single-pair crop-only probe (mean of crop_V128 seeds 0-4) + 3.0.
"""
import argparse
import json
import os

import numpy as np

from exchange_analysis import jload

HERE = os.path.dirname(os.path.abspath(__file__))
KAPPA_MIN, DIAG_FRAC, PRICE_TOL, SOCIAL_GAIN = 0.30, 0.8, 1.0, 3.0


def probe(root, path):
    r = jload(os.path.join(root, "runs", path, "readouts.json"))
    return None if r is None else 100.0 * r["sender"]["linear"]["acc"]


def single(root, prefix, seeds=range(5)):
    v = [probe(root, "%s_s%d" % (prefix, s)) for s in seeds]
    v = [x for x in v if x is not None]
    return float(np.mean(v)) if v else None


def cells(root):
    out = {}
    for tag, pre in (("full", "pop3_V128"), ("crop", "pop3_crop_V128")):
        runs = []
        for s in (0, 1):
            ev = jload(os.path.join(root, "runs_core", "%s_s%d_eval.json" % (pre, s)))
            pr = [probe(root, "%s_s%d/agent%d" % (pre, s, k)) for k in range(3)]
            if ev and all(p is not None for p in pr):
                runs.append({"eval": ev, "probes": pr})
        out[tag] = runs
    out["indep_full"] = jload(os.path.join(root, "runs_core", "indep_full_eval.json"))
    out["indep_crop"] = jload(os.path.join(root, "runs_core", "indep_crop_eval.json"))
    return out


def decide(root):
    c = cells(root)
    base = {"full": single(root, "V128"), "crop": single(root, "crop_V128")}
    v = {"baseline_probe": base}
    miss = [k for k in ("full", "crop") if len(c[k]) < 2] + [k for k in ("indep_full", "indep_crop") if not c[k]] + [k for k, x in base.items() if x is None]
    if miss:
        v.update({h: {"status": "INCOMPLETE", "why": "missing: %s" % ", ".join(miss)} for h in ("HP1", "HP2", "HP3", "HP4", "HP5")})
        v["may_claim"], v["never_claim"] = [], []
        return v
    stat = {}
    for tag in ("full", "crop"):
        runs = c[tag]
        stat[tag] = {"kappa": float(np.mean([r["eval"]["kappa_mean"] for r in runs])), "ari": float(np.mean([r["eval"]["ari_mean"] for r in runs])),
                     "cka": float(np.mean([r["eval"]["cka_mean"] for r in runs])), "probe": float(np.mean([p for r in runs for p in r["probes"]])),
                     "acc_diag": [r["eval"]["acc_diagonal"] for r in runs], "acc_off": [r["eval"]["acc_off_diagonal"] for r in runs], "probes": [r["probes"] for r in runs]}
    for tag in ("indep_full", "indep_crop"):
        e = c[tag]
        stat[tag] = {"kappa": e["kappa_mean"], "ari": e["ari_mean"], "cka": e["cka_mean"], "acc_diag": e["acc_diagonal"], "acc_off": e["acc_off_diagonal"]}
    v["cells"] = stat
    ok1 = all(stat[t]["kappa"] >= KAPPA_MIN for t in ("full", "crop"))
    v["HP1"] = {"status": "SUPPORTED" if ok1 else "REFUTED", "kappa_full": stat["full"]["kappa"], "kappa_crop": stat["crop"]["kappa"], "kappa_independent": [stat["indep_full"]["kappa"], stat["indep_crop"]["kappa"]]}
    ratios = [d / o for t in ("full", "crop") for d, o in zip(stat[t]["acc_diag"], stat[t]["acc_off"])]
    v["HP2"] = {"status": "SUPPORTED" if all(r >= DIAG_FRAC for r in ratios) else "REFUTED", "ratios_never_met_over_trained": ratios}
    v["HP3"] = {"status": "SUPPORTED" if stat["full"]["probe"] >= base["full"] - PRICE_TOL else "REFUTED", "population": stat["full"]["probe"], "single_pair": base["full"]}
    v["HP4"] = {"status": "SUPPORTED" if stat["full"]["cka"] > stat["indep_full"]["cka"] and stat["crop"]["cka"] > stat["indep_crop"]["cka"] else "REFUTED",
                "cka": {"full": [stat["full"]["cka"], stat["indep_full"]["cka"]], "crop": [stat["crop"]["cka"], stat["indep_crop"]["cka"]]}}
    v["HP5"] = {"status": "SUPPORTED" if stat["crop"]["probe"] >= base["crop"] + SOCIAL_GAIN else "REFUTED", "population": stat["crop"]["probe"], "single_pair": base["crop"], "gain": stat["crop"]["probe"] - base["crop"]}
    claims = []
    if v["HP1"]["status"] == "SUPPORTED" and v["HP2"]["status"] == "SUPPORTED":
        claims.append("in a population the words come to mean the same for every agent, also with a partner never met in training")
    if v["HP3"]["status"] == "SUPPORTED":
        claims.append("social pressure costs the Sender's representation nothing (full augmentation)")
    if v["HP4"]["status"] == "SUPPORTED":
        claims.append("the Senders' features converge more in a population than across independent seeds")
    if v["HP5"]["status"] == "SUPPORTED":
        claims.append("under crop-only augmentation, social pressure improves the Sender's representation")
    v["may_claim"] = claims
    v["never_claim"] = ["a new principle", "anything about larger populations, other vocabularies or other data (3 agents, V = 128, CIFAR-10)", "that independent agents' arbitrary naming is a defect"]
    return v


def report(v):
    L = ["BLOCK C OF THE PRE-REGISTRATION (a population of 3 Senders and 3 Receivers), applied mechanically", ""]
    for k, title in (("HP1", "a convention forms: word kappa between Senders >= %.2f" % KAPPA_MIN), ("HP2", "a partner never met: accuracy >= %.1f x that of trained pairs" % DIAG_FRAC),
                     ("HP3", "no price in representation (full): probe >= single pair - %.0f" % PRICE_TOL), ("HP4", "features converge: CKA(population) > CKA(independent), full and crop"),
                     ("HP5", "social pressure stands in for augmentation: crop-only probe >= single pair + %.0f" % SOCIAL_GAIN)):
        d = v[k]
        extra = "  ".join("%s %s" % (kk, ("%.3f" % vv) if isinstance(vv, float) else (json.dumps(vv) if isinstance(vv, (list, dict)) else vv)) for kk, vv in d.items() if kk not in ("status", "why"))
        L.append("%s  %s: %s%s%s" % (k, title, d["status"], ("  (%s)" % d["why"]) if "why" in d else "", ("  [" + extra + "]") if extra else ""))
    if "cells" in v:
        L.append("")
        L.append("Cells (means over runs; kappa and ARI of the Senders' words, linear CKA of their features, game accuracy of never-met / trained pairs, Sender probe %):")
        for t, s in v["cells"].items():
            ad = np.mean(s["acc_diag"]) if isinstance(s["acc_diag"], list) else s["acc_diag"]
            ao = np.mean(s["acc_off"]) if isinstance(s["acc_off"], list) else s["acc_off"]
            L.append("  %-11s kappa %.3f  ARI %.3f  CKA %.3f  acc diag %.3f off %.3f%s" % (t, s["kappa"], s["ari"], s["cka"], ad, ao, ("  probe %.1f" % s["probe"]) if "probe" in s else ""))
        L.append("  single-pair probes: full %.1f, crop-only %.1f" % (v["baseline_probe"]["full"], v["baseline_probe"]["crop"]))
    L.append("")
    L.append("May claim: " + ("; ".join(v["may_claim"]) if v["may_claim"] else "nothing from block C beyond the descriptive cells"))
    L.append("Never claim: " + "; ".join(v["never_claim"]))
    return "\n".join(L)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=HERE)
    args = p.parse_args()
    v = decide(args.root)
    core = os.path.join(args.root, "runs_core")
    if os.path.isdir(core):
        json.dump(v, open(os.path.join(core, "pop_verdict.json"), "w"), indent=1, default=float)
    print(report(v))


if __name__ == "__main__":
    main()

"""The pre-registered decision gate, applied mechanically to runs_core/core_summary.json (written by interaction_analysis.py).

    python gate.py            # writes runs_core/gate_verdict.json and prints the report

The rules are those of report/REPORT_NOTES.md, section "Pre-registration: the channel-by-augmentation experiment", written before the
confirmatory runs finished:
  HA   (interaction at V = 128).  Confirmatory seeds 2, 3, 4: the paired interaction I = drop(V=128) - drop(continuous) is positive in every
       seed and its 95% t interval (n = 3) excludes 0, on the raw scale AND the floor-normalised scale; the logit scale must agree in sign.
       If raw and normalised signs differ, nothing is claimed.
  HA'  (capacity or format).  Seeds 0-1, raw scale: I(7 bits) / I(V=128) >= 0.5 -> capacity-like; <= 0.33 -> format-like; else unresolved.
  HB   (selection, not degradation).  Per channel: Spearman(Delta S, Delta C) > 0.5 across the nine attributes AND the word information about
       the class falls (Delta C(class) < 0).  The gate uses the STRICT tier (crop seeds 2-4 against full seeds 2-4, channels V = 4 and V = 128).
       HB is supported when at least two channels qualify; one channel satisfies the gate's wording ("at least one channel") but is reported as
       partial; refuted when the correlation is below 0.2 in all channels or Delta C(class) >= 0 in all.  The all-seeds tier and the backbone
       probes (perm6, bright3 should rise under crop for a qualifying channel) are reported, not gating.
  GATE extend (one intermediate capacity, more seeds) only if HA holds AND at least one channel qualifies for HB; otherwise a negative or mixed
       result is reported and nothing further is run.  The report claims no new principle in any case.
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
CORE = os.path.join(HERE, "runs_core")
TARGET = "one-hot V=128"


def ha(summary):
    inter = summary.get("interaction", {}).get(TARGET)
    if not inter:
        return {"status": "INCOMPLETE", "why": "no interaction estimate for %s" % TARGET}
    out = {"scales": {}}
    for scale in ("raw", "norm", "logit"):
        iv = inter.get(scale, {}).get("confirmatory s2-4")
        per = inter.get("per_seed", {}).get(scale, {})
        seeds = [per[k] for k in sorted(per) if int(k) >= 2]
        if not iv or iv[3] < 3 or len(seeds) < 3:
            return {"status": "INCOMPLETE", "why": "fewer than 3 confirmatory seeds on the %s scale (n = %s)" % (scale, iv[3] if iv else 0)}
        out["scales"][scale] = {"mean": iv[0], "lo": iv[1], "hi": iv[2], "n": iv[3], "per_seed": seeds,
                                "positive_every_seed": all(v > 0 for v in seeds), "ci_excludes_zero_above": iv[1] > 0}
    raw, norm, logit = out["scales"]["raw"], out["scales"]["norm"], out["scales"]["logit"]
    signs = {raw["mean"] > 0, norm["mean"] > 0, logit["mean"] > 0}
    if len(signs) > 1:
        out.update(status="NOT CLAIMED", why="the sign of the interaction differs between scales (scale-dependent)")
    elif raw["mean"] <= 0:
        out.update(status="REFUTED", why="the interaction is not positive on any scale")
    elif all(out["scales"][k]["positive_every_seed"] and out["scales"][k]["ci_excludes_zero_above"] for k in ("raw", "norm")) and logit["positive_every_seed"]:
        out.update(status="SUPPORTED", why="positive in every confirmatory seed, interval above 0 on the raw and normalised scales, logit agrees")
    else:
        out.update(status="UNRESOLVED", why="positive on average on every scale but not in every seed or the interval reaches 0")
    return out


def ha_prime(summary):
    inter = summary.get("interaction", {})
    a, b = inter.get("7 bits", {}).get("raw", {}).get("exploratory s0-1"), inter.get(TARGET, {}).get("raw", {}).get("exploratory s0-1")
    if not a or not b:
        return {"status": "INCOMPLETE", "why": "no seeds 0-1 estimate for the 7-bit code or for V = 128"}
    if b[0] <= 0:
        return {"status": "UNDEFINED", "why": "I(V=128) <= 0 on seeds 0-1, the ratio has no meaning", "i7": a[0], "i128": b[0]}
    ratio = a[0] / b[0]
    status = "CAPACITY-LIKE" if ratio >= 0.5 else ("FORMAT-LIKE" if ratio <= 0.33 else "UNRESOLVED")
    per7 = inter["7 bits"].get("per_seed", {}).get("raw", {})
    per128 = inter[TARGET].get("per_seed", {}).get("raw", {})
    return {"status": status, "ratio": ratio, "i7": a[0], "i128": b[0], "n_seeds": [a[3], b[3]],
            "per_seed_ratio": {k: per7[k] / per128[k] for k in per7 if k in per128 and per128[k] > 0 and int(k) < 2}}


def hb(summary):
    strict = summary.get("selection_strict", {})
    chans = {k: v for k, v in strict.items() if k in ("one-hot V=4", TARGET)}
    if not chans:
        return {"status": "INCOMPLETE", "why": "no strict-tier word information (needs crop seeds 2-4 for V = 4 and V = 128)"}
    rows = {}
    for k, v in chans.items():
        qual = v["spearman"] > 0.5 and v["d_class"] < 0
        rows[k] = {"spearman": v["spearman"], "d_class": v["d_class"], "n": v["n"], "qualifies": qual,
                   "backbone_probes_rise": v["d_probe"]["perm6"] > 0 and v["d_probe"]["bright3"] > 0, "d_probe": v["d_probe"]}
    n_ok = sum(r["qualifies"] for r in rows.values())
    if n_ok >= 2:
        status = "SUPPORTED"
    elif n_ok == 1:
        status = "PARTIAL"
    elif all(r["spearman"] < 0.2 for r in rows.values()) or all(r["d_class"] >= 0 for r in rows.values()):
        status = "REFUTED"
    else:
        status = "UNRESOLVED"
    return {"status": status, "n_channels_qualifying": n_ok, "channels": rows,
            "all_seeds_tier": {k: {"spearman": v["spearman"], "d_class": v["d_class"], "n": v["n"]} for k, v in summary.get("selection_all", {}).items()}}


def decide(summary):
    a, p, b = ha(summary), ha_prime(summary), hb(summary)
    if "INCOMPLETE" in (a["status"], b["status"]):
        gate = "INCOMPLETE"
    elif a["status"] == "SUPPORTED" and b.get("n_channels_qualifying", 0) >= 1:
        gate = "EXTEND"
    else:
        gate = "STOP"
    claims = []
    if a["status"] == "SUPPORTED":
        claims.append("an augmentation interaction exists for the one-hot channel V = 128, on three scales")
    if b["status"] == "SUPPORTED":
        claims.append("the change in what the word says follows the change in what the views share (selection), with the class information falling")
    if p["status"] in ("CAPACITY-LIKE", "FORMAT-LIKE"):
        claims.append("the interaction is %s (7 bits against V = 128, two seeds)" % p["status"].lower())
    return {"HA": a, "HA_prime": p, "HB": b, "gate": gate, "may_claim": claims,
            "never_claim": ["a new principle (InfoMin, feature suppression and shortcut learning are prior work)", "an exact mutual information (InfoNCE is a critic-dependent lower bound)"]}


def report(v):
    L = ["PRE-REGISTERED GATE (mechanical application of the rules in REPORT_NOTES.md)", ""]
    a = v["HA"]
    L.append("HA  interaction at V = 128, confirmatory seeds 2-4: %s  (%s)" % (a["status"], a.get("why", "")))
    for scale, d in a.get("scales", {}).items():
        L.append("      %-6s mean %+.3f  95%% interval [%+.3f, %+.3f]  n=%d  per seed %s" % (scale, d["mean"], d["lo"], d["hi"], d["n"], " ".join("%+.3f" % x for x in d["per_seed"])))
    p = v["HA_prime"]
    L.append("HA' capacity or format (seeds 0-1, raw): %s%s" % (p["status"], ("  ratio I(7 bits)/I(V=128) = %.2f  (I7 %+.1f, I128 %+.1f)" % (p["ratio"], p["i7"], p["i128"])) if "ratio" in p else "  (%s)" % p.get("why", "")))
    b = v["HB"]
    L.append("HB  selection against degradation (strict tier, seeds 2-4, channels V = 4 and V = 128): %s  (qualifying channels: %s)" % (b["status"], b.get("n_channels_qualifying", "-")))
    for k, r in b.get("channels", {}).items():
        L.append("      %-14s Spearman(Delta S, Delta C) %+.2f  Delta C(class) %+.3f bits  qualifies: %-5s  backbone perm6 %+.3f bright3 %+.3f (rise: %s)" % (
            k, r["spearman"], r["d_class"], r["qualifies"], r["d_probe"]["perm6"], r["d_probe"]["bright3"], r["backbone_probes_rise"]))
    for k, r in b.get("all_seeds_tier", {}).items():
        L.append("      [all seeds, exploratory] %-14s Spearman %+.2f  Delta C(class) %+.3f  n=%s" % (k, r["spearman"], r["d_class"], r["n"]))
    L.append("")
    L.append("GATE: %s" % v["gate"])
    L.append({"EXTEND": "  -> one intermediate capacity under crop-only and more seeds (a justified plan first if it exceeds the budget).",
              "STOP": "  -> report a negative or mixed result; run nothing further.",
              "INCOMPLETE": "  -> data missing (see above); no decision."}[v["gate"]])
    L.append("May claim: " + ("; ".join(v["may_claim"]) if v["may_claim"] else "nothing beyond the descriptive cells"))
    L.append("Never claim: " + "; ".join(v["never_claim"]))
    return "\n".join(L)


def main():
    summary = json.load(open(os.path.join(CORE, "core_summary.json")))
    v = decide(summary)
    json.dump(v, open(os.path.join(CORE, "gate_verdict.json"), "w"), indent=1, default=float)
    text = report(v)
    open(os.path.join(CORE, "gate_report.txt"), "w").write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()

"""Block BC of the pre-registration (report/REPORT_NOTES.md, "Pre-registration, block BC"), applied mechanically: is the backbone's selection capacity-dependent?

    python bc_gate.py [--root DIR] > runs_core/bc_report.txt          # also writes runs_core/bc_verdict.json

rho(c) = Spearman over the nine attributes between the change of the model-free shared bits (crop-only minus full, view_shared_info.json) and the change of the backbone's linear-probe
bits (crop-only minus full, backbone_probes.json; seed means) for channel c: V128 (seen: 0.33), V2048, 128 bits, continuous (seen: 0.80); 7 bits reported.  The share of saturation is
max(change of saturation, 0) / sum over the attributes of max(change, 0).
  BC1  rho(V2048) > rho(V128) and rho(128 bits) > rho(V2048).
  BC2  rho(128 bits) >= 0.6.
  BC3  saturation share: V128 > V2048 > 128 bits >= continuous.
"""
import argparse
import json
import os

import numpy as np

from exchange_analysis import jload, spearman

HERE = os.path.dirname(os.path.abspath(__file__))
ATTRS = ["mean_r", "mean_g", "mean_b", "brightness", "contrast", "saturation", "edges", "top_minus_bottom", "left_minus_right"]
CHANNELS = {"V128": ("V128", "crop_V128", 5, 5), "V2048": ("V2048", "crop_V2048", 5, 2), "7 bits": ("sigk7", "crop_sigk7", 2, 2), "128 bits": ("sigk128", "crop_sigk128", 2, 2), "continuous": ("cont", "crop_cont", 5, 5)}
CHANNELS5 = {"V128": ("V128", "crop_V128", 5, 5), "V2048": ("V2048", "crop_V2048", 5, 5), "7 bits": ("sigk7", "crop_sigk7", 5, 5), "128 bits": ("sigk128", "crop_sigk128", 5, 5), "continuous": ("cont", "crop_cont", 5, 5)}   # after block G: the same rules with five seeds in every cell
RHO_WIDE = 0.6


def bits(root, prefix, n):
    out = []
    for s in range(n):
        b = jload(os.path.join(root, "runs_core", "%s_s%d" % (prefix, s), "backbone_probes.json"))
        if b:
            out.append(np.array([b["attr"][a]["bits"] for a in ATTRS]))
    return out


def decide(root, channels=None):
    channels = CHANNELS if channels is None else channels
    sv = jload(os.path.join(root, "runs_core", "view_shared_info.json"))
    if not sv:
        return {"BC1": {"status": "INCOMPLETE", "why": "view_shared_info.json missing"}, "BC2": {"status": "INCOMPLETE", "why": "-"}, "BC3": {"status": "INCOMPLETE", "why": "-"}, "may_claim": [], "never_claim": []}
    dS = np.array([sv["policies"]["crop"][a]["shared_bits"] - sv["policies"]["full"][a]["shared_bits"] for a in ATTRS])
    res, miss = {}, []
    for lab, (fp, cp, nf, nc) in channels.items():
        f, c = bits(root, fp, nf), bits(root, cp, nc)
        if len(f) < nf or len(c) < nc:
            miss.append("%s (%d of %d full, %d of %d crop-only)" % (lab, len(f), nf, len(c), nc))
            continue
        d = np.mean(c, axis=0) - np.mean(f, axis=0)
        pos = np.maximum(d, 0)
        res[lab] = {"rho": spearman(dS, d), "per_seed_rho": [spearman(dS, ci - np.mean(f, axis=0)) for ci in c], "saturation_share": float(pos[ATTRS.index("saturation")] / pos.sum()) if pos.sum() > 0 else float("nan"),
                    "delta_bits": dict(zip(ATTRS, d.tolist()))}
    v = {"channels": res}
    if miss:
        v.update({h: {"status": "INCOMPLETE", "why": "too few probed runs: %s" % ", ".join(miss)} for h in ("BC1", "BC2", "BC3")})
        v["may_claim"], v["never_claim"] = [], []
        return v
    r = {k: x["rho"] for k, x in res.items()}
    sh = {k: x["saturation_share"] for k, x in res.items()}
    v["BC1"] = {"status": "SUPPORTED" if r["V2048"] > r["V128"] and r["128 bits"] > r["V2048"] else "REFUTED", "rho": r}
    v["BC2"] = {"status": "SUPPORTED" if r["128 bits"] >= RHO_WIDE else "REFUTED", "rho_128_bits": r["128 bits"], "needed": RHO_WIDE}
    v["BC3"] = {"status": "SUPPORTED" if sh["V128"] > sh["V2048"] > sh["128 bits"] >= sh["continuous"] else "REFUTED", "saturation_share": sh}
    claims = []
    if v["BC1"]["status"] == "SUPPORTED" and v["BC2"]["status"] == "SUPPORTED":
        claims.append("the backbone's selection of what the views share grows with channel capacity: from one winner (narrow) to a graded retention (wide)")
    if v["BC3"]["status"] == "SUPPORTED":
        claims.append("the share of the single most shareable attribute (saturation) in the backbone's gain falls as the channel widens")
    v["may_claim"] = claims
    v["never_claim"] = ["a capacity law (four channels)", "that the nine coarse attributes capture everything that becomes shareable (they miss the layout information)", "a new principle"]
    return v


def report(v):
    L = ["BLOCK BC OF THE PRE-REGISTRATION (is the backbone's selection capacity-dependent?), applied mechanically", ""]
    for k, title in (("BC1", "rho rises with capacity: V128 < V2048 < 128 bits"), ("BC2", "rho(128 bits) >= %.1f" % RHO_WIDE), ("BC3", "saturation share falls with capacity: V128 > V2048 > 128 bits >= continuous")):
        d = v[k]
        extra = "  ".join("%s %s" % (kk, json.dumps({a: round(b, 3) for a, b in vv.items()}) if isinstance(vv, dict) else ("%.3f" % vv if isinstance(vv, float) else vv)) for kk, vv in d.items() if kk not in ("status", "why"))
        L.append("%s  %s: %s%s%s" % (k, title, d["status"], ("  (%s)" % d["why"]) if "why" in d else "", ("  [" + extra + "]") if extra else ""))
    for lab, x in v.get("channels", {}).items():
        L.append("  %-11s rho %+.2f  per seed %s  saturation share %.2f" % (lab, x["rho"], " ".join("%+.2f" % q for q in x["per_seed_rho"]), x["saturation_share"]))
    L += ["", "May claim: " + ("; ".join(v["may_claim"]) if v["may_claim"] else "nothing from block BC beyond the descriptive table"), "Never claim: " + "; ".join(v["never_claim"])]
    return "\n".join(L)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=HERE)
    p.add_argument("--seeds5", action="store_true", help="the same rules with five seeds in every cell (after block G); writes bc5_verdict.json instead of bc_verdict.json")
    args = p.parse_args()
    v = decide(args.root, CHANNELS5 if args.seeds5 else CHANNELS)
    core = os.path.join(args.root, "runs_core")
    out = os.path.join(core, "bc5_verdict.json" if args.seeds5 else "bc_verdict.json")
    incomplete = all(v[k]["status"] == "INCOMPLETE" for k in ("BC1", "BC2", "BC3"))
    if os.path.isdir(core) and incomplete and os.path.exists(out):
        print("NOT overwriting %s: the runs needed are missing here (run this where the backbone_probes.json files are)" % out)
    elif os.path.isdir(core):
        json.dump(v, open(out, "w"), indent=1, default=float)
    print(report(v))


if __name__ == "__main__":
    main()

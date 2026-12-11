"""Block LG of the pre-registration (report/REPORT_NOTES.md, "Pre-registration, block LG"), applied mechanically to the longitudinal runs.

    python lg_gate.py [--root DIR] > runs_core/lg_report.txt          # also writes runs_core/lg_verdict.json

Inputs per run: runs_core/stability/<run>.json (stability_audit.py at the snapshots EPOCHS), runs_core/stability/lg_pairs_<run>.json (lg_pairs.py), runs/<run>/{args.json, readouts.json, metrics.csv}.
References: V128_s0-2 and crop_V128_s0-2 (block CB's w = 0.01 cells), floor_s0-4 (untrained backbones).  A run whose audit failed the clean-game check is left out of every rule that needs its audit (the rule
is then INCOMPLETE); the final probe of LG7 is the registered one (readouts.json), the probe at epoch 50 the audit's.  The gate stops on a run whose stored arguments are not those of its arm, and refuses to
overwrite a verdict file when a rule that had a verdict in it would become INCOMPLETE.
  LG0 replication (prerequisite of the reading of CB's references): FF and CC with the current trainer against V128_s0-2 and crop_V128_s0-2: |difference of the mean probes| <= 1.0 point and |difference of the
      mean symbols used| <= 5, under both policies.
  LG1 / LG2 consecutive epochs in the middle of the first half: mean ARI(code at 25, code at 26) <= 0.5 in FFr (LG1) and in CCr (LG2).
  LG3 a filled codebook does not settle either: full policy, balance 0.3: mean ARI(code at 50, final code) <= 0.3.
  LG4 the count is the first half's: (a) in FCr and in CFr the mean |used(final) - used(50)| <= 3; (b) used(FCr) - used(CCr) at the end >= 10, lower end of the paired 95% t interval above 0.
  LG5 the content is rewritten, full to crop: in FCr the saturation information of the code rises from epoch 50 to the end by >= 0.15 bit on average (lower end above 0), and the same difference minus FFr's
      (paired by seed) is >= 0.15 (lower end above 0).
  LG6 the content is rewritten, crop to full: in CFr it falls by >= 0.10 bit (upper end below 0), and the difference minus CCr's is <= -0.10 (upper end below 0).
  LG7 recovery within the same runs: in CFr the probe rises from epoch 50 to the end by >= 5 points (lower end above 0), and the mean final probe is >= 5 points above the mean untrained probe.
"""
import argparse
import csv
import json
import math
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SEEDS_C = (5, 6, 7, 8, 9)
SEEDS_K = (0, 1, 2)
CURR = {"FFr": ("full", "full"), "CCr": ("crop", "crop"), "FCr": ("full", "crop"), "CFr": ("crop", "full")}
CONST = {"FF": ("full", 0.01), "CC": ("crop", 0.01), "full_b0.3": ("full", 0.3)}
REFS = {"FF": "V128_s%d", "CC": "crop_V128_s%d"}
SAVE = "4,10,25,26,40,49,50,51,52,55,60,75,76,90,98,99"
EPOCHS = ("0", "4", "10", "25", "26", "40", "49", "50", "51", "52", "55", "60", "75", "76", "90", "98", "99", "final")
RULES = ("LG0", "LG1", "LG2", "LG3", "LG4", "LG5", "LG6", "LG7")
T975 = {2: 12.706204736, 3: 4.30265273, 4: 3.182446305, 5: 2.776445105}
PROBE_TOL, USED_TOL, CHURN_MAX, FILLED_MAX, COUNT_KEEP, COUNT_GAP, SAT_UP, SAT_DOWN, REC_MIN = 1.0, 5.0, 0.5, 0.3, 3.0, 10.0, 0.15, -0.10, 5.0


def name(arm, s):
    return "lg_V128_%s_s%d" % (arm, s)


def jload(p):
    try:
        return json.load(open(p))
    except (OSError, ValueError):
        return None


def interval(x):
    x = np.asarray(x, float)
    m = float(x.mean())
    h = T975[len(x)] * x.std(ddof=1) / math.sqrt(len(x))
    return m, float(m - h), float(m + h)


def check_args(root, arm, s):
    a = jload(os.path.join(root, "runs", name(arm, s), "args.json"))
    if a is None:
        return False
    want = {"mode": "discrete", "vocab": 128, "emit": "argmax", "tau": 1.0, "balance_mode": "all", "epochs": 100, "seed": s, "save_epochs": SAVE}
    if arm in CURR:
        want.update(aug=CURR[arm][0], aug_to=CURR[arm][1], aug_switch=50, lr_restart=1, balance=0.01)
    else:
        want.update(aug=CONST[arm][0], balance=CONST[arm][1])
    bad = {k: (a.get(k), v) for k, v in want.items() if a.get(k) != v}
    if arm not in CURR and a.get("aug_to"):
        bad["aug_to"] = (a.get("aug_to"), "none")
    if bad:
        raise SystemExit("lg_gate: stored arguments of %s differ from its arm: %s" % (name(arm, s), bad))
    return True


def audit(root, arm, s):
    """the audit of a run, or None when it is missing or its clean-game check failed at some checkpoint"""
    d = jload(os.path.join(root, "runs_core", "stability", name(arm, s) + ".json"))
    if d is None or any(e not in d.get("per_checkpoint", {}) for e in EPOCHS if e != "0"):
        return None
    if any(abs(v) > 0.005 for k, v in (d.get("pipeline_checks") or {}).items() if k.startswith("game")):
        return None
    return d


def pairs(root, arm, s):
    return jload(os.path.join(root, "runs_core", "stability", "lg_pairs_%s.json" % name(arm, s)))


def final_probe(root, run):
    r = jload(os.path.join(root, "runs", run, "readouts.json"))
    return None if r is None else 100.0 * r["sender"]["linear"]["acc"]


def last_used(root, run):
    try:
        rows = [x for x in csv.DictReader(open(os.path.join(root, "runs", run, "metrics.csv"))) if x.get("used")]
    except OSError:
        return None
    return float(rows[-1]["used"]) if rows and rows[-1]["epoch"] == "99" else None


def ck(d, e, *keys):
    v = d["per_checkpoint"][e]
    for k in keys:
        v = v[k]
    return v


def inc(why):
    return {"status": "INCOMPLETE", "why": why}


def status(ok, **extra):
    return dict({"status": "SUPPORTED" if ok else "REFUTED"}, **extra)


def per_seed(root, arm, seeds, fn):
    """[fn(audit, pairs, seed)] over the seeds, or None when one is unavailable"""
    out = []
    for s in seeds:
        if not check_args(root, arm, s):
            return None
        a, p = audit(root, arm, s), pairs(root, arm, s)
        if a is None or p is None:
            return None
        out.append(fn(a, p, s))
    return out


def decide(root):
    v = {}
    # LG0
    rep = {}
    for arm in ("FF", "CC"):
        new = [(final_probe(root, name(arm, s)), last_used(root, name(arm, s))) if check_args(root, arm, s) else (None, None) for s in SEEDS_K]
        old = [(final_probe(root, REFS[arm] % s), last_used(root, REFS[arm] % s)) for s in SEEDS_K]
        if any(x is None for pr in new + old for x in pr):
            rep = None
            break
        rep[arm] = {"probe_diff": float(np.mean([x[0] for x in new]) - np.mean([x[0] for x in old])), "used_diff": float(np.mean([x[1] for x in new]) - np.mean([x[1] for x in old]))}
    v["LG0"] = inc("a replication or reference run is missing") if rep is None else status(
        all(abs(r["probe_diff"]) <= PROBE_TOL and abs(r["used_diff"]) <= USED_TOL for r in rep.values()), cells=rep)
    # LG1-LG3
    for rule, arm, seeds, key, thr in (("LG1", "FFr", SEEDS_C, "25-26", CHURN_MAX), ("LG2", "CCr", SEEDS_C, "25-26", CHURN_MAX), ("LG3", "full_b0.3", SEEDS_K, "50-final", FILLED_MAX)):
        x = per_seed(root, arm, seeds, lambda a, p, s: p[key]["ari"])
        if x is None:
            v[rule] = inc("a run of %s is missing" % arm)
        else:
            m, lo, hi = interval(x)
            v[rule] = status(m <= thr, mean=m, ci95=[lo, hi], per_seed=x, threshold=thr)
    # LG4
    keep = {arm: per_seed(root, arm, SEEDS_C, lambda a, p, s: abs(ck(a, "final", "used") - ck(a, "50", "used"))) for arm in ("FCr", "CFr")}
    fc = per_seed(root, "FCr", SEEDS_C, lambda a, p, s: ck(a, "final", "used"))
    cc = per_seed(root, "CCr", SEEDS_C, lambda a, p, s: ck(a, "final", "used"))
    if any(k is None for k in keep.values()) or fc is None or cc is None:
        v["LG4"] = inc("a run of FCr, CFr or CCr is missing")
    else:
        gm, glo, ghi = interval(np.array(fc, float) - np.array(cc, float))
        v["LG4"] = status(all(np.mean(k) <= COUNT_KEEP for k in keep.values()) and gm >= COUNT_GAP and glo > 0,
                          change={a: [float(x) for x in k] for a, k in keep.items()}, gap_mean=gm, gap_ci95=[glo, ghi])
    # LG5, LG6
    sat = lambda a, p, s: ck(a, "final", "excess_mi_bits", "saturation") - ck(a, "50", "excess_mi_bits", "saturation")
    for rule, arm, ctrl, thr, sign in (("LG5", "FCr", "FFr", SAT_UP, 1), ("LG6", "CFr", "CCr", SAT_DOWN, -1)):
        d, c = per_seed(root, arm, SEEDS_C, sat), per_seed(root, ctrl, SEEDS_C, sat)
        if d is None or c is None:
            v[rule] = inc("a run of %s or %s is missing" % (arm, ctrl))
        else:
            wm, wlo, whi = interval(d)
            dm, dlo, dhi = interval(np.array(d) - np.array(c))
            if sign > 0:
                ok = wm >= thr and wlo > 0 and dm >= thr and dlo > 0
            else:
                ok = wm <= thr and whi < 0 and dm <= thr and dhi < 0
            v[rule] = status(ok, within=wm, within_ci95=[wlo, whi], did=dm, did_ci95=[dlo, dhi], within_per_seed=d, control_per_seed=c)
    # LG7
    d = per_seed(root, "CFr", SEEDS_C, lambda a, p, s: (None if final_probe(root, name("CFr", s)) is None else final_probe(root, name("CFr", s)) - 100.0 * ck(a, "50", "probe", "linear_acc")))
    fin = [final_probe(root, name("CFr", s)) for s in SEEDS_C]
    fl = [final_probe(root, "floor_s%d" % s) for s in range(5)]
    if d is None or any(x is None for x in d + fin + fl):
        v["LG7"] = inc("a CFr run or an untrained read-out is missing")
    else:
        m, lo, hi = interval(d)
        above = float(np.mean(fin) - np.mean(fl))
        v["LG7"] = status(m >= REC_MIN and lo > 0 and above >= REC_MIN, rise=m, rise_ci95=[lo, hi], above_untrained=above, per_seed=d)
    v["may_claim"], v["never_claim"] = claims(v), ["anything beyond CIFAR-10, one word of V = 128, this recipe, 100 epochs and a switch at epoch 50", "a mechanism", "that saturation is the only content that moves",
                                                   "that the count and the content are controlled by separate causes in general", "anything about the continuous message or about other alphabet sizes"]
    return v


def claims(v):
    st = {k: v[k]["status"] for k in RULES}
    out = []
    if st["LG0"] == "SUPPORTED":
        out.append("the current trainer reproduces block CB's reference cells (w = 0.01)")
    elif st["LG0"] == "REFUTED":
        out.append("LG0 refuted: the current trainer does not reproduce CB's w = 0.01 reference cells within the margins; CB's comparison must be redone with new reference runs")
    if st["LG1"] == "SUPPORTED" and st["LG2"] == "SUPPORTED":
        out.append("mid-training, the assignment of images to symbols changes substantially from one epoch to the next (ARI at most 0.5) under both policies")
    elif "REFUTED" in (st["LG1"], st["LG2"]):
        out.append("consecutive epochs agree more than 0.5 (ARI) under at least one policy: report the values; the churn seen between distant snapshots is then partly slow drift")
    if st["LG3"] == "SUPPORTED":
        out.append("a filled codebook does not settle either (ARI between epoch 50 and the end at most 0.3)")
    if st["LG4"] == "SUPPORTED" and st["LG5"] == "SUPPORTED" and st["LG6"] == "SUPPORTED":
        out.append("within the same runs, switching the augmentation rewrites what the word encodes about saturation while the number of symbols in use stays what the first half set")
    else:
        for r, txt in (("LG4", "the count"), ("LG5", "the rewriting from full to crop"), ("LG6", "the rewriting from crop to full")):
            if st[r] == "REFUTED":
                out.append("%s refuted: no claim about %s" % (r, txt))
    if st["LG7"] == "SUPPORTED":
        out.append("after switching crop-and-flip to the full augmentation the same runs recover class accessibility well above the untrained backbone")
    elif st["LG7"] == "REFUTED":
        out.append("LG7 refuted: no claim of recovery after the switch")
    return out


def report(v):
    short = lambda d: json.dumps({k: x for k, x in d.items() if k != "status"})
    out = ["BLOCK LG OF THE PRE-REGISTRATION (longitudinal: does the code settle, and what does a switch of the augmentation rewrite?), applied mechanically", ""]
    out += ["%s: %s  %s" % (k, v[k]["status"], short(v[k])) for k in RULES]
    out += ["", "May claim: " + ("; ".join(v["may_claim"]) if v["may_claim"] else "nothing beyond the descriptive tables"), "Never claim: " + "; ".join(v["never_claim"])]
    return "\n".join(out)


def write_verdict(root, v):
    path = os.path.join(root, "runs_core", "lg_verdict.json")
    old = jload(path)
    lost = [] if old is None else [k for k in RULES if old.get(k, {}).get("status") in ("SUPPORTED", "REFUTED") and v[k]["status"] == "INCOMPLETE"]
    if lost:
        print("not overwriting lg_verdict.json: %s had a verdict that this call cannot reproduce (INCOMPLETE)" % ", ".join(lost))
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(v, open(path, "w"), indent=1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=HERE)
    args = p.parse_args()
    v = decide(args.root)
    write_verdict(args.root, v)
    print(report(v))


if __name__ == "__main__":
    main()

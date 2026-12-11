"""Block XT of the pre-registration (report/REPORT_NOTES.md, "Pre-registration, block XT"), applied mechanically.      python xt_gate.py [--root DIR] > runs_core/xt_report.txt     # also writes runs_core/xt_verdict.json

Cross-time play within the runs of block LG: the words a Sender used at snapshot a (the audit's clean-image symbols) are played to the Receiver of snapshot b of the same run.  Input:
runs_core/stability/xt_raw.npz (xt_export.py raw): the three candidate partitions, the symbols after epochs 25, 26, 50, 99 and at the end, and for the listeners after epoch 26 and at the end the normalised image
representations, the normalised symbol embeddings and the audit's clean-game accuracy.
X(a->b) is the accuracy of Sender a with Receiver b, W(b) = X(b->b), c = 1/128.  Intelligibility kappa(a->b) = (X(a->b) - c) / (W(b) - c): 1 = as well understood as the listener's own speaker, 0 = chance.
kappa_changed(a->b): the same ratio on the trials whose target image has a different symbol at a and at b (the denominator is the listener's own speaker on those images).  Translated play: every symbol of a is
first replaced by the symbol of the translation's target speaker that it most often shares images with (kappa_T).
  XT0  pipeline (prerequisite): in every run and for both listeners, |W(b) recomputed - the audit's clean-game accuracy| <= 0.002.  A failure voids XT1-XT5.
  XT1  in each of the six arms at balance weight 0.01, the arm's mean kappa_changed(25->26) is >= 0.25 (the next epoch's Receiver understands part of the words that changed).
  XT2  in each of the six arms, the arm's mean kappa_changed(25->26) is <= 0.75 (but not as well as its own speaker's words).
  XT3  in each of the six arms, the arm's mean kappa(99->final) is >= 0.9 (the last epoch's changes cost the Receiver little).
  XT4  in each of the six arms, the arm's mean kappa(25->final) is <= 0.25 (the final Receiver barely understands the epoch-25 Sender as it spoke).
  XT5  over the 26 runs at weight 0.01: the mean of kappa_T(25->final) minus the strangers' floor is >= 0.05 with the lower end of its 95% t interval above 0.  The floor of a run r is the mean over the other
       seeds s of the same arm of the translated play of the epoch-25 symbols of run s to the final Receiver of r (translation fitted between those symbols and r's final symbols).  (Runs of an arm share their
       strangers, so the interval is approximate.)
Descriptive (XT-D): per arm the quantities above, the share of images that keep their symbol, kappa(50->final), kappa_T(50->final), kappa(26->final) and the run at weight 0.3.
A rule with a missing input, or with a denominator at or below 0.005, is INCOMPLETE; the gate refuses to overwrite a complete verdict file with an all-INCOMPLETE one.
"""
import argparse
import os

import numpy as np
from scipy.stats import t as student_t

import synthx_lib as L

HERE = os.path.dirname(os.path.abspath(__file__))
ARMS = {"FFr": range(5, 10), "CCr": range(5, 10), "FCr": range(5, 10), "CFr": range(5, 10), "FF": range(3), "CC": range(3), "full_b0.3": range(3)}
MAIN = ("FFr", "CCr", "FCr", "CFr", "FF", "CC")                    # the six arms at balance weight 0.01
N_CAND, N_SYM, CHANCE = 128, 128, 1.0 / 128
PIPE_TOL, CH_LOW, CH_HIGH, LAST_MIN, FAR_MAX, KIN_MIN, MIN_DEN = 0.002, 0.25, 0.75, 0.9, 0.25, 0.05, 0.005
RULES = ["XT0", "XT1", "XT2", "XT3", "XT4", "XT5"]


def run_name(arm, s):
    return "lg_V128_%s_s%d" % (arm, s)


def hits(msg, z, perms):
    """per-image hits and trials: image i's message against the candidates of its block, in each partition"""
    n = len(msg)
    hit, trial = np.zeros(n), np.zeros(n)
    for p in perms:
        idx = p.reshape(-1, N_CAND)
        pred = np.matmul(msg[idx], z[idx].transpose(0, 2, 1)).argmax(2)
        np.add.at(hit, idx.ravel(), (pred == np.arange(N_CAND)).ravel())
        np.add.at(trial, idx.ravel(), 1)
    return hit, trial


def rate(h, mask=None):
    hit, trial = h
    if mask is not None:
        hit, trial = hit[mask], trial[mask]
    return float(hit.sum() / trial.sum()) if trial.sum() > 0 else float("nan")


def translate(sa, sb):
    table = np.zeros((N_SYM, N_SYM))
    np.add.at(table, (sa, sb), 1)
    return table.argmax(1)


def kappa(x, w):
    return (x - CHANCE) / (w - CHANCE) if w - CHANCE > MIN_DEN else float("nan")


def load_listener(z, run, b):
    zb = z["%s:z:%s" % (run, b)].astype(np.float64)
    zb /= np.linalg.norm(zb, axis=1, keepdims=True)
    return zb, z["%s:E:%s" % (run, b)].astype(np.float64)


def codes(z, run, a):
    return z["%s:codes:%s" % (run, a)].astype(np.int64)


def run_stats(z, run):
    """every per-run quantity of the rules and of XT-D (the strangers' floor is added by decide)"""
    perms = z["perms"].astype(np.int64)
    heard = {b: load_listener(z, run, b) for b in ("26", "final")}
    c = {a: codes(z, run, a) for a in ("25", "26", "50", "99", "final")}

    def play(words, b):
        zb, Eb = heard[b]
        return hits(Eb[:, words].T, zb, perms)

    out = {"W": {}, "pipeline_diff": {}}
    own = {}
    for b in ("26", "final"):
        own[b] = play(c[b], b)
        out["W"][b] = rate(own[b])
        out["pipeline_diff"][b] = out["W"][b] - float(z["%s:audit_acc:%s" % (run, b)])
    for a, b in (("25", "26"), ("99", "final"), ("25", "final"), ("26", "final"), ("50", "final")):
        h = play(c[a], b)
        changed = c[a] != c[b]
        key = "%s-%s" % (a, b)
        out["kept_" + key] = float((~changed).mean())
        out["kappa_" + key] = kappa(rate(h), out["W"][b])
        out["kappa_changed_" + key] = kappa(rate(h, changed), rate(own[b], changed))
        out["kappa_T_" + key] = kappa(rate(play(translate(c[a], c[b])[c[a]], b)), out["W"][b])
    return out


def floor_of(z, arm, s, W_final):
    """the strangers' floor: other seeds of the arm speak with their epoch-25 symbols, translated into this run's final symbols"""
    perms = z["perms"].astype(np.int64)
    run = run_name(arm, s)
    zf, Ef = load_listener(z, run, "final")
    own = codes(z, run, "final")
    vals = []
    for other in ARMS[arm]:
        if other == s:
            continue
        theirs = codes(z, run_name(arm, other), "25")
        words = translate(theirs, own)[theirs]
        vals.append(kappa(rate(hits(Ef[:, words].T, zf, perms)), W_final))
    return float(np.mean(vals))


def finite(xs):
    return all(np.isfinite(x) for x in xs)


def arm_rule(per, key, ok):
    means = {a: float(np.mean([per[run_name(a, s)][key] for s in ARMS[a]])) for a in MAIN}
    if not finite(means.values()):
        return L.inc("a denominator of %s is at or below %.3f" % (key, MIN_DEN))
    return {"status": "SUPPORTED" if all(ok(m) for m in means.values()) else "REFUTED", "arm_means": means,
            "per_run": {run_name(a, s): per[run_name(a, s)][key] for a in MAIN for s in ARMS[a]}}


def decide(root):
    v = {}
    path = os.path.join(root, "runs_core", "stability", "xt_raw.npz")
    z = np.load(path, allow_pickle=False) if os.path.exists(path) else None
    runs = [run_name(a, s) for a, ss in ARMS.items() for s in ss]
    need = ["%s:%s" % (r, k) for r in runs for k in ["codes:%s" % a for a in ("25", "26", "50", "99", "final")] + ["%s:%s" % (t, b) for t in ("z", "E", "audit_acc") for b in ("26", "final")]]
    if z is None or "perms" not in z.files or any(k not in z.files for k in need):
        for k in RULES:
            v[k] = L.inc("the raw export is missing or incomplete")
        v["XT-D"] = {"status": "DESCRIPTIVE", "runs": {}, "arms": {}}
        v["may_claim"], v["never_claim"] = [], never()
        return v
    per = {r: run_stats(z, r) for r in runs}
    for a, ss in ARMS.items():
        for s in ss:
            per[run_name(a, s)]["floor_25-final"] = floor_of(z, a, s, per[run_name(a, s)]["W"]["final"])
    worst = max(abs(d) for r in runs for d in per[r]["pipeline_diff"].values())
    v["XT0"] = {"status": "SUPPORTED" if worst <= PIPE_TOL else "REFUTED", "largest_difference": float(worst), "tolerance": PIPE_TOL}
    if v["XT0"]["status"] != "SUPPORTED":
        for k in RULES[1:]:
            v[k] = {"status": "VOID", "why": "XT0 failed: the recomputed within-time game does not reproduce the audit's"}
    else:
        v["XT1"] = arm_rule(per, "kappa_changed_25-26", lambda m: m >= CH_LOW)
        v["XT2"] = arm_rule(per, "kappa_changed_25-26", lambda m: m <= CH_HIGH)
        v["XT3"] = arm_rule(per, "kappa_99-final", lambda m: m >= LAST_MIN)
        v["XT4"] = arm_rule(per, "kappa_25-final", lambda m: m <= FAR_MAX)
        main_runs = [run_name(a, s) for a in MAIN for s in ARMS[a]]
        d = [per[r]["kappa_T_25-final"] - per[r]["floor_25-final"] for r in main_runs]
        if not finite(d):
            v["XT5"] = L.inc("a denominator is at or below %.3f" % MIN_DEN)
        else:
            m = float(np.mean(d))
            h = float(student_t.ppf(0.975, len(d) - 1) * np.std(d, ddof=1) / np.sqrt(len(d)))
            v["XT5"] = {"status": "SUPPORTED" if (m >= KIN_MIN and m - h > 0) else "REFUTED", "mean": m, "ci95": [m - h, m + h], "n": len(d), "per_run": dict(zip(main_runs, d)), "threshold": KIN_MIN}
    arms = {a: {k: float(np.mean([per[run_name(a, s)][k] for s in ss])) for k in per[run_name(a, ss[0])] if k not in ("W", "pipeline_diff")} for a, ss in ARMS.items()}
    for a, ss in ARMS.items():
        for b in ("26", "final"):
            arms[a]["W_" + b] = float(np.mean([per[run_name(a, s)]["W"][b] for s in ss]))
    v["XT-D"] = {"status": "DESCRIPTIVE", "runs": per, "arms": arms}
    v["may_claim"], v["never_claim"] = claims(v), never()
    return v


def never():
    return ["that a Receiver understanding a word means that the word's meaning did not change (the Receiver may be tolerant)", "that a low literal intelligibility over long ranges means that the content is lost",
            "anything beyond CIFAR-10, one word of V = 128, the runs of block LG and this clean-image game", "a mechanism for the epoch-to-epoch changes"]


def claims(v):
    st = {k: v[k]["status"] for k in RULES}
    out = []
    if st["XT1"] == "SUPPORTED" and st["XT2"] == "SUPPORTED":
        out.append("the next epoch's Receiver understands part, but not all, of the words that changed from epoch 25 to 26: the change of the hard code is neither a harmless swap of synonyms nor wholly new to the Receiver")
    elif st["XT1"] == "REFUTED":
        out.append("in some arm the next epoch's Receiver understands less than a quarter of the changed words (relative to its own speaker): the churn is not harmless to the Receiver there")
    elif st["XT2"] == "REFUTED":
        out.append("in some arm the next epoch's Receiver understands the changed words nearly as well as its own speaker's: there the churn is largely harmless and the partition change overstates the change of the protocol")
    if st["XT3"] == "SUPPORTED":
        out.append("the symbols that still change in the last epoch cost the Receiver at most a tenth of its accuracy above chance in every arm")
    elif st["XT3"] == "REFUTED":
        out.append("in some arm even the last epoch's changes cost the Receiver more than a tenth of its accuracy above chance")
    if st["XT4"] == "SUPPORTED":
        out.append("the final Receiver understands the epoch-25 Sender at no more than a quarter of its own speaker's level above chance: the early convention is not kept as spoken")
    elif st["XT4"] == "REFUTED":
        out.append("in some arm the final Receiver still understands the epoch-25 Sender at more than a quarter of its own speaker's level above chance")
    if st["XT5"] == "SUPPORTED":
        out.append("after renaming the symbols, a run's final Receiver understands its own epoch-25 Sender better than the epoch-25 Sender of another run of the same arm: part of the early convention survives")
    elif st["XT5"] == "REFUTED":
        out.append("after renaming, a run's own epoch-25 Sender is not shown to be understood better than a stranger's: no continuity of the early convention is shown beyond what independent runs share")
    return out


def rules():
    return list(RULES)


def report(v):
    out = ["BLOCK XT OF THE PRE-REGISTRATION (cross-time play: does a later Receiver still understand an earlier Sender of its run?), applied mechanically", ""]
    for k in RULES:
        out.append("%s: %s  %s" % (k, v[k]["status"], L.short(v[k])))
    arms = v["XT-D"].get("arms") or {}
    if arms:
        cols = [("W_26", "W26"), ("W_final", "Wfin"), ("kept_25-26", "kept25-26"), ("kappa_25-26", "k25>26"), ("kappa_changed_25-26", "kch25>26"), ("kappa_99-final", "k99>fin"),
                ("kappa_changed_99-final", "kch99>fin"), ("kappa_25-final", "k25>fin"), ("kappa_T_25-final", "kT25>fin"), ("floor_25-final", "floor"), ("kappa_50-final", "k50>fin"),
                ("kappa_T_50-final", "kT50>fin"), ("kappa_26-final", "k26>fin")]
        out += ["", "XT-D, arm means (W: within-time game accuracy; kept: share of images with the same symbol; k: literal intelligibility; kch: on changed images; kT: translated)",
                "  %-10s " % "arm" + " ".join("%9s" % c[1] for c in cols)]
        for a in ARMS:
            out.append("  %-10s " % a + " ".join("%9.3f" % arms[a][c[0]] for c in cols))
    out += ["", "May claim: " + ("; ".join(v["may_claim"]) if v["may_claim"] else "nothing beyond the descriptive table"), "Never claim: " + "; ".join(v["never_claim"])]
    return "\n".join(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=HERE)
    args = p.parse_args()
    v = decide(args.root)
    L.write_verdict(args.root, "xt_verdict.json", v, rules())
    print(report(v))


if __name__ == "__main__":
    main()

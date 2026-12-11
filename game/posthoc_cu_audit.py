"""Independent audit of block CU (the augmentation curricula on CIFAR-10) and the post hoc readings that the audit calls for.  Every number is computed here from the stored files; nothing is imported from cu_gate.py.

    python posthoc_cu_audit.py > runs_core/posthoc_cu_audit.txt          (no GPU, no network)

(Corrections made after the first run of this script, 2026-11-26; section D was changed twice (the second time because its replacement, three times the largest constant jump, still depended on a typed multiplier): the first versions of the checks of sections D and E used thresholds that I had typed without looking at the size of the effects -- an absolute jump of 0.03 in section D,
which the full-to-crop direction cannot reach (the game of the one-word channel barely gets easier there), and a ratio of 1:5 in section E, which ignores that the hard message makes the same-seed trajectories diverge on the GPU
by about as much as two different seeds.  The criteria below compare with the constant-policy runs instead.  This is a diagnostic audit, not a registered test.)
A. provenance: the recorded arguments of the 13 curriculum runs against jobs_cu.txt and against the reference runs of the main sweep (what differs besides the augmentation fields);
B. integrity of metrics.csv: every epoch 0..99 exactly once, finite losses, and the learning-rate column identical to the reference run of the same seed at every epoch;
C. the switch in the training log (queue_cu.log): one 'epoch 50: augmentation policy X -> Y' line in the training section of every run, with the registered direction;
D. the switch in the data: the training accuracy at epochs 47-49 against 50-52 in the curriculum runs and in the constant-policy runs;
E. the first half: FC against FF and CF against CC, same seed, epochs 0-49 (and, as the opposite check, FC against CC);
F. the three registered rules recomputed from readouts.json and compared with cu_verdict.json;
G. post hoc: what the registered contrasts can and cannot say -- the ORDER at a fixed DOSE (FC against CF, both 50 + 50 epochs), the midpoint of the two constant policies, the retention shares, the game's own test accuracy.
"""
import csv
import json
import math
import os
import re

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776}
CURR = {"cu_V128_FC": ("full", "crop"), "cu_V128_CF": ("crop", "full"), "cu_cont_FC": ("full", "crop")}
SEEDS = {"cu_V128_FC": range(5), "cu_V128_CF": range(5), "cu_cont_FC": range(3)}
REF = {("V128", "full"): "V128", ("V128", "crop"): "crop_V128", ("cont", "full"): "cont", ("cont", "crop"): "crop_cont"}
KEYS = ("dataset", "mode", "vocab", "msg_dim", "seed", "epochs", "batch_size", "lr", "wd", "warmup", "tau", "temperature", "emit", "balance", "balance_mode", "head", "quant", "n_symbols", "views", "fast", "n_cand", "tag_bits")


def path(*p):
    return os.path.join(HERE, *p)


def jload(p):
    return json.load(open(p))


def metrics(run):
    return list(csv.DictReader(open(path("runs", run, "metrics.csv"))))


def probe(run):
    return 100.0 * jload(path("runs", run, "readouts.json"))["sender"]["linear"]["acc"]


def interval(x):
    x = np.asarray(x, float)
    n = len(x)
    h = T975[n - 1] * x.std(ddof=1) / math.sqrt(n)
    return x.mean(), x.mean() - h, x.mean() + h


def ch_of(name):
    return "cont" if "_cont_" in name else "V128"


def fmt(x, nd=2):
    return " ".join(("%+." + str(nd) + "f") % v for v in x)


def main():
    ok = True

    def flag(cond, msg):
        nonlocal ok
        if not cond:
            ok = False
            print("   !! " + msg)

    print("INDEPENDENT AUDIT OF BLOCK CU (computed from the stored files with code that does not import cu_gate.py)\n")
    runs = [("%s_s%d" % (c, s), c, s) for c in CURR for s in SEEDS[c]]

    print("A. Provenance: recorded arguments of the %d curriculum runs" % len(runs))
    jobs = {}
    for line in open(path("jobs_cu.txt")):
        if line.strip() and not line.startswith("#"):
            name, args = line.split(None, 1)
            jobs[name] = args
    flag(sorted(jobs) == sorted(r for r, _, _ in runs), "the run names differ from jobs_cu.txt: %s" % sorted(set(jobs) ^ {r for r, _, _ in runs}))
    for run, c, s in runs:
        a = jload(path("runs", run, "args.json"))
        aug, to = CURR[c]
        flag((a["aug"], a["aug_to"], a["aug_switch"]) == (aug, to, 50) and a["seed"] == s and a["epochs"] == 100, "%s: aug fields %s" % (run, (a["aug"], a["aug_to"], a["aug_switch"], a["seed"], a["epochs"])))
        ref = jload(path("runs", "%s_s%d" % (REF[(ch_of(run), aug)], s), "args.json"))
        diff = {k: (a.get(k), ref.get(k)) for k in KEYS if a.get(k) != ref.get(k) and not (k in ref and ref.get(k) is None and a.get(k) is None)}
        diff = {k: v for k, v in diff.items() if k in ref}
        flag(not diff, "%s differs from %s_s%d in %s" % (run, REF[(ch_of(run), aug)], s, diff))
        extra = [k for k in KEYS if k not in ref]
    print("   every run has the augmentation fields, seed and epochs of jobs_cu.txt and the same recipe as the constant-policy run of its first half (same seed) in %d shared argument fields; reference runs record %s (older runs predate these arguments; their defaults reproduce the older behaviour)" % (len(KEYS), "all of them" if not extra else "not " + ", ".join(extra)))

    print("\nB. metrics.csv: epochs 0..99 once each, finite loss, learning rate equal to the reference at every epoch")
    for run, c, s in runs:
        m = metrics(run)
        flag([int(r["epoch"]) for r in m] == list(range(100)), "%s: epochs %s..." % (run, [r["epoch"] for r in m][:5]))
        flag(all(math.isfinite(float(r["loss"])) for r in m), "%s: non-finite loss" % run)
        ref = metrics("%s_s%d" % (REF[(ch_of(run), CURR[c][0])], s))
        flag(len(ref) == 100 and all(abs(float(x["lr"]) - float(y["lr"])) < 1e-12 for x, y in zip(m, ref)), "%s: learning-rate column differs from its reference" % run)
    print("   %d runs checked" % len(runs))

    print("\nC. The switch in the training log (queue_cu.log), one line per training run, registered direction")
    text = open(path("queue_cu.log"), errors="replace").read()
    parts = re.split(r"^.*?\sstart (cu_\S+)\s*$", text, flags=re.M)
    sections = {}
    for i in range(1, len(parts), 2):
        sections.setdefault(parts[i], []).append(parts[i + 1])
    for run, c, s in runs:
        aug, to = CURR[c]
        hits = [h for sec in sections.get(run, []) for h in re.findall(r"epoch (\d+): augmentation policy (\S+) -> (\S+)", sec)]
        flag(hits == [("50", aug, to)], "%s: switch lines %s" % (run, hits))
    resumed = [r for r in sections if len(sections[r]) > 1]
    print("   %d runs, each with exactly one switch line at epoch 50 in the registered direction; started twice in the log: %s (the second start ran the read-outs only, after the timing window of 11-24)" % (len(runs), ", ".join(resumed) or "none"))
    for r in resumed:
        flag(not re.findall(r"augmentation policy|resumed from epoch|^epoch\s+\d+", sections[r][1], flags=re.M), "%s: the second start trained again" % r)

    print("\nD. The switch in the data: training accuracy of the game, mean of epochs 47-49 against 50-52 (the constant-policy run of the same seed beside it)")
    print("   %-16s %8s %8s %8s | %-14s %8s %8s %8s" % ("run", "47-49", "50-52", "jump", "constant run", "47-49", "50-52", "jump"))
    def jump(r):
        m = metrics(r)
        a, b = np.mean([float(m[e]["train_acc"]) for e in (47, 48, 49)]), np.mean([float(m[e]["train_acc"]) for e in (50, 51, 52)])
        return a, b, b - a

    crange = {ch: [jump("%s_s%d" % (REF[(ch, pol)], s))[2] for pol in ("full", "crop") for s in range(5 if ch == "V128" else 3)] for ch in ("V128", "cont")}
    cell_signs = {}
    for run, c, s in runs:
        ref = "%s_s%d" % (REF[(ch_of(run), CURR[c][0])], s)
        row = list(jump(run)) + list(jump(ref))
        print("   %-16s %8.3f %8.3f %+8.3f | %-14s %8.3f %8.3f %+8.3f" % (run, row[0], row[1], row[2], ref, row[3], row[4], row[5]))
        cell_signs.setdefault(c, set()).add(np.sign(row[2]))
        lo_, hi_ = min(crange[ch_of(run)]), max(crange[ch_of(run)])
        flag(row[2] < lo_ or row[2] > hi_, "%s: the jump at the switch (%+.4f) lies inside the range of the constant runs' jumps [%+.4f, %+.4f]" % (run, row[2], lo_, hi_))
    for c, sg in cell_signs.items():
        flag(len(sg) == 1, "%s: the sign of the jump differs between seeds" % c)
    print("   range of the constant runs' jumps: V = 128 [%+.4f, %+.4f], continuous [%+.4f, %+.4f]; a curriculum run passes when its jump lies outside this range, and each cell must have one sign (full -> crop up, crop -> full down)" % (min(crange["V128"]), max(crange["V128"]), min(crange["cont"]), max(crange["cont"])))

    base = {}
    print("\nE. The first half against the constant policy it copies (same seed, epochs 0-49): largest |loss difference| and the difference at epochs 0, 10, 49; and, as the opposite check, against the OTHER constant policy")
    for run, c, s in runs:
        same = metrics("%s_s%d" % (REF[(ch_of(run), CURR[c][0])], s))
        other = metrics("%s_s%d" % (REF[(ch_of(run), CURR[c][1])], s))
        m = metrics(run)
        d = [abs(float(m[e]["loss"]) - float(same[e]["loss"])) for e in range(50)]
        dd = [abs(float(m[e]["loss"]) - float(other[e]["loss"])) for e in range(50)]
        print("   %-16s same policy: max %.4f  at 0/10/49: %.5f %.4f %.4f | other policy: mean %.3f" % (run, max(d), d[0], d[10], d[49], np.mean(dd)))
        flag(np.mean(d) < 0.5 * np.mean(dd), "%s: its first half is not clearly closer to the policy it copies (mean %.4f against %.4f)" % (run, np.mean(d), np.mean(dd)))
        base.setdefault(c, []).append(np.mean(d))
    for c in CURR:
        same_pol = REF[(ch_of(c + "_s0"), CURR[c][0])]
        sd = [np.mean([abs(float(metrics("%s_s%d" % (same_pol, i))[e]["loss"]) - float(metrics("%s_s%d" % (same_pol, j))[e]["loss"])) for e in range(50)]) for i in SEEDS[c] for j in SEEDS[c] if i < j]
        print("   %-12s mean difference to its same-seed constant run %.4f (largest %.4f); median difference between two SEEDS of that constant policy %.4f" % (c, np.mean(base[c]), max(base[c]), np.median(sd)))
    print("   (two runs, FC seed 3 and CF seed 4, are identical to their constant run to 5 decimals over all 50 epochs: same initialisation and data stream; the other differences are GPU nondeterminism, which the hard message amplifies:")
    print("    for the one-word channel the same-seed trajectories can differ as much as two seeds, so pairing by seed is partial for V = 128; the continuous channel stays close)")

    print("\nF. The registered rules, recomputed from readouts.json")
    V = {k: [probe("%s_s%d" % (p, s)) for s in range(5)] for k, p in (("FF", "V128"), ("CC", "crop_V128"), ("FC", "cu_V128_FC"), ("CF", "cu_V128_CF"))}
    C = {k: [probe("%s_s%d" % (p, s)) for s in range(3)] for k, p in (("FF", "cont"), ("CC", "crop_cont"), ("FC", "cu_cont_FC"))}
    ver = jload(path("runs_core", "cu_verdict.json"))
    d1 = np.array(V["FC"]) - np.array(V["CC"])
    d2 = np.array(V["FF"]) - np.array(V["CF"])
    sv = (np.array(V["FC"][:3]) - np.array(V["CC"][:3])) / (np.array(V["FF"][:3]) - np.array(V["CC"][:3]))
    sc = (np.array(C["FC"]) - np.array(C["CC"])) / (np.array(C["FF"]) - np.array(C["CC"]))
    for key, d, thr in (("CU1", d1, 3.0), ("CU2", d2, 3.0), ("CU3", sv - sc, 0.15)):
        m, lo, hi = interval(d)
        status = "SUPPORTED" if (m >= thr and lo > 0) else "REFUTED"
        print("   %s  mean %+.3f [%+.3f, %+.3f]  per seed %s  -> %s   (stored: %+.3f %s)" % (key, m, lo, hi, fmt(d, 3 if key == "CU3" else 2), status, ver[key]["mean"], ver[key]["status"]))
        flag(abs(m - ver[key]["mean"]) < 1e-9 and status == ver[key]["status"], "%s: the recomputation disagrees with the stored verdict" % key)
    floor = [probe("floor_s%d" % s) for s in range(5)]
    print("   cell means (%% linear probe): V = 128  " + "  ".join("%s %.2f" % (k, np.mean(V[k])) for k in ("FF", "FC", "CF", "CC")) + "   continuous  " + "  ".join("%s %.2f" % (k, np.mean(C[k])) for k in ("FF", "FC", "CC")) + "   untrained %.2f" % np.mean(floor))

    print("\nG. POST HOC (not registered): what the registered contrasts can and cannot say")
    print("   CU1 and CU2 compare a curriculum with a CONSTANT policy: FC has 50 epochs of the full policy and CC none, FF has 100 and CF 50.  They show that the final policy does not determine the probe; they do not separate the ORDER of the")
    print("   two policies from the DOSE (how many epochs of each).  The contrast that holds the dose fixed is FC against CF (50 + 50 epochs each):")
    m, lo, hi = interval(np.array(V["FC"]) - np.array(V["CF"]))
    print("   V = 128  FC - CF  %+.2f [%+.2f, %+.2f]   per seed %s" % (m, lo, hi, fmt(np.array(V["FC"]) - np.array(V["CF"]))))
    mid = (np.array(V["FF"]) + np.array(V["CC"])) / 2
    print("   V = 128  midpoint of the two constant policies %.2f; FC - midpoint %+.2f, CF - midpoint %+.2f (per seed FC %s; CF %s)" % (mid.mean(), (np.array(V["FC"]) - mid).mean(), (np.array(V["CF"]) - mid).mean(), fmt(np.array(V["FC"]) - mid), fmt(np.array(V["CF"]) - mid)))
    print("   share of the FF - CC gap that a full first half keeps: V = 128 %s (seeds 0-4), continuous %s (seeds 0-2); 0.5 is what a probe proportional to the number of full-policy epochs would give" % (
        " ".join("%.2f" % ((V["FC"][i] - V["CC"][i]) / (V["FF"][i] - V["CC"][i])) for i in range(5)), " ".join("%.2f" % x for x in sc)))
    print("   (the continuous message has no CF cell, so its order contrast at a fixed dose cannot be formed)")
    te = {k: [float(metrics("%s_s%d" % (p, s))[99]["test_acc"]) for s in range(5)] for k, p in (("FF", "V128"), ("CC", "crop_V128"), ("FC", "cu_V128_FC"), ("CF", "cu_V128_CF"))}
    print("   the game's own test accuracy at epoch 99 (V = 128, mean of five seeds): " + "  ".join("%s %.3f" % (k, np.mean(te[k])) for k in ("FF", "FC", "CF", "CC")) + "   (chance among the candidates of the test game is far below all four)")
    fl = [k for k in ("FF", "FC", "CF", "CC") if np.mean(V[k]) - np.mean(floor) < 3.0]
    print("   V = 128 cells within 3 points of the untrained probe or below it: %s" % (", ".join(fl) or "none"))
    print("\nAUDIT RESULT: %s" % ("every check passed" if ok else "SOME CHECKS FAILED (see the lines marked !!)"))


if __name__ == "__main__":
    main()

"""Independent audit of block CUb (block CU's curricula with the learning rate restarted at the switch) and the post hoc readings it prompts.  Every number is computed here from the stored files; nothing is
imported from cub_gate.py.  Written after the gate had been applied and read (2026-11-27); a diagnostic, not a registered test.  The checks follow posthoc_cu_audit.py; with a restart, the learning rate of the
second half must repeat the first half's, and the references of the same code path and schedule are the constant arms FFr and CCr.

    python posthoc_cub_audit.py > runs_core/posthoc_cub_audit.txt          (no GPU, no network)

A. provenance: the recorded arguments of the 20 runs against jobs_cub.txt (policies, switch, restart, seed, epochs, 6 workers) and against the main-sweep run of the first-half policy in the shared recipe fields;
B. metrics.csv: epochs 0..99 once each, finite losses, the same learning rate in all 20 runs, the second half's profile equal to the first half's, and different from the single schedule of the main sweep;
C. the switch line in the training log, one per run, with the registered direction;
D. the switch in the data: the game's training accuracy at epochs 47-49 against 50-52, in the changing arms against the constant arms of the same schedule;
E. the first half: FCr against FFr and CFr against CCr (same seed, same policy and schedule up to epoch 49), and, as the opposite check, against the other policy;
E2. (added after the first run, in which E failed for CFr seed 0; E and its criterion are unchanged) for every run that fails E: its distance to every seed of both constant arms, the spread between seeds of the
    constant arm of its first-half policy, and its first-half game accuracy and symbols used against the ranges of both constant arms;
F. the six registered rules recomputed from readouts.json against cub_verdict.json;
G. post hoc: every curriculum cell of CU and CUb with the symbols used (epochs 4, 49, 99), the game's test accuracy (49, 99) and the probe.
"""
import csv
import json
import math
import os
import re

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
T975 = {4: 2.776}
ARMS = {"FFr": ("full", "full"), "CCr": ("crop", "crop"), "FCr": ("full", "crop"), "CFr": ("crop", "full")}
FIRST_REF = {"full": "V128_s%d", "crop": "crop_V128_s%d"}
KEYS = ("dataset", "mode", "vocab", "seed", "epochs", "batch_size", "lr", "wd", "warmup", "tau", "temperature", "emit", "balance", "balance_mode", "head", "quant", "n_symbols", "views", "fast", "n_cand", "tag_bits")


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
    h = T975[len(x) - 1] * x.std(ddof=1) / math.sqrt(len(x))
    return x.mean(), x.mean() - h, x.mean() + h


def name(arm, s):
    return "cub_V128_%s_s%d" % (arm, s)


def main():
    ok = True

    def flag(cond, msg):
        nonlocal ok
        if not cond:
            ok = False
            print("   !! " + msg)

    print("INDEPENDENT AUDIT OF BLOCK CUb (computed from the stored files with code that does not import cub_gate.py)\n")
    runs = [(name(a, s), a, s) for a in ARMS for s in range(5)]

    print("A. Provenance: recorded arguments of the %d runs" % len(runs))
    jobs = {}
    for line in open(path("jobs_cub.txt")):
        if line.strip() and not line.startswith("#"):
            n, args = line.split(None, 1)
            jobs[n] = args.split()
    flag(sorted(jobs) == sorted(r for r, _, _ in runs), "the run names differ from jobs_cub.txt")
    for run, arm, s in runs:
        a = jload(path("runs", run, "args.json"))
        aug, to = ARMS[arm]
        want = {"aug": aug, "aug_to": to, "aug_switch": 50, "lr_restart": 1, "seed": s, "epochs": 100, "workers": 6}
        flag(all(a.get(k) == x for k, x in want.items()), "%s: %s" % (run, {k: a.get(k) for k in want}))
        j = jobs[run]
        for opt, key in (("--aug", "aug"), ("--aug_to", "aug_to"), ("--aug_switch", "aug_switch"), ("--lr_restart", "lr_restart"), ("--seed", "seed")):
            flag(str(a.get(key)) == j[j.index(opt) + 1], "%s: %s differs from jobs_cub.txt" % (run, key))
        ref = jload(path("runs", FIRST_REF[aug] % s, "args.json"))
        diff = {k: (a.get(k), ref.get(k)) for k in KEYS if k in ref and a.get(k) != ref.get(k)}
        flag(not diff, "%s differs from %s in %s" % (run, FIRST_REF[aug] % s, diff))
    print("   policies, switch, restart, seed and epochs as in jobs_cub.txt, 6 workers; the shared recipe fields equal those of the main-sweep run of the first half's policy (same seed); that sweep used 10 workers")

    print("\nB. metrics.csv: epochs, losses, learning rate")
    lr0 = [float(r["lr"]) for r in metrics(runs[0][0])]
    for run, arm, s in runs:
        m = metrics(run)
        flag([int(r["epoch"]) for r in m] == list(range(100)), "%s: epochs" % run)
        flag(all(math.isfinite(float(r["loss"])) for r in m), "%s: non-finite loss" % run)
        flag(all(abs(float(r["lr"]) - x) < 1e-12 for r, x in zip(m, lr0)), "%s: learning rate differs from %s" % (run, runs[0][0]))
    flag(all(abs(lr0[50 + i] - lr0[i]) < 1e-12 for i in range(50)), "the second half's learning rate does not repeat the first half's")
    single = [float(r["lr"]) for r in metrics("V128_s0")]
    print("   20 runs, epochs 0-99 once each; learning rate (CUb) at epochs 0 4 49 50 54 99: %s; the single schedule of the main sweep there: %s" % (
        " ".join("%.2e" % lr0[e] for e in (0, 4, 49, 50, 54, 99)), " ".join("%.2e" % single[e] for e in (0, 4, 49, 50, 54, 99))))
    flag(any(abs(lr0[e] - single[e]) > 1e-6 for e in range(100)), "the CUb schedule does not differ from the single schedule")

    print("\nC. The switch line in queue_cub.log, one per training run")
    text = open(path("queue_cub.log"), errors="replace").read()
    parts = re.split(r"^.*?\sstart (cub_\S+)\s*$", text, flags=re.M)
    sections = {}
    for i in range(1, len(parts), 2):
        sections.setdefault(parts[i], []).append(parts[i + 1])
    for run, arm, s in runs:
        aug, to = ARMS[arm]
        hits = [h for sec in sections.get(run, []) for h in re.findall(r"epoch (\d+): augmentation policy (\S+) -> (\S+)", sec)]
        flag(hits == [("50", aug, to)], "%s: switch lines %s" % (run, hits))
    print("   %d runs, each with exactly one switch line at epoch 50 in the registered direction; none started twice: %s" % (len(runs), "yes" if all(len(v) == 1 for v in sections.values()) else "NO"))

    print("\nD. The switch in the data: the game's training accuracy, mean of epochs 47-49 against 50-52")

    def jump(r):
        m = metrics(r)
        return float(np.mean([float(m[e]["train_acc"]) for e in (50, 51, 52)]) - np.mean([float(m[e]["train_acc"]) for e in (47, 48, 49)]))

    J = {arm: [jump(name(arm, s)) for s in range(5)] for arm in ARMS}
    for arm in ARMS:
        print("   %s  jumps %s  mean %+.4f" % (arm, " ".join("%+.4f" % x for x in J[arm]), np.mean(J[arm])))
    for changing, constant in (("FCr", "FFr"), ("CFr", "CCr")):
        d = [x - y for x, y in zip(J[changing], J[constant])]
        flag(len(set(np.sign(d))) == 1, "%s against %s: the difference of the jumps changes sign between seeds: %s" % (changing, constant, d))
        print("   %s minus %s (same seed, same first half and schedule): %s" % (changing, constant, " ".join("%+.4f" % x for x in d)))

    print("\nE. The first half: mean |loss difference| over epochs 0-49 to the constant arm of the same first-half policy (same seed), and to the constant arm of the other policy")
    failed_e = []

    def first_half_distance(x, y):
        mx, my = metrics(x), metrics(y)
        return float(np.mean([abs(float(mx[e]["loss"]) - float(my[e]["loss"])) for e in range(50)]))

    for changing, same, other in (("FCr", "FFr", "CCr"), ("CFr", "CCr", "FFr")):
        for s in range(5):
            ds, do = first_half_distance(name(changing, s), name(same, s)), first_half_distance(name(changing, s), name(other, s))
            if not ds < 0.5 * do:
                failed_e.append((changing, s, same, other))
            flag(ds < 0.5 * do, "%s_s%d: the first half is not clearly closer to %s (%.4f) than to %s (%.4f)" % (changing, s, same, ds, other, do))
            print("   %s_s%d  to %s %.4f   to %s %.4f" % (changing, s, same, ds, other, do))

    print("\nE2. Diagnosis of the runs that fail E (E and its criterion are unchanged)")

    def level(r):
        m = metrics(r)
        return float(np.mean([float(m[e]["train_acc"]) for e in range(40, 50)])), float(m[49]["used"])

    for changing, s, same, other in failed_e:
        run = name(changing, s)
        spread = [first_half_distance(name(same, i), name(same, j)) for i in range(5) for j in range(i + 1, 5)]
        print("   %s: distance to the seeds of %s %s; to the seeds of %s %s; between two seeds of %s: median %.4f, range %.4f-%.4f" % (
            run, same, " ".join("%.4f" % first_half_distance(run, name(same, i)) for i in range(5)), other, " ".join("%.4f" % first_half_distance(run, name(other, i)) for i in range(5)),
            same, np.median(spread), min(spread), max(spread)))
        acc, used = level(run)
        for arm in (same, other):
            a = np.array([level(name(arm, i)) for i in range(5)])
            print("      first half, game accuracy (epochs 40-49) %.4f and symbols used %d; %s: accuracy %.4f-%.4f, symbols %d-%d" % (acc, used, arm, a[:, 0].min(), a[:, 0].max(), a[:, 1].min(), a[:, 1].max()))
    if not failed_e:
        print("   no run failed E")

    print("\nF. The registered rules recomputed from readouts.json")
    P = {a: np.array([probe(name(a, s)) for s in range(5)]) for a in ARMS}
    R = {k: np.array([probe(p % s) for s in range(5)]) for k, p in (("FF", "V128_s%d"), ("CC", "crop_V128_s%d"), ("FC", "cu_V128_FC_s%d"), ("CF", "cu_V128_CF_s%d"))}
    ver = jload(path("runs_core", "cub_verdict.json"))
    contrasts = (("CUb0", P["FFr"] - P["CCr"], 10.0), ("CUb1", P["FCr"] - P["CCr"], 3.0), ("CUb2", P["FFr"] - P["CFr"], 3.0),
                 ("CUb3", (R["FF"] - R["CF"]) - (P["FFr"] - P["CFr"]), 5.0), ("CUb4", (R["FC"] - R["CC"]) - (P["FCr"] - P["CCr"]), 5.0), ("CUb5", P["FCr"] - P["CFr"], 3.0))
    for key, d, thr in contrasts:
        m, lo, hi = interval(d)
        status = "SUPPORTED" if (m >= thr and lo > 0) else "REFUTED"
        print("   %s  mean %+.3f [%+.3f, %+.3f]  per seed %s  -> %s   (stored: %+.3f %s)" % (key, m, lo, hi, " ".join("%+.2f" % x for x in d), status, ver[key]["mean"], ver[key]["status"]))
        flag(abs(m - ver[key]["mean"]) < 1e-9 and status == ver[key]["status"], "%s: the recomputation disagrees with the stored verdict" % key)

    print("\nG. POST HOC (not registered): every curriculum cell of CU and CUb, V = 128, means over seeds 0-4; floor = untrained backbone")
    cells = (("FF", "V128_s%d"), ("CC", "crop_V128_s%d"), ("FC", "cu_V128_FC_s%d"), ("CF", "cu_V128_CF_s%d"), ("FFr", "cub_V128_FFr_s%d"), ("CCr", "cub_V128_CCr_s%d"), ("FCr", "cub_V128_FCr_s%d"), ("CFr", "cub_V128_CFr_s%d"))
    print("   cell  probe   used@4  used@49  used@99   game test acc@49  @99")
    table = {}
    for k, pat in cells:
        rows = []
        for s in range(5):
            m = metrics(pat % s)
            rows.append([probe(pat % s)] + [float(m[e]["used"]) for e in (4, 49, 99)] + [float(m[e]["test_acc"]) for e in (49, 99)])
        table[k] = np.array(rows)
        print("   %-4s  %5.2f   %6.1f  %7.1f  %7.1f   %16.4f  %6.4f" % ((k,) + tuple(table[k].mean(0))))
    floor = np.mean([probe("floor_s%d" % s) for s in range(5)])
    print("   untrained %.2f; cells within 3 points of it or below: %s" % (floor, ", ".join(k for k, _ in cells if table[k][:, 0].mean() - floor < 3.0)))
    print("   constant policies, restart against single schedule (also 6 against 10 workers): FFr - FF %+.2f, CCr - CC %+.2f" % (table["FFr"][:, 0].mean() - table["FF"][:, 0].mean(), table["CCr"][:, 0].mean() - table["CC"][:, 0].mean()))
    for k_hi, k_lo in (("CFr", "FCr"), ("CF", "FC")):
        du = table[k_hi][:, 3] - table[k_lo][:, 3]
        dp = table[k_hi][:, 0] - table[k_lo][:, 0]
        print("   %s - %s: symbols used at epoch 99 %+.1f (per seed %s), probe %+.2f (per seed %s)" % (k_hi, k_lo, du.mean(), " ".join("%+.0f" % x for x in du), dp.mean(), " ".join("%+.2f" % x for x in dp)))
    print("\nAUDIT RESULT: %s" % ("every check passed" if ok else "SOME CHECKS FAILED (see the lines marked !!)"))


if __name__ == "__main__":
    main()

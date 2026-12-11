"""Tests of lg_gate.py on fabricated runs (CPU, seconds):  python tests_lg_gate.py

Worlds: the one I predict (churn, count kept, content rewritten, recovery, replication), a stable code, content not rewritten in either direction, a count that moves at the switch, no recovery, a replication
failure, a missing run, wrong stored arguments, a failed clean-game check, and the no-overwrite guard.
"""
import csv
import json
import os
import sys
import tempfile

import lg_gate as G


def wj(p, x):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    json.dump(x, open(p, "w"))


def write_run(root, run, args, probe, used):
    d = os.path.join(root, "runs", run)
    wj(os.path.join(d, "args.json"), args)
    wj(os.path.join(d, "readouts.json"), {"sender": {"linear": {"acc": probe / 100.0}}})
    with open(os.path.join(d, "metrics.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["epoch", "used"])
        w.writeheader()
        w.writerow({"epoch": 99, "used": used})


def lg_args(arm, s):
    a = {"mode": "discrete", "vocab": 128, "emit": "argmax", "tau": 1.0, "balance_mode": "all", "epochs": 100, "seed": s, "save_epochs": G.SAVE}
    if arm in G.CURR:
        a.update(aug=G.CURR[arm][0], aug_to=G.CURR[arm][1], aug_switch=50, lr_restart=1, balance=0.01)
    else:
        a.update(aug=G.CONST[arm][0], balance=G.CONST[arm][1])
    return a


WORLD = {  # per arm: (used at 50, used at end, saturation at 50, saturation at end, probe at 50, final probe)
    "FFr": (40, 40, 0.07, 0.07, 63.0, 67.0), "CCr": (22, 22, 0.33, 0.33, 38.0, 37.5), "FCr": (40, 39, 0.07, 0.38, 63.0, 44.0), "CFr": (22, 21, 0.33, 0.11, 38.0, 55.0),
    "FF": (40, 40, 0.07, 0.07, 63.0, 67.1), "CC": (22, 22, 0.33, 0.33, 38.0, 37.5), "full_b0.3": (128, 128, 0.07, 0.07, 63.0, 69.0)}


def fabricate(root, world=None, churn=None, drop=(), wrong_args=(), bad_game=(), ref_probe=(67.1, 37.5)):
    world = dict(WORLD, **(world or {}))
    churn = dict({"FFr": 0.2, "CCr": 0.25, "FCr": 0.2, "CFr": 0.2, "FF": 0.2, "CC": 0.2, "full_b0.3": 0.15}, **(churn or {}))
    for arm, seeds in [(a, G.SEEDS_C) for a in G.CURR] + [(a, G.SEEDS_K) for a in G.CONST]:
        u50, uend, s50, send, p50, pend = world[arm]
        for s in seeds:
            if (arm, s) in drop:
                continue
            run = G.name(arm, s)
            args = lg_args(arm, s)
            if (arm, s) in wrong_args:
                args["balance"] = 0.1
            jit = ((s * 7919) % 5 - 2) * 0.004
            write_run(root, run, args, pend + 10 * jit, uend)
            per = {e: {"used": u50 if e not in ("final",) else uend, "excess_mi_bits": {"saturation": (s50 if e != "final" else send) + jit, "class": 0.5},
                       "probe": {"linear_acc": (p50 if e != "final" else pend) / 100.0 + jit / 10}} for e in G.EPOCHS if e != "0"}
            checks = {"game_clean_minus_metrics_efinal": 0.02 if (arm, s) in bad_game else 0.0001}
            wj(os.path.join(root, "runs_core", "stability", run + ".json"), {"run": run, "per_checkpoint": per, "pipeline_checks": checks})
            wj(os.path.join(root, "runs_core", "stability", "lg_pairs_%s.json" % run), {k: {"ari": churn[arm] + jit} for k in ("25-26", "50-final")})
    for s in G.SEEDS_K:
        write_run(root, "V128_s%d" % s, {}, ref_probe[0] + 0.1 * (s - 1), 40)
        write_run(root, "crop_V128_s%d" % s, {}, ref_probe[1] + 0.1 * (s - 1), 22)
    for s in range(5):
        wj(os.path.join(root, "runs", "floor_s%d" % s, "readouts.json"), {"sender": {"linear": {"acc": 0.4324}}})


def judged(**kw):
    with tempfile.TemporaryDirectory() as root:
        fabricate(root, **kw)
        return G.decide(root)


def st(v):
    return {k: v[k]["status"] for k in G.RULES}


def run():
    v = judged()
    print("predicted:", st(v))
    assert all(x == "SUPPORTED" for x in st(v).values()), v
    assert "rewrites what the word encodes about saturation" in " | ".join(v["may_claim"])
    G.report(v)

    v = judged(churn={"FFr": 0.9, "CCr": 0.85, "full_b0.3": 0.6})
    print("stable code:", st(v))
    assert st(v)["LG1"] == st(v)["LG2"] == st(v)["LG3"] == "REFUTED" and st(v)["LG4"] == "SUPPORTED"

    v = judged(world={"FCr": (40, 39, 0.07, 0.10, 63.0, 44.0), "CFr": (22, 21, 0.33, 0.30, 38.0, 55.0)})
    print("content not rewritten:", st(v))
    assert st(v)["LG5"] == st(v)["LG6"] == "REFUTED" and st(v)["LG4"] == "SUPPORTED"
    assert "rewrites what the word encodes" not in " | ".join(v["may_claim"])

    v = judged(world={"CFr": (22, 29, 0.33, 0.11, 38.0, 55.0)})
    print("count moves at the switch:", st(v))
    assert st(v)["LG4"] == "REFUTED" and st(v)["LG6"] == "SUPPORTED"

    v = judged(world={"FFr": (40, 40, 0.07, 0.30, 63.0, 67.0)})
    print("the constant arm moves too (no difference in differences):", st(v))
    assert st(v)["LG5"] == "REFUTED" and v["LG5"]["within"] > G.SAT_UP

    v = judged(world={"CFr": (22, 21, 0.33, 0.11, 38.0, 41.0)})
    print("no recovery:", st(v))
    assert st(v)["LG7"] == "REFUTED"
    v = judged(world={"CFr": (22, 21, 0.33, 0.11, 38.0, 46.0)})
    print("a rise that ends near the untrained floor:", st(v))
    assert st(v)["LG7"] == "REFUTED" and v["LG7"]["rise"] > G.REC_MIN

    v = judged(ref_probe=(70.4, 37.5))
    print("replication fails:", st(v))
    assert st(v)["LG0"] == "REFUTED"

    v = judged(drop={("FCr", 7)})
    print("missing run:", st(v))
    assert st(v)["LG4"] == st(v)["LG5"] == "INCOMPLETE" and st(v)["LG6"] == st(v)["LG1"] == "SUPPORTED"

    v = judged(bad_game={("FFr", 5)})
    print("failed clean-game check:", st(v))
    assert st(v)["LG1"] == st(v)["LG5"] == "INCOMPLETE" and st(v)["LG2"] == "SUPPORTED"

    try:
        judged(wrong_args={("CCr", 6)})
        raise AssertionError("wrong arguments were accepted")
    except SystemExit as e:
        print("wrong arguments: gate stops (%s...)" % str(e)[:60])

    with tempfile.TemporaryDirectory() as root:
        fabricate(root)
        argv = sys.argv
        sys.argv = ["x", "--root", root]
        try:
            G.main()
            before = open(os.path.join(root, "runs_core", "lg_verdict.json")).read()
            for f in os.listdir(os.path.join(root, "runs_core", "stability")):
                os.remove(os.path.join(root, "runs_core", "stability", f))
            G.main()
        finally:
            sys.argv = argv
        assert open(os.path.join(root, "runs_core", "lg_verdict.json")).read() == before
    print("no-overwrite guard: ok")
    print("all LG-gate tests passed")


if __name__ == "__main__":
    run()

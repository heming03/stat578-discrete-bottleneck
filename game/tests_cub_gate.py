"""Tests of cub_gate.py on fabricated runs (CPU, seconds):  python tests_cub_gate.py

A world in which the history effects of block CU were produced by the decayed learning rate (they vanish under the restart), a world in which they survive unchanged, a world in which order matters at a fixed
dose under the restart, a world in which the prerequisite fails, missing runs, wrong or missing stored arguments and the no-overwrite guard.  The references without restart carry the cell means of block CU.
"""
import json
import os
import tempfile

import cub_gate as G

NOISE = (0.3, -0.2, 0.1, -0.3, 0.2)
REF = {"FF": 67.1, "CC": 37.5, "FC": 51.9, "CF": 48.8}


def write(root, run, acc, args=None):
    d = os.path.join(root, "runs", run)
    os.makedirs(d, exist_ok=True)
    json.dump({"sender": {"linear": {"acc": acc / 100.0}}}, open(os.path.join(d, "readouts.json"), "w"))
    if args is not None:
        json.dump(args, open(os.path.join(d, "args.json"), "w"))
    with open(os.path.join(d, "metrics.csv"), "w") as f:
        f.write("epoch,loss,train_acc,lr,sec,test_acc,A_V,A_phat,eta,exp_H,used,H_pol,rank_s,rank_r\n4,1,0.1,0.001,1,0.05,,,,20.0,30,,,\n99,1,0.2,0.0001,1,0.1,,,,22.0,31,,,\n")


def fab(root, ffr=66.0, ccr=38.0, fcr=52.0, cfr=49.0, skip=(), wrong=None, floor=43.2):
    for i, s in enumerate(G.SEEDS):
        n = NOISE[i]
        for arm, m in (("FFr", ffr), ("CCr", ccr), ("FCr", fcr), ("CFr", cfr)):
            if (arm, s) in skip:
                continue
            a = dict(G.FIXED, aug=G.ARMS[arm][0], aug_to=G.ARMS[arm][1], seed=s, workers=6)
            if wrong == (arm, s):
                a["lr_restart"] = 0
            write(root, G.name(arm, s), m + (1 if arm in ("FFr", "FCr") else -1) * n / 2 + n, a)
        for k, pat in G.REFS.items():
            write(root, pat % s, REF[k] + n)
        write(root, "floor_s%d" % s, floor + n / 3)


def judged(**kw):
    with tempfile.TemporaryDirectory() as root:
        fab(root, **kw)
        return G.decide(root)


def status(v):
    return {k: v[k]["status"] for k in G.RULES}


def run():
    v = judged(ffr=66.0, ccr=38.0, fcr=39.0, cfr=65.0)
    st = status(v)
    print("history was the decayed rate:", st)
    assert st == {"CUb0": "SUPPORTED", "CUb1": "REFUTED", "CUb2": "REFUTED", "CUb3": "SUPPORTED", "CUb4": "SUPPORTED", "CUb5": "REFUTED"}, st
    cl = " | ".join(v["may_claim"])
    assert "depended on its decayed learning rate" in cl and "no deficit of 3 points" in cl, cl
    G.report(v)

    v = judged(ffr=67.1, ccr=37.5, fcr=51.9, cfr=48.8)
    st = status(v)
    print("history survives the restart:", st)
    assert st == {"CUb0": "SUPPORTED", "CUb1": "SUPPORTED", "CUb2": "SUPPORTED", "CUb3": "REFUTED", "CUb4": "REFUTED", "CUb5": "SUPPORTED"}, st
    cl = " | ".join(v["may_claim"])
    assert "not shown to depend on the decayed learning rate" in cl and "fixed dose" in cl, cl
    assert abs(v["CUb6"]["cells"]["FFr"]["mean"] - 67.1) < 0.2 and abs(v["CUb6"]["order_single_FC_minus_CF"]["mean"] - 3.1) < 0.2 and v["CUb6"]["used_epoch99"]["CFr"] == [31.0] * 5

    v = judged(ffr=66.0, ccr=38.0, fcr=46.0, cfr=56.0)
    st = status(v)
    print("smaller but surviving trace, later policy weighs more:", st)
    assert st["CUb1"] == "SUPPORTED" and st["CUb4"] == "SUPPORTED" and st["CUb3"] == "SUPPORTED" and st["CUb2"] == "SUPPORTED" and st["CUb5"] == "REFUTED", st
    assert "smaller than with the single schedule" in " | ".join(v["may_claim"])
    assert v["CUb6"]["order_restart_FC_minus_CF"]["ci95"][1] < 0

    v = judged(ffr=44.0, ccr=38.0, fcr=43.0, cfr=42.0)
    st = status(v)
    print("prerequisite fails:", st)
    assert st["CUb0"] == "REFUTED" and st["CUb1"] == st["CUb2"] == st["CUb3"] == st["CUb4"] == "VOID" and v["may_claim"] == [], st

    v = judged(skip={("CFr", 2)})
    st = status(v)
    print("a run missing:", st)
    assert st["CUb2"] == st["CUb3"] == st["CUb5"] == "INCOMPLETE" and st["CUb1"] != "INCOMPLETE" and st["CUb4"] != "INCOMPLETE"

    try:
        judged(wrong=("FCr", 1))
        raise AssertionError("wrong arguments were accepted")
    except SystemExit as e:
        assert "registered arguments" in str(e), e
    with tempfile.TemporaryDirectory() as root:
        fab(root)
        os.remove(os.path.join(root, "runs", G.name("FFr", 3), "args.json"))
        try:
            G.decide(root)
            raise AssertionError("a run without args.json was accepted")
        except SystemExit as e:
            assert "no args.json" in str(e), e
    print("wrong or missing stored arguments stop the gate: ok")

    with tempfile.TemporaryDirectory() as root:
        fab(root)
        os.makedirs(os.path.join(root, "runs_core"), exist_ok=True)
        import sys
        argv = sys.argv
        sys.argv = ["x", "--root", root]
        try:
            G.main()
            before = open(os.path.join(root, "runs_core", "cub_verdict.json")).read()
            for d in os.listdir(os.path.join(root, "runs")):
                os.remove(os.path.join(root, "runs", d, "readouts.json"))
            G.main()
        finally:
            sys.argv = argv
        assert open(os.path.join(root, "runs_core", "cub_verdict.json")).read() == before
    print("no-overwrite guard: ok")
    print("all cub-gate tests passed")


if __name__ == "__main__":
    run()

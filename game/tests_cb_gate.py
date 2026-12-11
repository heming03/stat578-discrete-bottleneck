"""Tests of cb_gate.py on fabricated runs (CPU, seconds):  python tests_cb_gate.py

A world in which filling the codebook removes the interaction, a world in which it does not (the interaction is robust), a failed manipulation at each dose, missing runs, wrong or missing stored arguments and the
no-overwrite guard.  The references carry the cell means of the main sweep.
"""
import json
import os
import tempfile

import cb_gate as G

NOISE = (0.3, -0.2, 0.1, -0.3, 0.2)
REF = {("full", "0.01"): (67.1, 39.4), ("crop", "0.01"): (37.5, 22.6), ("full", "cont"): (78.4, None), ("crop", "cont"): (61.0, None)}


def write(root, run, acc, used, args, last=99):
    d = os.path.join(root, "runs", run)
    os.makedirs(d, exist_ok=True)
    json.dump({"sender": {"linear": {"acc": acc / 100.0}}}, open(os.path.join(d, "readouts.json"), "w"))
    if args is not None:
        json.dump(args, open(os.path.join(d, "args.json"), "w"))
    with open(os.path.join(d, "metrics.csv"), "w") as f:
        f.write("epoch,loss,train_acc,lr,sec,test_acc,A_V,A_phat,eta,exp_H,used,H_pol,rank_s,rank_r\n4,1,0.1,0.001,1,0.05,,,,20.0,%s,,,\n%d,1,0.2,0.0001,1,0.1,,,,22.0,%s,,,\n"
                % ("" if used is None else used, last, "" if used is None else used))


def fab(root, new=None, skip=(), wrong=None):
    """new: {(policy, dose): (probe, used)}; default: the codebook explains nothing (the crop-only word does not recover)"""
    cells = {("full", "0.1"): (68.0, 100), ("crop", "0.1"): (38.5, 70), ("full", "0.3"): (68.0, 122), ("crop", "0.3"): (39.0, 110)}
    cells.update(new or {})
    for s in G.SEEDS:
        n = NOISE[s]
        for (pol, w), (m, u) in cells.items():
            if (pol, w, s) in skip:
                continue
            a = dict(G.FIXED, aug=pol, balance=float(w), seed=s, workers=6)
            if wrong == (pol, w, s):
                a["balance"] = 0.01
            write(root, G.name(pol, w, s), m + n + (0.1 * n if pol == "crop" else 0), u + (1 if s % 2 else -1), a)
        for (pol, w), (m, u) in REF.items():
            a = dict(G.REF_FIXED[w], seed=s, workers=10)
            if pol == "crop":
                a["aug"] = "crop"
            elif s > 1:
                a["aug"] = "full"          # some references store aug, the early ones do not
            write(root, G.REF[(pol, w)] % s, m + n, None if u is None else u + (1 if s % 2 else -1), a)


def judged(**kw):
    with tempfile.TemporaryDirectory() as root:
        fab(root, **kw)
        return G.decide(root)


def status(v):
    return {k: v[k]["status"] for k in G.RULES}


def run():
    v = judged()
    st = status(v)
    print("filling does not repair:", st)
    assert st == {"CB0a": "SUPPORTED", "CB0b": "SUPPORTED", "CB1": "SUPPORTED", "CB2": "REFUTED", "CB3": "REFUTED", "CB4": "SUPPORTED"}, st
    cl = " | ".join(v["may_claim"])
    assert "remains at least 5 points" in cl and "not a codebook-use artefact" in cl, cl
    assert abs(v["CB5"]["interaction"]["0.01"]["mean"] - 12.2) < 0.15, v["CB5"]["interaction"]["0.01"]
    G.report(v)

    v = judged(new={("crop", "0.3"): (55.0, 110), ("crop", "0.1"): (52.0, 70)})
    st = status(v)
    print("filling repairs most of it:", st)
    assert st["CB1"] == "REFUTED" and st["CB2"] == "SUPPORTED" and st["CB3"] == "SUPPORTED" and st["CB4"] == "REFUTED", st
    cl = " | ".join(v["may_claim"])
    assert "removes at least 5 points" in cl and "part of it remains" not in cl, cl

    v = judged(new={("crop", "0.3"): (44.1, 110)})          # interaction 6.5, down from 12.2
    st = status(v)
    print("filling removes part, part remains:", st)
    assert st["CB1"] == st["CB2"] == st["CB3"] == "SUPPORTED", st
    assert "part of it remains" in " | ".join(v["may_claim"])

    v = judged(new={("crop", "0.3"): (39.0, 60)})
    st = status(v)
    print("manipulation fails at 0.3:", st)
    assert st["CB0a"] == "REFUTED" and st["CB1"] == st["CB2"] == st["CB3"] == "VOID" and st["CB4"] == "SUPPORTED", st
    assert "remains at least 5" not in " | ".join(v["may_claim"])

    v = judged(new={("full", "0.1"): (68.0, 45)})
    st = status(v)
    print("manipulation fails at 0.1:", st)
    assert st["CB0b"] == "REFUTED" and st["CB4"] == "VOID" and st["CB1"] == "SUPPORTED", st

    v = judged(skip={("crop", "0.3", 2)})
    st = status(v)
    print("a run missing:", st)
    assert st["CB0a"] == st["CB1"] == st["CB2"] == st["CB3"] == "INCOMPLETE" and st["CB4"] == "SUPPORTED", st

    try:
        judged(wrong=("full", "0.3", 1))
        raise AssertionError("wrong arguments were accepted")
    except SystemExit as e:
        assert "registered arguments" in str(e), e
    with tempfile.TemporaryDirectory() as root:
        fab(root)
        os.remove(os.path.join(root, "runs", G.name("crop", "0.1", 3), "args.json"))
        try:
            G.decide(root)
            raise AssertionError("a run without args.json was accepted")
        except SystemExit as e:
            assert "no args.json" in str(e), e
    with tempfile.TemporaryDirectory() as root:
        fab(root)
        a = json.load(open(os.path.join(root, "runs", "V128_s0", "args.json")))
        a["aug"] = "crop"
        json.dump(a, open(os.path.join(root, "runs", "V128_s0", "args.json"), "w"))
        try:
            G.decide(root)
            raise AssertionError("a reference with the wrong policy was accepted")
        except SystemExit as e:
            assert "aug" in str(e), e
    print("wrong or missing stored arguments stop the gate: ok")

    with tempfile.TemporaryDirectory() as root:
        fab(root)
        os.makedirs(os.path.join(root, "runs_core"), exist_ok=True)
        import sys
        argv = sys.argv
        sys.argv = ["x", "--root", root]
        try:
            G.main()
            before = open(os.path.join(root, "runs_core", "cb_verdict.json")).read()
            for d in os.listdir(os.path.join(root, "runs")):
                os.remove(os.path.join(root, "runs", d, "readouts.json"))
                if os.path.exists(os.path.join(root, "runs", d, "metrics.csv")):
                    os.remove(os.path.join(root, "runs", d, "metrics.csv"))
            G.main()
        finally:
            sys.argv = argv
        assert open(os.path.join(root, "runs_core", "cb_verdict.json")).read() == before
    print("no-overwrite guard: ok")
    print("all CB-gate tests passed")


if __name__ == "__main__":
    run()

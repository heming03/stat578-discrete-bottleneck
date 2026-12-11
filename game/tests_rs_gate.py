"""Tests of rs_gate.py on fabricated runs (CPU, seconds):  python tests_rs_gate.py"""
import csv
import json
import os
import tempfile

import numpy as np

import rs_gate as G

SHORT = {"SUPPORTED": "S", "REFUTED": "R", "VOID": "V", "INCOMPLETE": "I"}
BASE = dict(births={"A1": 0, "A2": 0, "A3": 0, "A4": 25}, probe={"A1": 67.0, "A2": 67.1, "A3": 67.2, "A4": 67.9})
WORLDS = {
    "A": dict(expect=dict(RS0="S", RS1="S", RS2="S", RS3="S", RS4="S")),                                           # the restart revives the push, nothing else does
    "B": dict(births={"A1": 0, "A2": 0, "A3": 0, "A4": 2}, expect=dict(RS0="S", RS1="R", RS2="S", RS3="R", RS4="S")),   # no recovery
    "C": dict(births={"A1": 0, "A2": 0, "A3": 12, "A4": 30}, expect=dict(RS0="R", RS1="V", RS2="V", RS3="V", RS4="V")),   # the control A3 reached symbols: nothing is inferred
    "D": dict(births={"A1": 0, "A2": 8, "A3": 0, "A4": 25}, expect=dict(RS0="S", RS1="S", RS2="R", RS3="S", RS4="S")),   # the restart alone adds symbols
    "E": dict(births={"A1": 0, "A2": 0, "A3": 0, "A4": 25}, missing=("A4", 1), expect=dict(RS0="S", RS1="I", RS2="S", RS3="I", RS4="I")),
    "F": dict(births={"A1": 0, "A2": 0, "A3": 0, "A4": 25}, probe={"A1": 67.0, "A2": 67.1, "A3": 67.2, "A4": 63.0}, expect=dict(RS0="S", RS1="S", RS2="S", RS3="S", RS4="R")),
    "G": dict(births={"A1": 0, "A2": 0, "A3": 0, "A4": 25}, seed1_only_one=True, expect=dict(RS0="S", RS1="R", RS2="S", RS3="R", RS4="S")),   # A4 reaches 25 in seed 0 but 4 in seed 1: a rule needs both
}


def write_run(root, run, args, probe, used, acc, exp_h, codes=None, ep=None, log=False):
    d = os.path.join(root, "runs", run)
    os.makedirs(d, exist_ok=True)
    json.dump(args, open(os.path.join(d, "args.json"), "w"))
    if probe is not None:
        json.dump({"sender": {"linear": {"acc": probe / 100.0}}}, open(os.path.join(d, "readouts.json"), "w"))
        with open(os.path.join(d, "metrics.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["epoch", "used", "test_acc", "exp_H"])
            for e in range(G.E, 100):
                w.writerow([e, used if (e + 1) % 5 == 0 else "", acc if (e + 1) % 5 == 0 else "", exp_h if (e + 1) % 5 == 0 else ""])
    if codes is not None:
        np.save(os.path.join(d, "codes_e%d.npy" % ep), np.resize(np.array(sorted(codes)), 1000).astype(np.int16))
    if log:
        with open(os.path.join(d, "rslog.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["epoch", "lr", "grad_unused", "grad_used", "gradb_unused", "gradb_used", "disp_unused", "disp_used", "adam_unused", "adam_used", "sqrtv_unused", "sqrtv_used", "nce_bits", "logp_unused_median"])
            for e in range(G.E, 100):
                w.writerow([e, 5e-4, 1e-9, 1e-3, 1e-9, 1e-3, 1e-3, 1e-2, 0.05, 0.9, 1e-9, 1e-3, 1.5 if (e + 1) % 5 == 0 else "", -9.0 if (e + 1) % 5 == 0 else ""])


def fabricate(root, world):
    os.makedirs(os.path.join(root, "runs_core"), exist_ok=True)
    w = WORLDS[world]
    births = dict(BASE["births"], **w.get("births", {}))
    probe = dict(BASE["probe"], **w.get("probe", {}))
    for s in G.SEEDS:
        u0 = 40 + s
        parent_codes = set(range(u0))
        write_run(root, G.parent(s), dict(G.FIXED, seed=s, aug="full", parent_epoch=G.E, stop_after_parent=1, balance_to=None, balance_switch=0, lr_restart_at=0), None, None, None, None, parent_codes, G.E)
        for a in G.ARMS:
            if (a, s) == w.get("missing"):
                continue
            b = births[a]
            if w.get("seed1_only_one") and a == "A4" and s == 1:
                b = 4
            end = parent_codes | set(range(u0, u0 + b))
            write_run(root, G.arm(a, s), dict(G.FIXED, seed=s, aug="full", parent_epoch=0, stop_after_parent=0, rs_log=1, parent_load="runs/x/parent_e50.pt", **G.CELL[a]), probe[a] + 0.1 * s, len(end), 0.2, len(end) - 1.0, end, 100, True)


def main():
    ok = True
    with tempfile.TemporaryDirectory() as t:
        for world, w in WORLDS.items():
            root = os.path.join(t, world)
            fabricate(root, world)
            v = G.decide(root)
            got = {k: SHORT[v[k]["status"]] for k in G.RULES}
            if got != w["expect"]:
                ok = False
                print("world %s: UNEXPECTED %s\n  expected %s" % (world, got, w["expect"]))
                print(G.report(v))
            else:
                print("world %s: ok  %s" % (world, " ".join("%s=%s" % (k, got[k]) for k in G.RULES)))
            if world == "A":
                text = G.report(v)
                assert "restarting the learning rate lets the strong weight" in text and v["RS-D"]["runs"]["A4_s0"]["births"] == 25 and v["RS-D"]["runs"]["A3_s1"]["births"] == 0, text
                assert abs(v["RS-D"]["runs"]["A4_s0"]["adam_unused_first10"] - 0.05) < 1e-12 and v["RS-D"]["runs"]["A4_s0"]["nce_bits_end"] == 1.5
        root = os.path.join(t, "H")
        fabricate(root, "A")
        path = os.path.join(root, "runs", G.arm("A4", 1), "args.json")
        a = json.load(open(path))
        a["lr_restart_at"] = 0
        json.dump(a, open(path, "w"))
        try:
            G.decide(root)
            ok = False
            print("world H: FAILED, wrong arguments accepted")
        except SystemExit as e:
            print("world H: ok  wrong arguments stop the gate (%s)" % str(e)[:80])
        root = os.path.join(t, "I")
        fabricate(root, "A")
        path = os.path.join(root, "runs", G.arm("A1", 0), "args.json")
        a = json.load(open(path))
        a["parent_load"] = None
        json.dump(a, open(path, "w"))
        try:
            G.decide(root)
            ok = False
            print("world I: FAILED, an arm without a parent accepted")
        except SystemExit as e:
            print("world I: ok  an arm that does not name its parent stops the gate (%s)" % str(e)[:60])
    assert ok, "a world did not give the expected verdicts"
    print("all rs_gate tests passed")


if __name__ == "__main__":
    main()

"""Tests of bt_gate.py on fabricated runs (CPU, seconds):  python tests_bt_gate.py"""
import csv
import json
import os
import tempfile

import numpy as np

import bt_gate as G
import cb_gate as CB

REF_USED = {"full": [38, 42, 35, 39, 43], "crop": [21, 24, 23, 21, 24]}
REF_PROBE = {("full", "0.01"): [67.32, 67.29, 67.00, 67.26, 66.62], ("crop", "0.01"): [38.42, 38.20, 36.09, 36.97, 37.62],
             ("full", "cont"): [78.45, 78.56, 78.21, 78.31, 78.47], ("crop", "cont"): [61.11, 60.91, 61.01, 60.93, 61.27],
             ("full", "0.3"): [69.20, 69.46, 69.80, 68.64, 69.71], ("crop", "0.3"): [39.97, 39.84, 40.26, 39.88, 40.48]}
CELL = lambda **kw: dict(dict(u5={"full": 125, "crop": 122}, u100={"full": 125, "crop": 122}, births={"full": 1, "crop": 2}, probe={"full": 69.0, "crop": 40.0}), **kw)
LP_A = CELL(u5={"full": 39, "crop": 23}, u100={"full": 124, "crop": 117}, births={"full": 88, "crop": 96})
WORLDS = {
    "A": dict(ep=CELL(), lp=LP_A, expect=dict(BT0a="S", BT0b="S", BT1="S", BT2="S", BT3="S", BT4="R", BT5="S", BT6="S", BT7="R", BT8="R")),
    "B": dict(ep=CELL(u100={"full": 42, "crop": 25}), lp=CELL(u5={"full": 39, "crop": 23}, u100={"full": 39, "crop": 23}, births={"full": 2, "crop": 1}),
              expect=dict(BT0a="S", BT0b="S", BT1="R", BT2="R", BT3="R", BT4="S", BT5="S", BT6="S", BT7="R", BT8="R")),
    "C": dict(ep=CELL(probe={"full": 69.0, "crop": 55.0}), lp=CELL(u5={"full": 39, "crop": 23}, u100={"full": 124, "crop": 117}, births={"full": 88, "crop": 96}, probe={"full": 69.0, "crop": 55.0}),
              expect=dict(BT0a="S", BT0b="S", BT1="S", BT2="S", BT3="S", BT4="R", BT5="R", BT6="R", BT7="S", BT8="S")),
    "D": dict(ep=CELL(u5={"full": 60, "crop": 55}, u100={"full": 58, "crop": 50}), lp=CELL(u5={"full": 70, "crop": 23}, u100={"full": 124, "crop": 117}, births={"full": 55, "crop": 96}),
              expect=dict(BT0a="R", BT0b="R", BT1="V", BT2="V", BT3="V", BT4="V", BT5="V", BT6="V", BT7="V", BT8="V")),
    "E": dict(ep=CELL(), lp=LP_A, missing="bt_V128_crop_lp_s3",
              expect=dict(BT0a="S", BT0b="I", BT1="I", BT2="I", BT3="S", BT4="R", BT5="I", BT6="S", BT7="I", BT8="R")),
}
SHORT = {"SUPPORTED": "S", "REFUTED": "R", "VOID": "V", "INCOMPLETE": "I"}


def write_run(root, run, args, probe, used, acc):
    """used: {epoch after: count}; metrics rows at every evaluation epoch (index 4, 9, ..., 99)"""
    d = os.path.join(root, "runs", run)
    os.makedirs(d, exist_ok=True)
    json.dump(args, open(os.path.join(d, "args.json"), "w"))
    json.dump({"sender": {"linear": {"acc": probe / 100.0}}}, open(os.path.join(d, "readouts.json"), "w"))
    with open(os.path.join(d, "metrics.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["epoch", "used", "test_acc"])
        last = None
        for e in range(5, 101, 5):
            last = used.get(e, last)
            w.writerow([e - 1, "" if last is None else last, acc])
            w.writerow([e, "", ""])


def fabricate(root, world):
    w = WORLDS[world]
    codes = {}
    for pol in G.POLICIES:
        for s in G.SEEDS:
            for key, dose in (("0.01", 0.01), ("0.3", 0.3)):
                if key == "0.3":
                    args = dict(CB.FIXED, balance=0.3, seed=s, aug=pol)
                    run, used = CB.name(pol, "0.3", s), 128 if pol == "full" else 124
                else:
                    args = dict(CB.REF_FIXED["0.01"], seed=s)
                    if pol == "crop":
                        args["aug"] = "crop"
                    run, used = CB.REF[(pol, "0.01")] % s, REF_USED[pol][s]
                write_run(root, run, args, REF_PROBE[(pol, key)][s], {5: used, 100: used}, 0.18)
            args = dict(CB.REF_FIXED["cont"], seed=s)
            if pol == "crop":
                args["aug"] = "crop"
            write_run(root, CB.REF[(pol, "cont")] % s, args, REF_PROBE[(pol, "cont")][s], {}, 1.0)
            for arm, (w0, w1) in G.ARMS.items():
                c = w[arm]
                run = G.name(pol, arm, s)
                u5, u100, births = c["u5"][pol] + s % 2, c["u100"][pol] + s % 2, c["births"][pol]
                args = dict(G.FIXED, balance=w0, balance_to=w1, seed=s, aug=pol)
                if run != w.get("missing"):
                    write_run(root, run, args, c["probe"][pol] + 0.1 * s, {5: u5, 10: u5, 25: u100, 50: u100, 100: u100}, 0.3)
                    first = np.arange(u5)
                    final = np.concatenate([first[:u100 - births], np.arange(u5, u5 + births)])
                    assert u5 + births <= 128
                    assert len(np.unique(final)) == u100 and (len(set(final) - set(first)) == births), (world, run, u5, u100, births)
                    for e, st in (("5", first), ("10", first), ("25", final), ("50", final), ("final", final)):
                        codes["%s:%s" % (run, e)] = np.resize(st, 1000).astype(np.int16)
    os.makedirs(os.path.join(root, "runs_core", "stability"), exist_ok=True)
    np.savez_compressed(os.path.join(root, "runs_core", "stability", "bt_codes.npz"), **codes)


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
                I0 = v["BT-D"]["interaction"]["0.01"]["mean"]
                assert abs(I0 - 12.28) < 0.01, I0
                text = G.report(v)
                assert "not locked against a later penalty" in text and "depends on the history" in text
        root = os.path.join(t, "F")
        fabricate(root, "A")
        path = os.path.join(root, "runs", G.name("full", "lp", 2), "args.json")
        a = json.load(open(path))
        a["balance_to"] = 0.1
        json.dump(a, open(path, "w"))
        try:
            G.decide(root)
            ok = False
            print("world F: FAILED, wrong arguments accepted")
        except SystemExit as e:
            print("world F: ok  wrong arguments stop the gate (%s)" % str(e)[:80])
    assert ok, "a world did not give the expected verdicts"
    print("all bt_gate tests passed")


if __name__ == "__main__":
    main()

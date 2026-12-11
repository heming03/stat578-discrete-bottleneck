"""Tests of bw_gate.py on fabricated runs (CPU, seconds):  python tests_bw_gate.py"""
import json
import os
import tempfile

import numpy as np

import bw_gate as G
import tests_bt_gate as T

SHORT = {"SUPPORTED": "S", "REFUTED": "R", "VOID": "V", "INCOMPLETE": "I"}
# births per push epoch (full) and the counts: u(P) is the recipe's, u(P + 10) and u(100) follow from the births
WORLDS = {
    "A": dict(births={10: 45, 25: 25, 50: 4}, expect=dict(BW0="S", BW1="S", BW2="S", BW3="R", BW4="S", BW5="S")),
    "B": dict(births={10: 50, 25: 50, 50: 50}, expect=dict(BW0="S", BW1="S", BW2="S", BW3="S", BW4="R", BW5="S")),
    "C": dict(births={10: 2, 25: 2, 50: 2}, expect=dict(BW0="S", BW1="R", BW2="R", BW3="R", BW4="R", BW5="S")),
    "D": dict(births={10: 45, 25: 25, 50: 4}, push={25: 80}, expect=dict(BW0="R", BW1="V", BW2="V", BW3="V", BW4="V", BW5="V")),
    "E": dict(births={10: 45, 25: 25, 50: 4}, missing="bw_V128_full_p50_s3", expect=dict(BW0="I", BW1="I", BW2="I", BW3="I", BW4="I", BW5="I")),
    "F": dict(births={10: 45, 25: 25, 50: 4}, unfrozen="bw_V128_full_p25_s2", expect=dict(BW0="S", BW1="S", BW2="S", BW3="R", BW4="S", BW5="R")),
}


def fabricate(root, world):
    w = WORLDS[world]
    codes = {}
    for pol, p, seeds in G.CELLS:
        for s in seeds:
            run = G.name(pol, p, s)
            if run == w.get("missing"):
                continue
            u_push = w.get("push", {}).get(p, 39) + s % 2
            b = w["births"][p] + (s % 3 if pol == "full" else 0)
            u_end = u_push + b
            u_after = u_end - (10 if run == w.get("unfrozen") else 0)
            args = dict(G.FIXED, balance=0.01, balance_to=0.3, balance_switch=p, seed=s, aug=pol)
            T.write_run(root, run, args, 68.0 + 0.1 * s, {p: u_push, p + 10: u_after, 100: u_end}, 0.3)
            first = np.arange(u_push)
            final = np.concatenate([first, np.arange(u_push, u_push + b)])
            assert u_push + b <= 128 and len(final) == u_end, (world, run)
            for e in ("10", "25", "50", "75"):
                codes["%s:%s" % (run, e)] = np.resize(first if int(e) <= p else final, 1000).astype(np.int16)
            codes["%s:%d" % (run, p)] = np.resize(first, 1000).astype(np.int16)
            codes["%s:final" % run] = np.resize(final, 1000).astype(np.int16)
    os.makedirs(os.path.join(root, "runs_core", "stability"), exist_ok=True)
    np.savez_compressed(os.path.join(root, "runs_core", "stability", "bw_codes.npz"), **codes)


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
                assert "later pushes reach fewer symbols" in text and "constant again within ten epochs" in text, text
                assert v["BW-D"]["cells"]["crop_p25"]["births"] == [25, 25, 25], v["BW-D"]["cells"]["crop_p25"]
        root = os.path.join(t, "G")
        fabricate(root, "A")
        path = os.path.join(root, "runs", G.name("full", 10, 1), "args.json")
        a = json.load(open(path))
        a["balance_switch"] = 5
        json.dump(a, open(path, "w"))
        try:
            G.decide(root)
            ok = False
            print("world G: FAILED, wrong arguments accepted")
        except SystemExit as e:
            print("world G: ok  wrong arguments stop the gate (%s)" % str(e)[:80])
    assert ok, "a world did not give the expected verdicts"
    print("all bw_gate tests passed")


if __name__ == "__main__":
    main()

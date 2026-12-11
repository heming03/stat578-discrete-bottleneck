"""Tests of cu_gate.py on fabricated readouts (CPU, seconds):  python tests_cu_gate.py

A world in which the first half leaves a lasting trace in both directions and more so in the narrow channel, a world without any trace, a world in which only the narrow channel keeps the history, missing runs, and the
no-overwrite guard.  The constant policies are written under the names of the main sweep (V128_s<k>, crop_V128_s<k>, cont_s<k>, crop_cont_s<k>), the curricula under the names of block CU.
"""
import json
import os
import tempfile

import cu_gate as G


def write(root, name, acc):
    d = os.path.join(root, "runs", name)
    os.makedirs(d, exist_ok=True)
    json.dump({"sender": {"linear": {"acc": acc / 100.0}}}, open(os.path.join(d, "readouts.json"), "w"))


NOISE = (0.3, -0.2, 0.1, -0.3, 0.2)


def fab(root, ff=67.0, cc=38.0, fc=47.0, cf=58.0, cont_ff=78.0, cont_cc=61.0, cont_fc=64.0, skip=(), floor=43.4):
    for i, s in enumerate(G.SEEDS_H):
        n = NOISE[i]
        write(root, "V128_s%d" % s, ff + n)
        write(root, "crop_V128_s%d" % s, cc + n)
        write(root, "cu_V128_FC_s%d" % s, fc + n)
        write(root, "cu_V128_CF_s%d" % s, cf + n)
        write(root, "floor_s%d" % s, floor + n / 3)
    for i, s in enumerate(G.SEEDS_C):
        n = NOISE[i]
        write(root, "cont_s%d" % s, cont_ff + n)
        write(root, "crop_cont_s%d" % s, cont_cc + n)
        write(root, "cu_cont_FC_s%d" % s, cont_fc + n)
    for name in skip:
        os.remove(os.path.join(root, "runs", name, "readouts.json"))


def verdict(**kw):
    with tempfile.TemporaryDirectory() as root:
        fab(root, **kw)
        return G.decide(root)


def test_supported():
    v = verdict()                                   # FC - CC = 9; FF - CF = 9; S(V128) = 9/29 = 0.31, S(cont) = 3/17 = 0.18: difference 0.13 < 0.15 -> CU3 refuted
    assert v["CU1"]["status"] == "SUPPORTED" and v["CU2"]["status"] == "SUPPORTED", v
    assert v["CU3"]["status"] == "REFUTED" and abs(v["CU3"]["mean"] - (9 / 29 - 3 / 17)) < 1e-6, v["CU3"]
    v = verdict(cont_fc=62.0)                       # S(cont) = 1/17 = 0.06: the narrow channel keeps more
    assert v["CU3"]["status"] == "SUPPORTED", v["CU3"]
    assert len(v["may_claim"]) == 3 and v["CU4"]["status"] == "DESCRIPTIVE" and len(v["CU4"]["share_V128_all_seeds"]) == 5


def test_no_trace():
    v = verdict(fc=38.0, cf=67.0, cont_fc=61.0)    # the curricula end where the constant policies end
    assert v["CU1"]["status"] == "REFUTED" and v["CU2"]["status"] == "REFUTED" and v["CU3"]["status"] == "REFUTED", v
    assert v["may_claim"] == []


def test_interval_must_exclude_zero():
    with tempfile.TemporaryDirectory() as root:
        fab(root, fc=41.2)                          # a mean difference of 3.2 with a small spread: supported; with a large spread it must not be
        v = G.decide(root)
        assert v["CU1"]["status"] == "SUPPORTED", v["CU1"]
        for i, s in enumerate(G.SEEDS_H):           # add a seed-to-seed spread to the curriculum runs only
            write(root, "cu_V128_FC_s%d" % s, 38.0 + NOISE[i] + (6.0 if i % 2 == 0 else 0.4))
        v = G.decide(root)
        assert v["CU1"]["status"] == "REFUTED" and v["CU1"]["ci95"][0] <= 0, v["CU1"]


def test_floor_flag_and_missing():
    v = verdict(cc=44.0, ff=67.0, fc=50.0)         # the constant crop-only cell within 3 points of the floor
    assert "V128 CC" in v["CU4"]["floor_limited_cells"], v["CU4"]
    v = verdict(skip=("cu_V128_CF_s2", "cu_cont_FC_s1"))
    assert v["CU2"]["status"] == "INCOMPLETE" and v["CU3"]["status"] == "INCOMPLETE" and v["CU1"]["status"] == "SUPPORTED", v


def test_no_overwrite_guard():
    import subprocess
    import sys
    with tempfile.TemporaryDirectory() as root:
        fab(root)
        os.makedirs(os.path.join(root, "runs_core"))
        env = dict(os.environ)
        subprocess.run([sys.executable, os.path.join(G.HERE, "cu_gate.py"), "--root", root], check=True, capture_output=True, env=env)
        before = open(os.path.join(root, "runs_core", "cu_verdict.json")).read()
        for n in os.listdir(os.path.join(root, "runs")):
            if n.startswith("cu_"):
                os.remove(os.path.join(root, "runs", n, "readouts.json"))
        out = subprocess.run([sys.executable, os.path.join(G.HERE, "cu_gate.py"), "--root", root], check=True, capture_output=True, text=True, env=env).stdout
        assert "NOT overwriting" in out and open(os.path.join(root, "runs_core", "cu_verdict.json")).read() == before


if __name__ == "__main__":
    failed = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print("ok    ", name)
            except Exception as e:
                failed += 1
                print("FAILED", name, "->", repr(e)[:500])
    print("all cu-gate tests passed" if not failed else "%d test(s) failed" % failed)
    raise SystemExit(1 if failed else 0)

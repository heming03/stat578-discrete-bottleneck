"""Tests of ladder2_gate.py on fabricated result files.   python tests_ladder2_gate.py"""
import json
import os
import tempfile

import numpy as np

import ladder2_gate as G


def write(path, acc):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump({"sender": {"linear": {"acc": acc / 100.0}}}, open(path, "w"))


def fab(root, fn, noise=0.1, skip=()):
    rng = np.random.default_rng(0)
    for cell, prefix in G.CELLS.items():
        for s in G.SEEDS:
            name = "%s_s%d" % (prefix, s)
            if name in skip:
                continue
            write(os.path.join(root, "runs", name, "readouts.json"), fn(*cell) + noise * rng.standard_normal())


def verdict(fn, **kw):
    with tempfile.TemporaryDirectory() as root:
        fab(root, fn, **kw)
        return G.decide(root)


def additive(a, b, c):
    return 82.0 - 3.0 * a - 0.5 * b - 0.3 * c


def test_additive_world():
    v = verdict(additive)
    assert v["HL2a"]["status"] == "SUPPORTED" and v["HL2b"]["status"] == "SUPPORTED" and v["HL2c"]["status"] == "SUPPORTED", v
    assert abs(v["effects"]["A"]["mean"] + 3.0) < 0.2 and abs(v["effects"]["B"]["mean"] + 0.5) < 0.2
    sh = v["shapley_points"]
    assert abs(sh["A"][0] - 3.0) < 0.2 and abs(sh["B"][0] - 0.5) < 0.2 and abs(sh["C"][0] - 0.3) < 0.2        # additive world: Shapley = the main effects
    assert abs(v["total_gap"] - 3.8) < 0.2


def test_each_rule_can_fail():
    assert verdict(lambda a, b, c: 82.0 - 0.3 * a - 0.5 * b - 2.0 * c)["HL2a"]["status"] == "REFUTED"                     # unsharing is cheap
    assert verdict(lambda a, b, c: 82.0 - 1.5 * a - 2.0 * b - 2.0 * c)["HL2b"]["status"] == "REFUTED"                    # unsharing is a minority of the gap
    assert verdict(lambda a, b, c: 82.0 - 3.0 * a - 0.5 * b - 0.3 * c - 4.0 * a * b)["HL2c"]["status"] == "REFUTED"      # a strong AB interaction
    assert verdict(lambda a, b, c: 82.0 - 0.2 * a - 0.1 * b - 0.1 * c)["HL2b"]["status"] == "UNDEFINED"                  # no gap at all


def test_order_dependence_is_visible():
    # the whole cost appears only when all three are switched together: a path decomposition would depend on the order, the Shapley shares split it equally
    v = verdict(lambda a, b, c: 82.0 - 6.0 * (a * b * c))
    assert v["HL2c"]["status"] == "REFUTED"
    sh = v["shapley_points"]
    assert all(abs(sh[f][0] - 2.0) < 0.2 for f in "ABC")


def test_missing_runs_give_incomplete():
    v = verdict(additive, skip=("simclr_T0.1_sepone_s1",))
    assert all(v[k]["status"] == "INCOMPLETE" for k in ("HL2a", "HL2b", "HL2c")) and v["may_claim"] == []


if __name__ == "__main__":
    failed = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print("ok    ", name)
            except Exception as e:
                failed += 1
                print("FAILED", name, "->", repr(e)[:300])
    print("all ladder2-gate tests passed" if not failed else "%d test(s) failed" % failed)
    raise SystemExit(1 if failed else 0)

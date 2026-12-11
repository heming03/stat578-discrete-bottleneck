"""Tests of ladder_gate.py on fabricated result files.   python tests_ladder_gate.py"""
import json
import os
import tempfile

import ladder_gate as G


def write(root, name, acc):
    p = os.path.join(root, "runs", name, "readouts.json")
    os.makedirs(os.path.dirname(p), exist_ok=True)
    json.dump({"sender": {"linear": {"acc": acc / 100.0}}}, open(p, "w"))


def fab(root, t5=84.7, t1=82.1, l1=81.0, l2=79.8, l3=78.2, game=78.4, skip=()):
    vals = {"simclr_T0.5": (t5, 3), "simclr_T0.1": (t1, 3), "simclr_T0.1_sep": (l1, 3), "simclr_T0.1_seplin": (l2, 3), "simclr_T0.1_gamelike": (l3, 2), "cont": (game, 5)}
    for pre, (val, n) in vals.items():
        for s in range(n):
            if "%s_s%d" % (pre, s) not in skip:
                write(root, "%s_s%d" % (pre, s), val + 0.1 * s)
    for pre, val, n in (("sigk128", 78.6, 2), ("sigk32", 77.3, 2), ("sigk16", 72.2, 2), ("sigk11", 68.8, 2), ("V2048", 70.2, 5), ("sigk7", 63.6, 2), ("V128", 67.1, 5)):
        for s in range(n):
            write(root, "%s_s%d" % (pre, s), val)


def verdict(**kw):
    with tempfile.TemporaryDirectory() as root:
        fab(root, **kw)
        return G.decide(root)


def test_supported_world_and_cost_accounting():
    v = verdict()
    assert v["HL1"]["status"] == "SUPPORTED" and v["HL2"]["status"] == "SUPPORTED", v
    c = v["costs"]
    assert abs(sum(c.values()) - (84.8 - 78.3)) < 0.3 and len(v["may_claim"]) == 2        # the rung costs telescope to the total gap (seed offsets 0.1 s)
    assert v["stage"]["one word, V = 2048"]["mean"] == 70.2 and "Never claim" in G.report(v)


def test_hl1_needs_a_small_weight_sharing_cost_and_a_larger_other_cost():
    assert verdict(l1=78.0, l2=77.9, l3=77.8, game=77.8)["HL1"]["status"] == "REFUTED"           # sharing costs 4 points: outside 2
    assert verdict(l1=81.4, l2=81.2, l3=81.0, game=81.0)["HL1"]["status"] == "REFUTED"           # sharing costs 0.7, heads 0.2, loss 0.2: c1 is the largest
    assert verdict()["HL1"]["status"] == "SUPPORTED"


def test_hl2_validation_gates_the_claims():
    v = verdict(l3=75.0)
    assert v["HL2"]["status"] == "REFUTED" and v["may_claim"] == [], v


def test_missing_runs_give_incomplete():
    v = verdict(skip=("simclr_T0.1_seplin_s2", "simclr_T0.1_seplin_s1"))
    assert v["HL1"]["status"] == "INCOMPLETE" and v["HL2"]["status"] == "INCOMPLETE" and v["may_claim"] == []


if __name__ == "__main__":
    failed = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print("ok    ", name)
            except Exception as e:
                failed += 1
                print("FAILED", name, "->", repr(e))
    print("all ladder-gate tests passed" if not failed else "%d test(s) failed" % failed)
    raise SystemExit(1 if failed else 0)

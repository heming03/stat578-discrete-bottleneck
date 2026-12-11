"""Tests of mq_gate.py on fabricated result files.   python tests_mq_gate.py"""
import json
import os
import tempfile

import mq_gate as G

ATTRS = G.COLOUR + G.LAYOUT


def write(root, name, colour, layout, cls):
    d = os.path.join(root, "runs_core", name)
    os.makedirs(d, exist_ok=True)
    json.dump({"attr": {a: {"bits": colour if a in G.COLOUR else layout, "acc": 0.5} for a in ATTRS}, "class": {"acc": cls / 100.0, "bits": 1.0}}, open(os.path.join(d, "backbone_probes.json"), "w"))


def fab(root, hard=(0.3, 0.2, 70.2), relaxed=(0.7, 0.6, 69.8), skip=()):
    for lab, (pre, n) in G.CELLS.items():
        vals = hard if lab == "hard V=2048" else (relaxed if lab == "relaxed V=4" else (0.5, 0.4, 70.0))
        for s in range(n):
            if "%s_s%d" % (pre, s) not in skip:
                write(root, "%s_s%d" % (pre, s), *vals)


def verdict(**kw):
    with tempfile.TemporaryDirectory() as root:
        fab(root, **kw)
        return G.decide(root)


def test_supported():
    v = verdict()
    assert v["MQ0"]["status"] == "MATCHED" and v["MQ1"]["status"] == "SUPPORTED" and v["MQ2"]["status"] == "SUPPORTED" and len(v["may_claim"]) == 1


def test_rules_can_fail():
    assert verdict(hard=(0.65, 0.2, 70.2))["MQ1"]["status"] == "REFUTED"
    assert verdict(hard=(0.3, 0.55, 70.2))["MQ2"]["status"] == "REFUTED"
    v = verdict(relaxed=(0.7, 0.6, 75.0))                       # not matched: nothing is claimed
    assert v["MQ0"]["status"] == "INVALID" and v["MQ1"]["status"] == "INVALID" and v["may_claim"] == []


def test_missing():
    v = verdict(skip=("V4_relaxed_s1",))
    assert v["MQ0"]["status"] == "INCOMPLETE"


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
    print("all mq-gate tests passed" if not failed else "%d test(s) failed" % failed)
    raise SystemExit(1 if failed else 0)

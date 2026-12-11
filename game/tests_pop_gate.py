"""Tests of pop_gate.py on fabricated result files.   python tests_pop_gate.py"""
import json
import os
import tempfile

import pop_gate as G


def write(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(obj, open(path, "w"))


def fab(root, kappa=0.5, diag=0.35, off=0.40, probe_full=67.5, probe_crop=42.0, cka_pop=0.8, skip=()):
    for s in range(5):
        write(os.path.join(root, "runs", "V128_s%d" % s, "readouts.json"), {"sender": {"linear": {"acc": 0.671}}})
        write(os.path.join(root, "runs", "crop_V128_s%d" % s, "readouts.json"), {"sender": {"linear": {"acc": 0.375}}})
    for s in (0, 1):
        for pre, pr in (("pop3_V128", probe_full), ("pop3_crop_V128", probe_crop)):
            name = "%s_s%d" % (pre, s)
            if name in skip:
                continue
            write(os.path.join(root, "runs_core", "%s_eval.json" % name), {"kappa_mean": kappa, "ari_mean": 0.4, "cka_mean": cka_pop, "acc_diagonal": diag, "acc_off_diagonal": off})
            for k in range(3):
                write(os.path.join(root, "runs", name, "agent%d" % k, "readouts.json"), {"sender": {"linear": {"acc": pr / 100.0}}})
    write(os.path.join(root, "runs_core", "indep_full_eval.json"), {"kappa_mean": 0.01, "ari_mean": 0.12, "cka_mean": 0.61, "acc_diagonal": 0.45, "acc_off_diagonal": 0.008})
    write(os.path.join(root, "runs_core", "indep_crop_eval.json"), {"kappa_mean": 0.01, "ari_mean": 0.08, "cka_mean": 0.42, "acc_diagonal": 0.30, "acc_off_diagonal": 0.008})


def verdict(**kw):
    with tempfile.TemporaryDirectory() as root:
        fab(root, **kw)
        return G.decide(root)


def test_supported_world():
    v = verdict()
    for k in ("HP1", "HP2", "HP3", "HP4", "HP5"):
        assert v[k]["status"] == "SUPPORTED", (k, v[k])
    assert len(v["may_claim"]) == 4 and "Never claim" in G.report(v)


def test_each_rule_can_fail():
    assert verdict(kappa=0.2)["HP1"]["status"] == "REFUTED"
    assert verdict(diag=0.2, off=0.4)["HP2"]["status"] == "REFUTED"            # 0.5 of the trained pairs
    assert verdict(probe_full=65.0)["HP3"]["status"] == "REFUTED"
    assert verdict(cka_pop=0.55)["HP4"]["status"] == "REFUTED"                  # below the independent 0.61
    assert verdict(probe_crop=39.5)["HP5"]["status"] == "REFUTED"               # +2.0 only


def test_missing_runs_give_incomplete():
    v = verdict(skip=("pop3_crop_V128_s1",))
    assert all(v[k]["status"] == "INCOMPLETE" for k in ("HP1", "HP2", "HP3", "HP4", "HP5")) and v["may_claim"] == []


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
    print("all pop-gate tests passed" if not failed else "%d test(s) failed" % failed)
    raise SystemExit(1 if failed else 0)

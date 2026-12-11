"""Tests of f2_gate.py on fabricated result files.   python tests_f2_gate.py"""
import json
import os
import sys
import tempfile

import numpy as np

import f2_gate as G

DS = {"mean_r": 0.62, "mean_g": 0.59, "mean_b": 0.67, "brightness": 0.58, "contrast": 0.61, "saturation": 0.92, "edges": 0.24, "top_minus_bottom": 0.05, "left_minus_right": 0.02}
SUPPORTED_DROPS = {"7 bits": 24.0, "32 bits": 23.0, "128 bits": 21.0, "continuous": 18.0}           # full minus crop-only probe, points
SUPPORTED_G5 = {"7 bits": -0.20, "32 bits": 0.10, "128 bits": 0.20, "continuous": 0.50}            # mean change of the five other colour attributes


def write(root, rel, obj):
    p = os.path.join(root, rel)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    json.dump(obj, open(p, "w"))


def fab(root, drops=None, g5=None, skip=()):
    drops = {**SUPPORTED_DROPS, **(drops or {})}
    g5 = {**SUPPORTED_G5, **(g5 or {})}
    write(root, "runs_core/view_shared_info.json", {"policies": {"full": {a: {"shared_bits": 0.2} for a in G.ATTRS}, "crop": {a: {"shared_bits": 0.2 + DS[a]} for a in G.ATTRS}}})
    rng = np.random.default_rng(0)
    for ch in G.CH:
        for aug in ("full", "crop"):
            for s in G.SEEDS:
                n = G.name(ch, aug, s)
                if n in skip:
                    continue
                acc = 80.0 - (drops[ch] if aug == "crop" else 0.0) + 0.1 * rng.standard_normal()
                write(root, "runs/%s/readouts.json" % n, {"sender": {"linear": {"acc": acc / 100.0}}})
                change = {a: (g5[ch] if a in G.COLOUR5 else 1.1 if a == "saturation" else -0.3 if a != "edges" else 0.0) for a in G.ATTRS}
                write(root, "runs_core/%s/backbone_probes.json" % n, {"attr": {a: {"bits": 0.8 + (change[a] if aug == "crop" else 0.0) + 0.001 * rng.standard_normal()} for a in G.ATTRS}})


def verdict(**kw):
    with tempfile.TemporaryDirectory() as root:
        fab(root, **kw)
        return G.decide(root)


def test_run_names_are_distinct_from_earlier_blocks():
    names = {G.name(ch, aug, s) for ch in G.CH for aug in ("full", "crop") for s in G.SEEDS}
    assert len(names) == 24
    assert not any(n.startswith("simclrb") for n in names)                       # block F1 / H names (temperature 0.5) are never reused
    assert {G.name("continuous", "full", s) for s in G.SEEDS} == {"simclr_T0.1_s0", "simclr_T0.1_s1", "simclr_T0.1_s2"}      # the existing full-augmentation continuous cell
    assert G.name("continuous", "crop", 0) == "simclr_T0.1_crop_s0"


def test_supported_world():
    v = verdict()
    for k in ("F2a", "F2b", "F2c", "F2d", "F2e"):
        assert v[k]["status"] == "SUPPORTED", (k, v[k])
    assert v["F2f"]["status"] == "DESCRIPTIVE" and abs(v["F2f"]["G5"]["7 bits"] - SUPPORTED_G5["7 bits"]) < 0.01
    assert any("replicates" in c for c in v["may_claim"]) and any("temperature" in c for c in v["may_claim"])
    assert abs(v["F2f"]["interaction_I_S"]["7 bits"] - (24.0 - 18.0)) < 0.5


def test_each_rule_can_fail():
    assert verdict(g5={"7 bits": 0.10})["F2a"]["status"] == "REFUTED"                       # the narrow channel does not lose the other colour attributes
    assert verdict(g5={"128 bits": -0.15})["F2b"]["status"] == "REFUTED"                    # the wide channel does not recover them
    assert verdict(g5={"continuous": 0.30})["F2c"]["status"] == "REFUTED"                   # the continuous gain stays below the game's by more than half
    assert verdict(drops={"continuous": 21.9})["F2d"]["status"] == "REFUTED"                # the continuous reference loses as much as at temperature 0.5
    assert verdict(drops={"128 bits": 24.0})["F2e"]["status"] == "REFUTED"                  # the channel's own loss does not fall with capacity
    v = verdict(g5={"7 bits": 0.10})
    assert any("does not replicate" in c for c in v["may_claim"])
    v = verdict(g5={"continuous": 0.30}, drops={"continuous": 21.9})
    assert any("persists at matched temperature" in c for c in v["may_claim"])


def test_thresholds_are_not_on_the_boundary_of_the_expected_effect():
    # the F1 values (temperature 0.5) must not pass F2c, F2d, F2e by construction: they are the 'no effect of temperature' world
    v = verdict(g5={"7 bits": -0.16, "32 bits": 0.11, "128 bits": 0.04, "continuous": 0.24}, drops={"7 bits": 24.29, "32 bits": 23.82, "128 bits": 24.24, "continuous": 21.87})
    assert v["F2a"]["status"] == "SUPPORTED" and v["F2b"]["status"] == "SUPPORTED"          # F1's own post hoc pattern passes the replication rules
    assert v["F2c"]["status"] == "REFUTED" and v["F2d"]["status"] == "REFUTED" and v["F2e"]["status"] == "REFUTED"
    # and the game's values pass them
    v = verdict(g5={"7 bits": -0.25, "32 bits": 0.2, "128 bits": 0.48, "continuous": 0.56}, drops={"7 bits": 22.7, "32 bits": 21.0, "128 bits": 20.0, "continuous": 17.4})
    assert all(v[k]["status"] == "SUPPORTED" for k in ("F2a", "F2b", "F2c", "F2d", "F2e"))


def test_missing_runs():
    v = verdict(skip=("simclrT01b32sig_crop_s1",))                                        # the 32-bit cell is only in the backbone group
    assert all(v[k]["status"] == "INCOMPLETE" for k in ("F2a", "F2b", "F2c"))
    assert v["F2d"]["status"] != "INCOMPLETE"
    v = verdict(skip=("simclrT01b7sig_s0",))
    assert all(v[k]["status"] == "INCOMPLETE" for k in ("F2a", "F2b", "F2c", "F2d", "F2e"))
    v = verdict(skip=("simclr_T0.1_crop_s2",))
    assert all(v[k]["status"] == "INCOMPLETE" for k in ("F2a", "F2b", "F2c", "F2d", "F2e"))


def test_an_incomplete_world_does_not_overwrite_a_complete_verdict():
    with tempfile.TemporaryDirectory() as root:
        fab(root)
        old = sys.argv
        try:
            sys.argv = ["f2_gate.py", "--root", root]
            G.main()
            path = os.path.join(root, "runs_core", "f2_verdict.json")
            first = open(path).read()
            for aug in ("full", "crop"):
                os.remove(os.path.join(root, "runs", G.name("7 bits", aug, 0), "readouts.json"))
                os.remove(os.path.join(root, "runs_core", G.name("7 bits", aug, 0), "backbone_probes.json"))
            for ch in ("128 bits", "continuous"):                                          # make every rule INCOMPLETE
                os.remove(os.path.join(root, "runs", G.name(ch, "crop", 0), "readouts.json"))
                os.remove(os.path.join(root, "runs_core", G.name(ch, "crop", 0), "backbone_probes.json"))
            G.main()
            assert open(path).read() == first
        finally:
            sys.argv = old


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
    print("all f2-gate tests passed" if not failed else "%d test(s) failed" % failed)
    raise SystemExit(1 if failed else 0)

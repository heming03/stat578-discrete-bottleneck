"""Tests of f1_gate.py on fabricated result files.   python tests_f1_gate.py"""
import json
import os
import tempfile

import numpy as np

import f1_gate as G

DS = {"mean_r": 0.62, "mean_g": 0.59, "mean_b": 0.67, "brightness": 0.58, "contrast": 0.61, "saturation": 0.92, "edges": 0.24, "top_minus_bottom": 0.05, "left_minus_right": 0.02}
NARROW = {"mean_r": -0.32, "mean_g": -0.40, "mean_b": -0.17, "brightness": -0.45, "contrast": -0.32, "saturation": 0.97, "edges": -0.18, "top_minus_bottom": -0.69, "left_minus_right": -0.14}


def write(root, rel, obj):
    p = os.path.join(root, rel)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    json.dump(obj, open(p, "w"))


def fab(root, drops=None, mix=None, skip=()):
    drops = drops or {"7 bits": 24.0, "32 bits": 20.0, "128 bits": 17.0, "continuous": 17.4}              # full minus crop-only probe
    mix = {"7 bits": 0.1, "32 bits": 0.3, "128 bits": 0.85, "continuous": 0.95, **(mix or {})}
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
                change = {a: mix[ch] * 2.0 * DS[a] + (1 - mix[ch]) * NARROW[a] for a in G.ATTRS}
                write(root, "runs_core/%s/backbone_probes.json" % n, {"attr": {a: {"bits": 0.8 + (change[a] if aug == "crop" else 0.0) + 0.001 * rng.standard_normal()} for a in G.ATTRS}})


def verdict(**kw):
    with tempfile.TemporaryDirectory() as root:
        fab(root, **kw)
        return G.decide(root)


def test_supported_world():
    v = verdict()
    for k in ("F1a", "F1b", "F1c"):
        assert v[k]["status"] == "SUPPORTED", (k, v[k])
    assert len(v["may_claim"]) == 1


def test_each_rule_can_fail():
    assert verdict(drops={"7 bits": 18.0, "32 bits": 20.0, "128 bits": 17.0, "continuous": 17.4})["F1a"]["status"] == "REFUTED"           # the interaction does not fall with capacity
    assert verdict(mix={"7 bits": 0.9})["F1b"]["status"] == "REFUTED"                                                                  # the narrow channel gains colour too
    assert verdict(mix={"128 bits": 0.05})["F1c"]["status"] == "REFUTED"                                                               # the wide channel behaves like the narrow one
    v = verdict(mix={"7 bits": 0.9})
    assert any("does not carry over" in c for c in v["may_claim"])


def test_missing_runs():
    v = verdict(skip=("simclrb32sig_crop_s1",))
    assert all(v[k]["status"] == "INCOMPLETE" for k in ("F1a", "F1b", "F1c"))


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
    print("all f1-gate tests passed" if not failed else "%d test(s) failed" % failed)
    raise SystemExit(1 if failed else 0)

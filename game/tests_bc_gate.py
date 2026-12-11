"""Tests of bc_gate.py on fabricated result files.   python tests_bc_gate.py
World: the shared-bit change dS ranks the attributes; a wide channel's backbone change follows dS, a narrow one's puts everything on saturation."""
import json
import os
import tempfile

import numpy as np

import bc_gate as G

NARROW = {"mean_r": -0.32, "mean_g": -0.40, "mean_b": -0.17, "brightness": -0.45, "contrast": -0.32, "saturation": 0.97, "edges": -0.18, "top_minus_bottom": -0.69, "left_minus_right": -0.14}   # the measured V = 128 pattern
DS = {"mean_r": 0.62, "mean_g": 0.59, "mean_b": 0.67, "brightness": 0.58, "contrast": 0.61, "saturation": 0.92, "edges": 0.24, "top_minus_bottom": 0.05, "left_minus_right": 0.02}


def write(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(obj, open(path, "w"))


def fab(root, mix=None, skip=()):
    mix = {"V128": 0.1, "V2048": 0.2, "7 bits": 0.15, "128 bits": 0.85, "continuous": 0.95, **(mix or {})}          # weight of the graded (follows dS) part of the change
    write(os.path.join(root, "runs_core", "view_shared_info.json"), {"policies": {"full": {a: {"shared_bits": 0.2} for a in G.ATTRS}, "crop": {a: {"shared_bits": 0.2 + DS[a]} for a in G.ATTRS}}})
    rng = np.random.default_rng(0)
    for lab, (fp, cp, nf, nc) in G.CHANNELS.items():
        w = mix[lab]
        change = {a: w * 2.0 * DS[a] + (1 - w) * NARROW[a] for a in G.ATTRS}                                          # graded part follows dS, the rest is the narrow-channel pattern (one winner: saturation)
        for k, (prefix, n) in enumerate(((fp, nf), (cp, nc))):
            for s in range(n):
                name = "%s_s%d" % (prefix, s)
                if name in skip:
                    continue
                base = {a: 0.8 for a in G.ATTRS}
                bits = {a: base[a] + (change[a] if k == 1 else 0.0) + 0.001 * rng.standard_normal() for a in G.ATTRS}
                write(os.path.join(root, "runs_core", name, "backbone_probes.json"), {"attr": {a: {"bits": bits[a], "acc": 0.5} for a in G.ATTRS}})


def verdict(**kw):
    with tempfile.TemporaryDirectory() as root:
        fab(root, **kw)
        return G.decide(root)


def test_supported_world():
    v = verdict()
    for k in ("BC1", "BC2", "BC3"):
        assert v[k]["status"] == "SUPPORTED", (k, v[k], v["channels"])
    assert len(v["may_claim"]) == 2 and "Never claim" in G.report(v)


def test_each_rule_can_fail():
    assert verdict(mix={"V2048": -0.2})["BC1"]["status"] == "REFUTED"                   # V2048 worse than the narrow channel
    assert verdict(mix={"128 bits": 0.1})["BC2"]["status"] == "REFUTED"                 # the wide bit channel behaves like the narrow one
    assert verdict(mix={"128 bits": 0.6, "V2048": 0.3})["BC3"]["status"] in ("SUPPORTED", "REFUTED")          # the share ordering follows the mix: must run
    assert verdict(mix={"continuous": 0.0})["BC3"]["status"] == "REFUTED"                # the continuous channel puts everything on saturation


def test_five_seed_table():
    with tempfile.TemporaryDirectory() as root:
        orig = dict(G.CHANNELS)
        try:
            G.CHANNELS.clear()
            G.CHANNELS.update(G.CHANNELS5)                       # the fabricated world writes the cells that CHANNELS lists
            fab(root)
        finally:
            G.CHANNELS.clear()
            G.CHANNELS.update(orig)
        v5 = G.decide(root, G.CHANNELS5)
        assert all(v5[k]["status"] == "SUPPORTED" for k in ("BC1", "BC2", "BC3")), v5
        assert G.decide(root)["BC1"]["status"] in ("SUPPORTED", "REFUTED")      # the registered table still runs on the same files


def test_missing_runs_give_incomplete():
    v = verdict(skip=("crop_sigk128_s1",))
    assert all(v[k]["status"] == "INCOMPLETE" for k in ("BC1", "BC2", "BC3")) and v["may_claim"] == []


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
    print("all bc-gate tests passed" if not failed else "%d test(s) failed" % failed)
    raise SystemExit(1 if failed else 0)

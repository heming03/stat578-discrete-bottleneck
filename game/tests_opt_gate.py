"""Tests of opt_gate.py on fabricated result files.   python tests_opt_gate.py"""
import csv
import json
import os
import tempfile

import numpy as np

import opt_gate as G

ATTRS = G.COLOUR + G.LAYOUT


def write_probe(root, name, acc):
    d = os.path.join(root, "runs", name)
    os.makedirs(d, exist_ok=True)
    json.dump({"sender": {"linear": {"acc": acc / 100.0}}}, open(os.path.join(d, "readouts.json"), "w"))


def write_grad(root, name, cos_late, cos_early=0.2):
    d = os.path.join(root, "runs", name)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "gradlog.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["epoch", "sender_norm", "sender_cos"])
        for e in range(200):
            w.writerow([e, 1.0, cos_late if e >= 180 else cos_early])


def write_bp(root, name, epoch, colour_bits, layout_bits=0.3, cls=60.0):
    d = os.path.join(root, "runs_core", "%s_e%d" % (name, epoch))
    os.makedirs(d, exist_ok=True)
    attr = {a: {"bits": colour_bits if a in G.COLOUR else layout_bits, "acc": 0.5} for a in ATTRS}
    json.dump({"attr": attr, "class": {"acc": cls / 100.0, "bits": 1.5}}, open(os.path.join(d, "backbone_probes.json"), "w"))


def fab(root, p200=None, cos_hard=0.05, cos_cont=0.15, hard_colour=(0.6, 0.3), cont_colour=(0.9, 0.9), skip=()):
    rng = np.random.default_rng(0)
    base200 = p200 or {("cont", "full"): 80.0, ("V128", "full"): 70.0, ("cont", "crop"): 64.0, ("V128", "crop"): 40.0}
    for ch in ("cont", "V128"):
        for aug in ("full", "crop"):
            for s in G.SEEDS:
                n = "opt_%s_%s_s%d" % (ch, aug, s)
                if n not in skip:
                    write_probe(root, n, base200[(ch, aug)] + 0.1 * rng.standard_normal())
                    write_grad(root, n, cos_hard if ch == "V128" else cos_cont)
                    c0, c1 = (hard_colour if (ch == "V128" and aug == "crop") else cont_colour)
                    for e in G.EPOCHS:
                        write_bp(root, n, e, c0 + (c1 - c0) * (e - 20) / 180.0)
                write_probe(root, "%s_s%d" % (G.REF[(ch, aug)], s), {("cont", "full"): 78.4, ("V128", "full"): 67.1, ("cont", "crop"): 61.0, ("V128", "crop"): 37.5}[(ch, aug)])
    for s in G.SEEDS:
        write_grad(root, "opt_V128relaxed_full_s%d" % s, 0.1)


def verdict(**kw):
    with tempfile.TemporaryDirectory() as root:
        fab(**{"root": root, **kw})
        return G.decide(root)


def test_supported_world():
    v = verdict()
    for k in ("OPT1", "OPT2", "OPT3"):
        assert v[k]["status"] == "SUPPORTED", (k, v[k])
    assert v["OPT4"]["status"] == "DESCRIPTIVE" and len(v["may_claim"]) == 2


def test_each_rule_can_fail():
    closes = {("cont", "full"): 80.0, ("V128", "full"): 75.0, ("cont", "crop"): 64.0, ("V128", "crop"): 62.0}      # the gap closes with more training
    v = verdict(p200=closes)
    assert v["OPT1"]["status"] == "REFUTED" and any("optimisation" in c for c in v["may_claim"])
    assert verdict(cos_hard=0.3, cos_cont=0.1)["OPT2"]["status"] == "REFUTED"                                         # hard gradients agree more
    assert verdict(hard_colour=(0.6, 0.55))["OPT3"]["status"] == "REFUTED"                                            # no erasure
    assert verdict(cont_colour=(0.9, 0.6))["OPT3"]["status"] == "REFUTED"                                             # the continuous channel erases too


def test_missing_runs_give_incomplete():
    v = verdict(skip=("opt_V128_crop_s1",))
    assert v["OPT1"]["status"] == "INCOMPLETE" and v["OPT2"]["status"] == "INCOMPLETE" and v["OPT3"]["status"] == "INCOMPLETE"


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
    print("all opt-gate tests passed" if not failed else "%d test(s) failed" % failed)
    raise SystemExit(1 if failed else 0)

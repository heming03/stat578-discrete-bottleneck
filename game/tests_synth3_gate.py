"""Tests of synth3_gate.py on fabricated result files.   python tests_synth3_gate.py"""
import json
import os
import shutil
import tempfile

import numpy as np

import synth3_gate as G

F = G.FACTORS
HERE = os.path.dirname(os.path.abspath(__file__))
FLOOR = {"shape": 0.12, "colour": 1.42, "pos": 2.76, "scale": 0.25, "bg": 1.0}
STEPS = (300, 1000, 2500, 6000, 12000, 18000, 36000, 54000)


def write(root, name, phi, change=None, acc=0.05, dyn_steps=()):
    d = os.path.join(root, "runs_synth", name)
    os.makedirs(d, exist_ok=True)
    change = change or {}
    ph = {f: float(phi.get(f, 0.0)) for f in F}
    dyn = [{"step": 0, "sender": FLOOR}] + [{"step": st, "sender": FLOOR, "word": {"mi_frac": ph}} for st in dyn_steps]
    json.dump({"word": {"mi_frac": ph}, "sender": {f: {"bits": FLOOR[f] + change.get(f, 0.0)} for f in F}, "dynamics": dyn, "game": {"acc": acc}}, open(os.path.join(d, "eval.json"), "w"))


def fab(root, shape8=0.05, shape8_c05=0.6, shape64=0.8, bg54=0.95, colour54=0.02, skip=(), tracking=True, constant=False, shares="good"):
    rng = np.random.default_rng(1)
    for V in G.VS:
        for c in G.CONTRASTS:
            for s in G.SEEDS:
                n = G.w3_name(V, c, s)
                if n in skip:
                    continue
                if constant:
                    ph = {"shape": 0.0}
                    ch = {}
                else:
                    if V == 64:
                        ph = {"shape": shape64, "pos": 0.6}
                    elif V == 8:
                        ph = {"shape": shape8 if c == 1.0 else shape8_c05, "bg": 0.9 if c == 1.0 else 0.1, "pos": 0.0 if c == 1.0 else 0.8}
                    else:
                        ph = {"bg": 0.95, "shape": 0.02} if c == 1.0 else {"pos": 0.9, "shape": 0.02}
                    ph = {f: ph.get(f, 0.0) + 0.02 * float(rng.random()) for f in F}
                    ch = {f: (1.6 * ph[f] - 0.4 if tracking else float(rng.standard_normal())) for f in F}
                write(root, n, ph, ch)
    for s in G.SEEDS:
        write(root, "syn_cs_V4_s%d" % s, {"bg": 1.0})
        for tag, bg, col in (("t18k", 0.97, 0.01), ("t54k", bg54, colour54)):
            n = G.dur_name(tag, s)
            if n not in skip:
                write(root, n, {"bg": bg, "colour": col}, dyn_steps=STEPS)
    if shares != "none":
        rows = []
        for c, sh in ((1.0, {"shape": 0.003, "colour": 0.007, "pos": 0.015, "scale": 0.001, "bg": 0.85}), (0.05, {"shape": 0.004, "colour": 0.30 if shares == "salience_trap" else 0.075, "pos": 0.12, "scale": 0.007, "bg": 0.03})):
            for s in G.SEEDS:
                rows.append({"run": "x", "contrast": c, "seed": s, "sender": {"share": sh, "bits": {}}})
        os.makedirs(os.path.join(root, "runs_synth"), exist_ok=True)
        json.dump(rows, open(os.path.join(root, "runs_synth", "accessibility_e2.json"), "w"))


def verdict(**kw):
    with tempfile.TemporaryDirectory() as root:
        fab(root, **kw)
        os.makedirs(os.path.join(root, "runs_core"), exist_ok=True)
        shutil.copy(os.path.join(HERE, "runs_core", "synth_theory_predictions_w3.json"), os.path.join(root, "runs_core"))
        return G.decide(root)


def test_class_not_taken_world():
    v = verdict(shares="salience_trap")
    assert v["EC1"]["status"] == "REFUTED" and v["EC2"]["status"] == "SUPPORTED", (v["EC1"], v["EC2"])
    for k in ("EC3", "EC4", "EC5", "EC7", "EC8"):
        assert v[k]["status"] == "SUPPORTED", (k, v[k])
    assert v["EC6"]["status"] == "REFUTED" and v["EC9"]["status"] == "DESCRIPTIVE"
    assert len(v["may_claim"]) >= 5, v["may_claim"]
    assert "t54k" in v["EC9"]["long_runs_word_by_step"] and "54000" in v["EC9"]["long_runs_word_by_step"]["t54k"], v["EC9"]["long_runs_word_by_step"].keys()


def test_class_taken_world():
    v = verdict(shape8=0.9, shape8_c05=0.95)
    assert v["EC1"]["status"] == "SUPPORTED" and v["EC2"]["status"] == "REFUTED" and v["EC3"]["status"] == "VOID", (v["EC1"], v["EC2"], v["EC3"])


def test_intermediate_world():
    v = verdict(shape8=0.4)
    assert v["EC1"]["status"] == "REFUTED" and v["EC2"]["status"] == "REFUTED" and v["EC3"]["status"] == "VOID"


def test_migration_and_lock_in():
    v = verdict(bg54=0.1, colour54=0.6)
    assert v["EC5"]["status"] == "REFUTED" and v["EC6"]["status"] == "SUPPORTED"
    v = verdict(bg54=0.5, colour54=0.1)
    assert v["EC5"]["status"] == "REFUTED" and v["EC6"]["status"] == "REFUTED"


def test_backbone_rule():
    assert verdict(tracking=False)["EC7"]["status"] == "REFUTED"
    assert verdict(constant=True)["EC7"]["status"] == "NOT TESTABLE"


def test_product_predictor_rule():
    v = verdict(shares="salience_trap")                        # colour is the most visible factor at c = 0.05 but carries no information in W3: the product predictor avoids it
    assert v["EC8"]["status"] == "SUPPORTED", v["EC8"]
    v = verdict(shares="good")                                  # visibility-only and the product predictor agree everywhere: not strictly better
    assert v["EC8"]["status"] == "REFUTED", v["EC8"]


def test_missing():
    v = verdict(skip=(G.w3_name(8, 1.0, 2), G.dur_name("t54k", 3)))
    assert v["EC1"]["status"] == "INCOMPLETE" and v["EC2"]["status"] == "INCOMPLETE" and v["EC3"]["status"] == "INCOMPLETE"
    assert v["EC5"]["status"] == "INCOMPLETE" and v["EC6"]["status"] == "INCOMPLETE" and v["EC4"]["status"] == "SUPPORTED"
    v = verdict(shares="none")
    assert v["EC8"]["status"] == "INCOMPLETE" and v["EC1"]["status"] != "INCOMPLETE"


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
    print("all synth3-gate tests passed" if not failed else "%d test(s) failed" % failed)
    raise SystemExit(1 if failed else 0)

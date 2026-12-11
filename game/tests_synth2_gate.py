"""Tests of synth2_gate.py on fabricated result files.   python tests_synth2_gate.py"""
import json
import os
import tempfile

import numpy as np

import synth2_gate as G

F = G.FACTORS


def write(root, name, phi, change=None, floor_bg=1.0, acc=0.05):
    d = os.path.join(root, "runs_synth", name)
    os.makedirs(d, exist_ok=True)
    change = change or {}
    fl = {"shape": 0.12, "colour": 1.42, "pos": 2.76, "scale": 0.25, "bg": floor_bg}
    json.dump({"word": {"mi_frac": {f: float(phi.get(f, 0.0)) for f in F}}, "sender": {f: {"bits": fl[f] + change.get(f, 0.0)} for f in F}, "dynamics": [{"sender": fl}], "game": {"acc": acc}}, open(os.path.join(d, "eval.json"), "w"))


# initial variance shares (a calibration-like table): the background dominates at c = 1 and falls with the contrast
SHARE_BG = {1.0: 0.85, 0.5: 0.68, 0.25: 0.40, 0.1: 0.11, 0.05: 0.03}
SHARE_COLOUR = {1.0: 0.007, 0.5: 0.02, 0.25: 0.043, 0.1: 0.063, 0.05: 0.075}


def fab(root, switch_at=0.25, flat=False, skip=(), tracking=True, shares=True, shares_wrong=False):
    """Word of the dose-response runs: the background while c > switch_at... (c <= switch_at: the colour), flat=True: the background at every contrast."""
    rng = np.random.default_rng(0)
    for V in (4, 8):
        for c in G.CONTRASTS:
            for s in G.SEEDS5:
                n = G.run_name(V, c, s)
                if n in skip:
                    continue
                col = (not flat) and c <= switch_at
                ph = {"colour": 0.9 if col else 0.05, "bg": 0.1 if col else 0.95}
                write(root, n, ph, acc=0.06 if (V == 8 and c == 0.05 and col) else 0.04)
    for cond in ("w2cs", "w2cu"):
        for V in (4, 8, 16, 64):
            for s in G.SEEDS3:
                n = "syn2_%s_V%d_s%d" % (cond, V, s)
                if n in skip:
                    continue
                ph = {f: float(rng.random()) * 0.9 for f in F}
                ch = {f: (1.6 * ph[f] - 0.8 if tracking else float(rng.standard_normal())) + 0.1 * float(rng.standard_normal()) for f in F}
                write(root, n, ph, ch)
    if shares:
        rows = []
        for c in G.CONTRASTS:
            for s in G.SEEDS5:
                bg = 0.85 if shares_wrong else SHARE_BG[c]                 # wrong: the contrast did not lower the background's share
                sh = {"shape": 0.003, "colour": SHARE_COLOUR[c], "pos": 0.05, "scale": 0.005, "bg": bg}
                rows.append({"run": G.run_name(4, c, s), "contrast": c, "seed": s, "sender": {"share": sh, "bits": {}}})
        os.makedirs(os.path.join(root, "runs_synth"), exist_ok=True)
        json.dump(rows, open(os.path.join(root, "runs_synth", "accessibility_e2.json"), "w"))


def verdict(**kw):
    with tempfile.TemporaryDirectory() as root:
        fab(root, **kw)
        os.makedirs(os.path.join(root, "runs_core"), exist_ok=True)
        return G.decide(root)


def test_supported_world():
    v = verdict()
    for k in ("ES1", "ES2", "ES3", "ES4", "ES5", "ES6"):
        assert v[k]["status"] == "SUPPORTED", (k, v[k])
    assert v["ES7"]["status"] == "DESCRIPTIVE" and len(v["may_claim"]) == 3, v["may_claim"]


def test_flat_world_refutes_the_dose_response():
    v = verdict(flat=True)
    assert v["ES1"]["status"] == "REFUTED" and v["ES2"]["status"] == "REFUTED" and v["ES3"]["status"] == "SUPPORTED", v
    assert any("not explained" in m for m in v["may_claim"])


def test_each_rule_can_fail():
    assert verdict(switch_at=0.0)["ES1"]["status"] == "REFUTED"                    # the colour never wins
    assert verdict(switch_at=0.0)["ES2"]["status"] == "REFUTED"
    assert verdict(tracking=False)["ES5"]["status"] == "REFUTED"
    v = verdict(shares_wrong=True)                                                   # the manipulation did not lower the background's share
    assert v["ES3"]["status"] == "REFUTED" and not any("depends on how visible" in m for m in v["may_claim"]), v["ES3"]
    assert verdict(flat=True)["ES6"]["status"] in ("REFUTED", "SUPPORTED")          # defined either way


def test_acc_rule():
    with tempfile.TemporaryDirectory() as root:
        fab(root)
        for s in G.SEEDS5:
            write(root, G.run_name(8, 0.05, s), {"colour": 0.9, "bg": 0.1}, acc=0.03)
        os.makedirs(os.path.join(root, "runs_core"), exist_ok=True)
        assert G.decide(root)["ES4"]["status"] == "REFUTED"


def test_missing_runs_and_files():
    v = verdict(skip=(G.run_name(4, 0.05, 2), "syn2_w2cu_V64_s1"))
    assert v["ES1"]["status"] == "INCOMPLETE" and v["ES5"]["status"] == "INCOMPLETE" and v["ES2"]["status"] == "INCOMPLETE" and v["ES4"]["status"] == "SUPPORTED"
    v = verdict(shares=False)
    assert v["ES3"]["status"] == "INCOMPLETE" and v["ES6"]["status"] == "INCOMPLETE" and v["ES1"]["status"] == "SUPPORTED"


def test_predictors():
    cvi = {"shape": 0.6, "colour": 3.0, "pos": 0.8, "scale": 0.3, "bg": 0.43}
    p = G.predictors(cvi, {"shape": 0.003, "colour": 0.007, "pos": 0.015, "scale": 0.001, "bg": 0.85})
    assert p == {"information": "colour", "salience": "bg", "product": "bg"}, p
    p = G.predictors(cvi, {"shape": 0.003, "colour": 0.06, "pos": 0.12, "scale": 0.006, "bg": 0.11})
    assert p == {"information": "colour", "salience": "pos", "product": "colour"}, p


if __name__ == "__main__":
    failed = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print("ok    ", name)
            except Exception as e:
                failed += 1
                print("FAILED", name, "->", repr(e)[:400])
    print("all synth2-gate tests passed" if not failed else "%d test(s) failed" % failed)
    raise SystemExit(1 if failed else 0)

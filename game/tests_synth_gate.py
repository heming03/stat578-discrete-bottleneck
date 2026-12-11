"""Tests of synth_gate.py on fabricated result files.   python tests_synth_gate.py
The fabricated 'supported world' is the finite-alphabet theory attenuated by 0.8 for the word shares, plus backbone numbers that follow the pilot's pattern (the narrow channel keeps the colour and
erases the background; the continuous channel keeps everything)."""
import json
import os
import shutil
import tempfile

import numpy as np

import synth_data as S
import synth_gate as G

HERE = os.path.dirname(os.path.abspath(__file__))
THEORY = json.load(open(os.path.join(HERE, "runs_core", "synth_theory_predictions.json")))
FLOOR = {"shape": 0.12, "colour": 1.42, "pos": 2.76, "scale": 0.25, "bg": 2.0}


def write(root, name, rec):
    d = os.path.join(root, "runs_synth", name)
    os.makedirs(d, exist_ok=True)
    json.dump(rec, open(os.path.join(d, "eval.json"), "w"))


def theory_phi(cond, v):
    return {f: max(0.0, THEORY["conditions"][cond]["per_V"][str(v)]["phi"][f]) for f in S.FACTORS}


def dose_phi(eps, v=8):
    name = {"0.2": "dose_colour_0.2", "0.5": "dose_colour_0.5", "0.8": "dose_colour_0.8"}[eps]
    return {f: max(0.0, THEORY["conditions"][name]["per_V"][str(v)]["phi"][f]) for f in S.FACTORS}


def bits(cond, chan, shape_extra=0.0):
    """Backbone bits: narrow channel keeps the selected factor and erases what it does not use; the continuous channel keeps everything."""
    if chan == "cont":
        b = {"shape": 1.5 + (0.1 if cond == "cu" else 0.0), "colour": 3.0 if cond == "cs" else 0.01, "pos": 3.17, "scale": 1.2, "bg": 2.0}
    else:
        b = {"shape": 0.3, "colour": 3.0 if cond == "cs" else 0.01, "pos": 3.1, "scale": 0.6, "bg": 0.01 if cond == "cs" else 2.0}
        if chan == 64:
            b["shape"] = 0.5 if cond == "cs" else 1.2 + shape_extra
    return b


def make(root, name, phi, b, rng, noise=0.02):
    write(root, name, {"word": {"mi_frac": {f: float(min(1.0, max(0.0, phi.get(f, 0.0) + noise * rng.standard_normal()))) for f in S.FACTORS}},
                       "sender": {f: {"bits": float(b[f] + noise * rng.standard_normal())} for f in S.FACTORS}, "dynamics": [{"sender": dict(FLOOR)}]})


def fab(root, scale=0.8, skip=(), tweak=None):
    os.makedirs(os.path.join(root, "runs_core"), exist_ok=True)
    shutil.copy(os.path.join(HERE, "runs_core", "synth_theory_predictions.json"), os.path.join(root, "runs_core"))
    rng = np.random.default_rng(0)
    cond_name = {"cs": "colour_shared", "cu": "colour_unshared"}
    for cond in ("cs", "cu"):
        for v in G.VS:
            for s in G.SEEDS5:
                name = "syn_%s_V%d_s%d" % (cond, v, s)
                if name not in skip:
                    make(root, name, {f: scale * p for f, p in theory_phi(cond_name[cond], v).items()}, bits(cond, v), rng)
        for s in G.SEEDS5:
            name = "syn_%s_cont_s%d" % (cond, s)
            if name not in skip:
                make(root, name, {}, bits(cond, "cont"), rng)
    for d in G.DOSES:
        for s in G.SEEDS5:
            name = "syn_d%s_V8_s%d" % (d, s)
            if name not in skip:
                make(root, name, {f: scale * p for f, p in dose_phi(d).items()}, bits("cs" if d == "0.2" else "cu", 8), rng)
    for s in G.SEEDS5:
        name = "syn_cs_V8_long_s%d" % s
        if name not in skip:
            make(root, name, {f: scale * p for f, p in theory_phi("colour_shared", 8).items()}, bits("cs", 8), rng)
    for s in G.SEEDS3:
        name = "rn_cs_V8_s%d" % s
        if name not in skip:
            make(root, name, {f: 0.9 * scale * p for f, p in theory_phi("colour_shared", 8).items()}, bits("cs", 8), rng)
    if tweak:
        tweak(root, rng)


def verdict(**kw):
    with tempfile.TemporaryDirectory() as root:
        fab(root, **kw)
        return G.decide(root)


def retouch(root, name_fmt, seeds, fn):
    for s in seeds:
        p = os.path.join(root, "runs_synth", name_fmt % s, "eval.json")
        r = json.load(open(p))
        fn(r)
        json.dump(r, open(p, "w"))


def test_supported_world():
    v = verdict()
    for k in ("SE1", "SE2", "SE3", "SE4", "SE5", "SE6", "SE7", "SE8", "SE9", "SE10"):
        assert v[k]["status"] == "SUPPORTED", (k, v[k])
    assert len(v["may_claim"]) == 3


def test_each_rule_can_fail():
    def flat(root, rng):          # the narrow word ignores the colour in CS
        retouch(root, "syn_cs_V8_s%d", G.SEEDS5, lambda r: r["word"]["mi_frac"].update(colour=0.2))
    assert verdict(tweak=flat)["SE1"]["status"] == "REFUTED"
    def unshared_leak(root, rng):  # the unshared colour is still selected
        retouch(root, "syn_cu_V8_s%d", G.SEEDS5, lambda r: r["word"]["mi_frac"].update(colour=0.5))
    assert verdict(tweak=unshared_leak)["SE2"]["status"] == "REFUTED"
    def early(root, rng):          # further factors already at V = 8
        retouch(root, "syn_cs_V8_s%d", G.SEEDS5, lambda r: r["word"]["mi_frac"].update(pos=0.6))
    assert verdict(tweak=early)["SE3"]["status"] == "REFUTED"
    def never_admits(root, rng):   # no further factor even at V = 256
        retouch(root, "syn_cs_V256_s%d", G.SEEDS5, lambda r: r["word"]["mi_frac"].update(shape=0.0, pos=0.0, scale=0.0, bg=0.0))
    assert verdict(tweak=never_admits)["SE3"]["status"] == "REFUTED"
    def one_factor(root, rng):     # one further factor at V = 256 is enough for SE3 but not for the theory-specific SE3b
        retouch(root, "syn_cs_V256_s%d", G.SEEDS5, lambda r: r["word"]["mi_frac"].update(shape=0.0, scale=0.0, bg=0.0, pos=0.9))
    v1 = verdict(tweak=one_factor)
    assert v1["SE3"]["status"] == "SUPPORTED" and v1["SE3"]["SE3b_two_or_more_at_V256"] is False
    def no_shift(root, rng):
        retouch(root, "syn_cu_V64_s%d", G.SEEDS5, lambda r: r["word"]["mi_frac"].update(shape=0.1))
    assert verdict(tweak=no_shift)["SE4"]["status"] == "REFUTED"
    def no_interaction(root, rng):
        retouch(root, "syn_cu_cont_s%d", G.SEEDS5, lambda r: r["sender"]["shape"].update(bits=2.5))
    assert verdict(tweak=no_interaction)["SE5"]["status"] == "REFUTED"
    def no_switch(root, rng):
        retouch(root, "syn_d0.5_V8_s%d", G.SEEDS5, lambda r: r["word"]["mi_frac"].update(colour=0.8))
    assert verdict(tweak=no_switch)["SE6"]["status"] == "REFUTED"
    def drifts(root, rng):
        retouch(root, "syn_cs_V8_long_s%d", G.SEEDS5, lambda r: r["word"]["mi_frac"].update(colour=0.3))
    assert verdict(tweak=drifts)["SE7"]["status"] == "REFUTED"
    def keeps_bg(root, rng):
        retouch(root, "syn_cs_V8_s%d", G.SEEDS5, lambda r: r["sender"]["bg"].update(bits=1.9))
    assert verdict(tweak=keeps_bg)["SE8"]["status"] == "REFUTED"
    def resnet_fails(root, rng):
        retouch(root, "rn_cs_V8_s%d", G.SEEDS3, lambda r: r["word"]["mi_frac"].update(colour=0.1))
    assert verdict(tweak=resnet_fails)["SE9"]["status"] == "REFUTED"
    def theory_wrong(root, rng):
        for cond in ("cs", "cu"):
            for v in G.VS:
                retouch(root, "syn_%s_V%d_s%%d" % (cond, v), G.SEEDS5, lambda r: r["word"]["mi_frac"].update({f: float(rng.random()) for f in S.FACTORS}))
    assert verdict(tweak=theory_wrong)["SE10"]["status"] == "REFUTED"


def test_supplementary_theory_v2():
    with tempfile.TemporaryDirectory() as root:
        fab(root)
        shutil.copy(os.path.join(HERE, "runs_core", "synth_theory_predictions.json"), os.path.join(root, "runs_core", "synth_theory_predictions_v2.json"))
        v = G.decide(root)
    assert v["SE10b"]["status"] == "SUPPLEMENTARY" and v["SE10b"]["spearman_v2"] > 0.6


def test_missing_runs_give_incomplete():
    v = verdict(skip=("syn_cs_V8_s3", "syn_cu_cont_s0"))
    assert v["SE1"]["status"] == "INCOMPLETE" and v["SE5"]["status"] == "INCOMPLETE" and v["SE8"]["status"] == "INCOMPLETE"
    assert v["SE4"]["status"] == "SUPPORTED"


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
    print("all synth-gate tests passed" if not failed else "%d test(s) failed" % failed)
    raise SystemExit(1 if failed else 0)

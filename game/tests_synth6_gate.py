"""Tests of synth6_gate.py on fabricated result files.   python tests_synth6_gate.py"""
import json
import os
import sys
import tempfile

import numpy as np

import synth6_gate as G

FACTORS = G.FACTORS


def write(root, name, obj):
    p = os.path.join(root, "runs_synth", name, "eval.json")
    os.makedirs(os.path.dirname(p), exist_ok=True)
    json.dump(obj, open(p, "w"))


def phi_vec(shape=0.0, colour=0.0, bg=0.0):
    return {"shape": shape, "colour": colour, "pos": 0.01, "scale": 0.01, "bg": bg}


def fab(root, skip=(), override=None):
    """A world in which the interaction exists: in U the word takes the class factor (V >= 8), in S the colour captures it (V <= 16) and a 64-symbol word holds both; the continuous channel loses 0.8 bit.
    At contrast 1 the word takes the background in both worlds and holds almost no class bits."""
    rng = np.random.default_rng(0)
    over = override or {}
    for s in G.SEEDS:
        for c in (G.C_MAIN, G.C_CTRL):
            for w in ("u", "s"):
                for ch in ((4, 8, 16, 64, "cont") if c == G.C_MAIN else (8, "cont")):
                    name = G.run_name(w, ch, c, s)
                    if name in skip:
                        continue
                    n = 0.02 * rng.standard_normal()
                    if ch == "cont":
                        b, phi = (2.3 if w == "u" else 1.5) + n, None
                    elif c == G.C_CTRL:
                        b, phi = 0.4 + n, phi_vec(bg=0.95)
                    elif w == "u":
                        b, phi = 2.4 + n, phi_vec(shape=0.85 if ch >= 8 else 0.5)
                    elif ch == 64:
                        b, phi = 2.1 + n, phi_vec(shape=0.7, colour=0.9)
                    else:
                        b, phi = 0.7 + n, phi_vec(shape=0.03, colour=0.8)
                    key = (w, ch, c)
                    if key in over:
                        b, phi = over[key](b, phi)
                    r = {"sender": {"shape": {"bits": b}}}
                    if phi is not None:
                        r["word"] = {"mi_frac": phi}
                    write(root, name, r)


def verdict(**kw):
    with tempfile.TemporaryDirectory() as root:
        fab(root, **kw)
        return G.decide(root)


def test_run_names_are_new():
    names = {G.run_name(w, ch, c, s) for w in ("u", "s") for ch in (4, 8, 16, 64, "cont") for c in (0.05,) for s in G.SEEDS}
    assert len(names) == 50 and all(n.startswith("syn6_") for n in names)
    assert not any(s in G.SEEDS for s in range(0, 15)) and not any(s in G.SEEDS for s in range(100, 105))        # seeds never used by blocks E1-E5 or the pilot


def test_supported_world():
    v = verdict()
    for k in ("EI1", "EI2", "EI3", "EI4", "EI5", "EI6"):
        assert v[k]["status"] == "SUPPORTED", (k, v[k])
    assert v["EI1"]["I_V8"] > 0.8 and v["EI4"]["difference"] < -0.5
    assert v["EI7"]["status"] == "DESCRIPTIVE" and "V4 c0.05" in v["EI7"]["interaction"]
    assert len(v["may_claim"]) == 1


def test_each_rule_can_fail():
    # EI1: the colour world leaves the class bits as they were
    assert verdict(override={("s", 8, 0.05): lambda b, p: (2.4, p)})["EI1"]["status"] == "REFUTED"
    # EI2: the word is not captured by the colour
    assert verdict(override={("s", 8, 0.05): lambda b, p: (b, phi_vec(shape=0.4, colour=0.3))})["EI2"]["status"] == "REFUTED"
    # EI3: an interaction at the visible background
    assert verdict(override={("s", 8, 1.0): lambda b, p: (0.0, p), ("u", 8, 1.0): lambda b, p: (1.6, p)})["EI3"]["status"] == "REFUTED"
    # EI4: the wide word loses as much as the narrow one
    assert verdict(override={("s", 64, 0.05): lambda b, p: (0.7, p)})["EI4"]["status"] == "REFUTED"
    # EI5: the backbone does not follow the word (class bits unrelated to phi_shape)
    rng = np.random.default_rng(5)
    over = {(w, V, 0.05): (lambda b, p: (float(rng.uniform(0.5, 2.5)), p)) for w in ("u", "s") for V in (4, 8, 16, 64)}
    assert verdict(override=over)["EI5"]["status"] == "REFUTED"
    # EI6: the continuous channel has nothing to lose
    assert verdict(override={("u", "cont", 0.05): lambda b, p: (0.4, None)})["EI6"]["status"] == "REFUTED"


def test_ci_requirement_in_ei1():
    # a mean above 0.30 with a wide interval that reaches 0 is not enough
    with tempfile.TemporaryDirectory() as root:
        fab(root)
        for i, s in enumerate(G.SEEDS):                                                    # replace the V = 8 S cells by very noisy ones around a small positive interaction
            r = json.load(open(os.path.join(root, "runs_synth", G.run_name("s", 8, 0.05, s), "eval.json")))
            r["sender"]["shape"]["bits"] = 2.4 - 0.9 - 0.8 + [-2.0, 1.2, -1.5, 2.0, 1.5][i]
            write(root, G.run_name("s", 8, 0.05, s), r)
        v = G.decide(root)
        assert v["EI1"]["ci95"][0] < 0 and v["EI1"]["status"] == "REFUTED", v["EI1"]


def test_missing_cells():
    v = verdict(skip=(G.run_name("s", 64, 0.05, 22),))
    assert v["EI4"]["status"] == "INCOMPLETE" and v["EI5"]["status"] == "INCOMPLETE" and v["EI1"]["status"] == "SUPPORTED"
    v = verdict(skip=(G.run_name("u", "cont", 0.05, 20),))
    assert all(v[k]["status"] == "INCOMPLETE" for k in ("EI1", "EI4", "EI6")) and v["EI2"]["status"] == "SUPPORTED"


def test_an_incomplete_world_does_not_overwrite_a_complete_verdict():
    with tempfile.TemporaryDirectory() as root:
        fab(root)
        os.makedirs(os.path.join(root, "runs_core"))
        old = sys.argv
        try:
            sys.argv = ["synth6_gate.py", "--root", root]
            G.main()
            path = os.path.join(root, "runs_core", "synth6_verdict.json")
            first = open(path).read()
            for w in ("u", "s"):                                                           # make every rule INCOMPLETE
                for s in G.SEEDS:
                    for ch in (8, "cont"):
                        for c in (G.C_MAIN, G.C_CTRL):
                            os.remove(os.path.join(root, "runs_synth", G.run_name(w, ch, c, s), "eval.json"))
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
    print("all synth6-gate tests passed" if not failed else "%d test(s) failed" % failed)
    raise SystemExit(1 if failed else 0)

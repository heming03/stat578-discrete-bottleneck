"""End-to-end test of audit/recompute_headlines.py on FABRICATED roots: for each new block the gate of game/ is run on a fabricated world, its verdict is stored, and the independent recomputation (which
imports no gate) must agree with it; a tampered verdict must be reported as a mismatch.

    OMP_NUM_THREADS=1 python audit/tests_recompute.py            (from the repository root; CPU, seconds)
"""
import json
import os
import re
import shutil
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
GAME = os.path.join(os.path.dirname(HERE), "game")
sys.path.insert(0, HERE)
sys.path.insert(0, GAME)

import bc_gate                                  # noqa: E402  (the gates are imported by the TEST only, never by the recomputation)
import dose_gate                                # noqa: E402
import f1_gate                                  # noqa: E402
import f2_gate                                  # noqa: E402
import k100_gate                                # noqa: E402
import ladder2_gate                             # noqa: E402
import opt_gate                                 # noqa: E402
import synth4_gate                              # noqa: E402
import synth5_gate                              # noqa: E402
import synth6_gate                              # noqa: E402
import synth7_gate                              # noqa: E402
import synth8_gate                              # noqa: E402
import synth8b_gate                             # noqa: E402
import synth9_gate                              # noqa: E402
import recompute_headlines as R                 # noqa: E402
import tests_bc_gate as TB                      # noqa: E402
import tests_dose_gate as TD                    # noqa: E402
import tests_f1_gate as TF                      # noqa: E402
import tests_f2_gate as TF2                     # noqa: E402
import tests_k100_gate as TK                    # noqa: E402
import tests_ladder2_gate as TL                 # noqa: E402
import tests_opt_gate as TO                     # noqa: E402
import tests_synth4_gate as T4                  # noqa: E402
import tests_synth5_gate as T5                  # noqa: E402
import tests_synth6_gate as T6                  # noqa: E402
import tests_synth7_gate as T7                  # noqa: E402
import tests_synth8_gate as T8                  # noqa: E402
import tests_synth8b_gate as T8B                # noqa: E402
import tests_synth9_gate as T9                  # noqa: E402

failures = []


def check(name, cond):
    print(("ok   " if cond else "FAIL ") + name)
    if not cond:
        failures.append(name)


def dump(root, rel, obj):
    p = os.path.join(root, rel)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    json.dump(obj, open(p, "w"), default=float)


def recompute(root):
    R.lines.clear()
    R.bad.clear()
    out = os.path.join(root, "recomputed.txt")
    try:
        R.main(["--game-dir", root, "--out", out])
        code = 0
    except SystemExit as e:
        code = int(e.code or 0)
    return code, list(R.lines)


def world_dr(root):
    TD.fab(root)
    dump(root, "runs_core/dose_verdict.json", dose_gate.decide(root))
    return "DR", 4 + 1 + 2 + 1


def world_f1(root):
    TF.fab(root)
    dump(root, "runs_core/f1_verdict.json", f1_gate.decide(root))
    return "F1", 3 + 4 + 4


def world_opt(root):
    TO.fab(root)
    dump(root, "runs_core/opt_verdict.json", opt_gate.decide(root))
    return "OPT", 1 + 8 + 4


def world_k100(root):
    TK.fab(root)
    dump(root, "runs_core/k100_verdict.json", k100_gate.decide(root))
    return "K100", 6


def world_l2(root):
    TL.fab(root, lambda a, b, c: 82.0 - 3.0 * a - 0.5 * b - 0.3 * c - 1.2 * b * c + 0.8 * a * b * c)          # interactions present
    dump(root, "runs_core/ladder2_verdict.json", ladder2_gate.decide(root))
    return "L2", 7 + 3


def world_bc5(root):
    TB.fab(root)                                                                                              # view_shared_info.json and the cells of block BC
    rng = np.random.default_rng(1)
    for lab, (fp, cp, nf, nc) in bc_gate.CHANNELS5.items():
        w = {"V128": 0.1, "V2048": 0.2, "7 bits": 0.15, "128 bits": 0.85, "continuous": 0.95}[lab]
        change = {a: w * 2.0 * TB.DS[a] + (1 - w) * TB.NARROW[a] for a in bc_gate.ATTRS}
        for k, (prefix, n) in enumerate(((fp, nf), (cp, nc))):
            for s in range(n):
                bits = {a: 0.8 + (change[a] if k == 1 else 0.0) + 0.001 * rng.standard_normal() for a in bc_gate.ATTRS}
                dump(root, "runs_core/%s_s%d/backbone_probes.json" % (prefix, s), {"attr": {a: {"bits": bits[a], "acc": 0.5} for a in bc_gate.ATTRS}})
    dump(root, "runs_core/bc5_verdict.json", bc_gate.decide(root, bc_gate.CHANNELS5))
    return "BC5", 5


def world_g(root):
    rng = np.random.default_rng(2)
    base = {"V128": 66.0, "V2048": 70.0, "sigk7": 60.0, "cont": 78.0, "V4": 40.0, "sigk128": 77.0}
    drop = {"V128": 24.0, "V2048": 22.0, "sigk7": 26.0, "cont": 17.0, "V4": 8.0, "sigk128": 19.0}
    for b, p in base.items():
        for s in range(5):
            for pre, d in (("", 0.0), ("crop_", drop[b])):
                dump(root, "runs/%s%s_s%d/readouts.json" % (pre, b, s), {"sender": {"linear": {"acc": (p - d + 0.3 * rng.standard_normal()) / 100.0}}})
    inter = {}
    for lab, b in (("one-hot V=4", "V4"), ("one-hot V=128", "V128"), ("one-hot V=2048", "V2048"), ("7 bits", "sigk7"), ("128 bits", "sigk128")):
        per = {}
        for s in range(5):
            rd = lambda n: json.load(open(os.path.join(root, "runs", "%s_s%d" % (n, s), "readouts.json")))["sender"]["linear"]["acc"] * 100.0
            per[str(s)] = (rd(b) - rd("crop_" + b)) - (rd("cont") - rd("crop_cont"))
        inter[lab] = {"per_seed": {"raw": per}}
    dump(root, "runs_core/core_summary.json", {"interaction": inter})
    return "G", 25


def world_e4(root):
    T4.fab(root, late_flip=0.15)
    os.makedirs(os.path.join(root, "runs_core"), exist_ok=True)
    dump(root, "runs_core/synth4_verdict.json", synth4_gate.decide(root))
    return "E4", 15


def world_e5(root):
    T5.fab(root, takeover=0.03)
    os.makedirs(os.path.join(root, "runs_core"), exist_ok=True)
    shutil.copy(os.path.join(GAME, "runs_core", "synth_theory_predictions_w5.json"), os.path.join(root, "runs_core"))
    dump(root, "runs_core/synth5_verdict.json", synth5_gate.decide(root))
    return "E5", 7


def world_f2_root(root):
    TF2.fab(root)
    dump(root, "runs_core/view_shared_info.json", json.load(open(os.path.join(root, "runs_core", "view_shared_info.json"))))
    dump(root, "runs_core/f2_verdict.json", f2_gate.decide(root))
    return "F2", 4 + 2


def world_e6(root):
    T6.fab(root)
    os.makedirs(os.path.join(root, "runs_core"), exist_ok=True)
    dump(root, "runs_core/synth6_verdict.json", synth6_gate.decide(root))
    return "E6", 1 + 2 + 1 + 1


def world_e8(root):
    T8.fabricate(root, T8.supported_world())
    dump(root, "runs_core/synth8_verdict.json", synth8_gate.decide(root))
    return "E8", 3


def world_e8b(root):
    T8B.fabricate(root, T8B.follows_difference)
    dump(root, "runs_core/synth8b_verdict.json", synth8b_gate.decide(root))
    return "E8b", 2


def world_e9(root):
    T9.fabricate(root, T9.supported_world())
    dump(root, "runs_core/synth9_verdict.json", synth9_gate.decide(root))
    return "E9", 2


def world_e7(root):
    T7.fabricate(root, T7.ACCESS)
    dump(root, "runs_core/synth7_verdict.json", synth7_gate.decide(root))
    return "E7", 2


def main():
    for world in (world_dr, world_f1, world_opt, world_k100, world_l2, world_bc5, world_g, world_e4, world_e5, world_f2_root, world_e6, world_e8, world_e8b, world_e9, world_e7):
        with tempfile.TemporaryDirectory() as root:
            name, expect = world(root)
            code, lines = recompute(root)
            n_ok = sum(1 for ln in lines if re.match(r"OK\s+%s" % re.escape(name), ln))
            n_bad = sum(1 for ln in lines if ln.startswith("MISMATCH"))
            check("%s: the recomputation agrees with the gate on the fabricated world (exit %d, %d mismatches)" % (name, code, n_bad), code == 0 and n_bad == 0)
            check("%s: at least %d recomputed numbers were compared (found %d)" % (name, expect, n_ok), n_ok >= expect)
    # a tampered verdict must be caught
    with tempfile.TemporaryDirectory() as root:
        world_dr(root)
        path = os.path.join(root, "runs_core", "dose_verdict.json")
        v = json.load(open(path))
        v["DR1"]["I"]["0.25"] += 0.01
        json.dump(v, open(path, "w"))
        code, lines = recompute(root)
        check("a verdict changed by 0.01 point is reported as a mismatch (exit %d)" % code, code == 1 and any(ln.startswith("MISMATCH") and "DR1" in ln for ln in lines))
    with tempfile.TemporaryDirectory() as root:
        world_l2(root)
        path = os.path.join(root, "runs_core", "ladder2_verdict.json")
        v = json.load(open(path))
        v["effects"]["BC"]["mean"] += 0.05
        json.dump(v, open(path, "w"))
        code, lines = recompute(root)
        check("a tampered L2 interaction effect is reported as a mismatch (exit %d)" % code, code == 1 and any(ln.startswith("MISMATCH") and "L2" in ln for ln in lines))
    with tempfile.TemporaryDirectory() as root:
        world_e8(root)
        path = os.path.join(root, "runs_core", "synth8_verdict.json")
        v = json.load(open(path))
        v["EA2"]["mean"] += 0.02
        json.dump(v, open(path, "w"))
        code, lines = recompute(root)
        check("a tampered E8 objective-ratio difference is reported as a mismatch (exit %d)" % code, code == 1 and any(ln.startswith("MISMATCH") and "E8 EA2" in ln for ln in lines))
    print("all recomputation tests passed" if not failures else "%d test(s) failed: %s" % (len(failures), failures))
    raise SystemExit(1 if failures else 0)


if __name__ == "__main__":
    main()

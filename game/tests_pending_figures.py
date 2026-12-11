"""Smoke tests of the figure scripts of blocks DR, H/F1, OPT, K100, L2, F2, E6, E8, E8b, E9, E9b, E7, CU, CUb, CB, E10 and E10b on FABRICATED worlds (the fabricators of the gate tests); nothing is written to report/figs_core.

    OMP_NUM_THREADS=1 python tests_pending_figures.py [--keep DIR]        (CPU, seconds)

Each figure is built twice: on a complete fabricated world (the file must exist and be non-trivial in size) and on an EMPTY root (the script must not crash: a panel without data says so).
With --keep DIR the PNGs of the complete worlds are copied to DIR for a visual check.
"""
import argparse
import json
import os
import shutil
import tempfile

import matplotlib

matplotlib.use("Agg")
import numpy as np

import make_core_figures as M
import make_dose_figure as FD
import make_f1_figure as FF
import make_f2_figure as FF2
import make_k100_figure as FK
import make_ladder2_figure as FL
import make_opt_figure as FO
import make_synth6_figure as FS6
import make_synth7_figure as FS7
import make_synth8_figure as FS8
import make_synth8b_figure as FS8B
import make_synth9_figure as FS9
import make_synth9b_figure as FS9B
import make_cu_figure as FCU
import make_cub_figure as FCUB
import make_cb_figure as FCB
import make_synth10_figure as FS10
import make_synth10b_figure as FS10B
import tests_dose_gate as TD
import tests_f1_gate as TF
import tests_f2_gate as TF2
import tests_k100_gate as TK
import tests_ladder2_gate as TL
import tests_opt_gate as TO
import tests_synth6_gate as TS6
import tests_synth7_gate as TS7
import tests_synth8_gate as TS8
import tests_synth8b_gate as TS8B
import tests_synth9_gate as TS9
import tests_synth9b_gate as TS9B
import tests_cu_gate as TCU
import tests_cub_gate as TCUB
import tests_cb_gate as TCB
import tests_synth10_gate as TS10
import tests_synth10b_gate as TS10B

failures = []


def check(name, cond):
    print(("ok   " if cond else "FAIL ") + name)
    if not cond:
        failures.append(name)


def write(root, rel, obj):
    p = os.path.join(root, rel)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    json.dump(obj, open(p, "w"))


def fab_f1_with_game(root):
    TF.fab(root)
    for base, drop in (("sigk7", 26.0), ("sigk128", 18.0), ("cont", 17.4)):
        for s in range(3):
            write(root, "runs/%s_s%d/readouts.json" % (base, s), {"sender": {"linear": {"acc": (78.0 + 0.1 * s) / 100}}})
            write(root, "runs/crop_%s_s%d/readouts.json" % (base, s), {"sender": {"linear": {"acc": (78.0 - drop + 0.1 * s) / 100}}})
    chans = {ch: {"rho": r, "delta_bits": {a: (0.1 * (i - 4) if ch != "7 bits" else (0.9 if a == "saturation" else -0.3)) for i, a in enumerate(TF.G.ATTRS)}} for ch, r in (("7 bits", 0.2), ("128 bits", 0.8), ("continuous", 0.9))}
    write(root, "runs_core/bc_verdict.json", {"channels": chans})


def fab_f2_with_f1_and_game(root):
    """Block F2's cells, block F1's cells (the temperature-0.5 series of the figure) and the game's channels."""
    TF2.fab(root)
    TF.fab(root)
    for base, drop in (("sigk7", 26.0), ("sigk128", 18.0), ("cont", 17.4)):
        for s_ in range(3):
            write(root, "runs/%s_s%d/readouts.json" % (base, s_), {"sender": {"linear": {"acc": (78.0 + 0.1 * s_) / 100}}})
            write(root, "runs/crop_%s_s%d/readouts.json" % (base, s_), {"sender": {"linear": {"acc": (78.0 - drop + 0.1 * s_) / 100}}})
    chans = {ch: {"rho": r, "delta_bits": {a: (0.1 * (i - 4) if ch != "7 bits" else (0.9 if a == "saturation" else -0.3)) for i, a in enumerate(TF.G.ATTRS)}} for ch, r in (("7 bits", 0.2), ("128 bits", 0.8), ("continuous", 0.9))}
    write(root, "runs_core/bc_verdict.json", {"channels": chans})


def fab_e9b(root):
    TS9B.T9.fabricate(root, TS9B.e9_scen())
    TS9B.fabricate9b(root, TS9B.persistent_world())


def fab_k100_with_core(root):
    TK.fab(root)
    inter = {lab: {"per_seed": {"raw": {str(s): 11.0 + 2.0 * s for s in range(5)}}} for lab in ("one-hot V=128", "one-hot V=2048")}
    write(root, "runs_core/core_summary.json", {"interaction": inter})


WORLDS = [
    ("fig_dose", lambda root, name: FD.build(root, name), TD.fab),
    ("fig_simclr_quant", lambda root, name: FF.build(root, name), fab_f1_with_game),
    ("fig_opt", lambda root, name: FO.build(root, name), TO.fab),
    ("fig_k100", lambda root, name: FK.build(root, name), fab_k100_with_core),
    ("fig_ladder2", lambda root, name: FL.build(root, name), lambda root: TL.fab(root, TL.additive)),
    ("fig_f2_profile", lambda root, name: FF2.build(root, name), fab_f2_with_f1_and_game),
    ("fig_synth_interaction", lambda root, name: FS6.build(root, name), TS6.fab),
    ("fig_synth_init", lambda root, name: FS8.build(root, name), lambda root: TS8.fabricate(root, TS8.supported_world())),
    ("fig_synth_readability", lambda root, name: FS8B.build(root, name), lambda root: TS8B.fabricate(root, TS8B.follows_difference)),
    ("fig_synth_curriculum", lambda root, name: FS9.build(root, name), lambda root: TS9.fabricate(root, TS9.supported_world())),
    ("fig_synth_edge", lambda root, name: FS7.build(root, name), lambda root: TS7.fabricate(root, TS7.ACCESS)),
    ("fig_synth_restart", lambda root, name: FS9B.build(root, name), fab_e9b),
    ("fig_curriculum_cifar", lambda root, name: FCU.build(root, name), TCU.fab),
    ("fig_curriculum_restart", lambda root, name: FCUB.build(root, name), TCUB.fab),
    ("fig_codebook_cifar", lambda root, name: FCB.build(root, name), TCB.fab),
    ("fig_synth_revival", lambda root, name: FS10.build(root, name), lambda root: TS10.fabricate(root, TS10.scenario())),
    ("fig_synth_ceiling", lambda root, name: FS10B.build(root, name), lambda root: TS10B.fabricate(root, TS10B.scenario())),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep", default=None)
    a = ap.parse_args()
    for name, build, fab in WORLDS:
        for kind in ("complete", "empty"):
            with tempfile.TemporaryDirectory() as root, tempfile.TemporaryDirectory() as out:
                M.OUT = out
                if kind == "complete":
                    fab(root)
                else:
                    os.makedirs(os.path.join(root, "runs_core"), exist_ok=True)
                try:
                    build(root, name)
                    ok = True
                except Exception as e:                      # noqa: BLE001 - a smoke test reports any failure
                    print("   exception:", repr(e))
                    ok = False
                png = os.path.join(out, name + ".png")
                pdf = os.path.join(out, name + ".pdf")
                check("%s on a %s world builds without error" % (name, kind), ok)
                if ok and kind == "complete":
                    check("%s (complete): png and pdf written, png larger than 8 kB" % name, os.path.exists(pdf) and os.path.exists(png) and os.path.getsize(png) > 8000)
                    if a.keep and os.path.exists(png):
                        os.makedirs(a.keep, exist_ok=True)
                        shutil.copy(png, os.path.join(a.keep, name + ".png"))
                if ok and kind == "empty":
                    check("%s (empty): nothing is written when there are no runs (no placeholder figure can be mistaken for a result)" % name, not os.path.exists(pdf) and not os.path.exists(png))
    print("all pending-figure smoke tests passed" if not failures else "%d test(s) failed: %s" % (len(failures), failures))
    raise SystemExit(1 if failures else 0)


if __name__ == "__main__":
    main()

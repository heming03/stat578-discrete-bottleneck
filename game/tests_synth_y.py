"""Tests of train_synth_y.py (CPU, a minute; needs the server's torchvision because game.py imports it):  python tests_synth_y.py

1. the restarted schedule: warm-up and cosine inside each phase, zero at the end of each phase, the same profile in every phase; a single phase is the schedule of train_synth.py;
2. with --lr_restart 0 the run is the run of train_synth_x.py: the same logged losses and learning rates and the same final weights (evaluation stubbed out: only the training loop is compared);
3. with --lr_restart 1 the logged learning rate is zero at the end of each phase (steps 100 and 200 of a 100 + 100 schedule) and positive at step 100 of the unrestarted schedule; lr_schedule.json records the flag.
"""
import json
import os
import tempfile

import torch

import train_synth as T0
import train_synth_x as TX
import train_synth_y as TY
from tests_synth_x import BASE, read_metrics, run_main

torch.set_num_threads(1)


def test_schedule():
    f = TY.restart_schedule([3000, 3000])
    assert abs(f(1, 6000, 300) - 1 / 300) < 1e-12 and abs(f(300, 6000, 300) - 1.0) < 1e-12 and abs(f(3000, 6000, 300)) < 1e-12
    assert abs(f(3001, 6000, 300) - 1 / 300) < 1e-12 and abs(f(3300, 6000, 300) - 1.0) < 1e-12 and abs(f(6000, 6000, 300)) < 1e-12
    for s in (1, 150, 300, 301, 1000, 2000, 2999, 3000):
        assert abs(f(s, 6000, 300) - f(s + 3000, 6000, 300)) < 1e-12, s
    g = TY.restart_schedule([200])
    for s in (1, 20, 50, 100, 199, 200):
        assert abs(g(s, 200, 20) - T0.lr_scale(s, 200, 20)) < 1e-12
    h = TY.restart_schedule([100, 50, 100])
    assert abs(h(100, 250, 10)) < 1e-12 and abs(h(101, 250, 10) - 0.1) < 1e-12 and abs(h(150, 250, 10)) < 1e-12 and abs(h(151, 250, 10) - 0.1) < 1e-12 and abs(h(250, 250, 10)) < 1e-12
    assert TY.phase_lengths("w5_class_only:3000,w6_colour_shared:3000", 99) == [3000, 3000] and TY.phase_lengths("", 6000) == [6000]
    print("restarted schedule: ok")


def test_regression():
    with tempfile.TemporaryDirectory() as t:
        a, b = os.path.join(t, "a"), os.path.join(t, "b")
        run_main(TX, BASE + ["--out", a, "--grad_steps", "0,50"])
        run_main(TY, BASE + ["--out", b, "--grad_steps", "0,50"])
        ma, mb = read_metrics(a), read_metrics(b)
        assert [r[:4] for r in ma] == [r[:4] for r in mb], (ma, mb)                                   # step, loss, accuracy, learning rate (the last column is the time)
        wa, wb = torch.load(os.path.join(a, "game.pt"), map_location="cpu")["model"], torch.load(os.path.join(b, "game.pt"), map_location="cpu")["model"]
        assert all(torch.equal(wa[k], wb[k]) for k in wa)
        rec = json.load(open(os.path.join(b, "lr_schedule.json")))
        assert rec["lr_restart"] == 0 and rec["phases"] == [200]
    print("--lr_restart 0 is train_synth_x.py: same logged losses and weights: ok")


def test_restart_run():
    ph = ["--phases", "w6_colour_shared:100,w6_colour_shared:100", "--warmup", "10", "--dyn_steps", "50"]
    base = [x for x in BASE if x not in ("--cond", "w6_colour_shared", "--dyn_steps", "100")]
    with tempfile.TemporaryDirectory() as t:
        a, b = os.path.join(t, "a"), os.path.join(t, "b")
        run_main(TY, base + ph + ["--out", a, "--lr_restart", "1"])
        run_main(TY, base + ph + ["--out", b, "--lr_restart", "0"])
        ma, mb = read_metrics(a), read_metrics(b)
        lr_a = [float(r[3]) for r in ma]
        lr_b = [float(r[3]) for r in mb]
        assert len(ma) == 2 and abs(lr_a[0]) < 1e-12 and abs(lr_a[1]) < 1e-12, lr_a                 # zero at the end of each phase
        assert lr_b[0] > 1e-4 and abs(lr_b[1]) < 1e-12, lr_b                                        # the single cosine over 200 steps is still positive at step 100
        rec = json.load(open(os.path.join(a, "lr_schedule.json")))
        assert rec["lr_restart"] == 1 and rec["phases"] == [100, 100] and abs(rec["lr_fraction_at_step"]["101"] - 0.1) < 1e-9, rec
    print("--lr_restart 1: learning rate zero at the end of each phase, schedule recorded: ok")


if __name__ == "__main__":
    test_schedule()
    test_regression()
    test_restart_run()
    print("all train_synth_y tests passed")

"""Tests of train_game_curr2.py.   python tests_train_game_curr2.py            the schedule (CPU, seconds; needs the server's torchvision because the trainer imports the CIFAR loader)
                                   python tests_train_game_curr2.py --smoke    two short GPU runs of two epochs under runs_test/ (through gpu_lock.sh; a few minutes): with --lr_restart 1 the logged learning
                                                                          rate restarts at the switch (0.0002, 0.0002) and the switch is announced; with --lr_restart 0 it goes on (0.0002, 0.0004)
"""
import argparse
import csv
import json
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def test_schedule():
    import train_game_curr as T0
    import train_game_curr2 as T2
    a = argparse.Namespace(epochs=100, warmup=5, aug_switch=50, lr_restart=1)
    lam = T2.lr_lambda(a)
    assert abs(lam(0) - 0.2) < 1e-12 and abs(lam(4) - 1.0) < 1e-12 and abs(lam(5) - 1.0) < 1e-12 and abs(lam(50) - 0.2) < 1e-12 and abs(lam(54) - 1.0) < 1e-12
    assert 0 < lam(49) < 0.002 and all(abs(lam(e) - lam(e + 50)) < 1e-12 for e in range(50))
    b = argparse.Namespace(epochs=100, warmup=5, aug_switch=50, lr_restart=0)
    assert all(abs(T2.lr_lambda(b)(e) - T0.lr_scale(e, 100, 5)) < 1e-15 and abs(T2.lr_scale(e, 100, 5) - T0.lr_scale(e, 100, 5)) < 1e-15 for e in range(101))
    c = argparse.Namespace(epochs=100, warmup=5, aug_switch=0, lr_restart=1)
    try:
        T2.lr_lambda(c)
        raise SystemExit("a restart without a switch epoch was accepted")
    except AssertionError:
        pass
    print("schedule: restarted at the switch with the same profile in both halves; --lr_restart 0 is the single schedule of train_game_curr.py: ok")


def test_smoke():
    P = "--mode discrete --vocab 128 --emit argmax --tau 1 --balance 0.01 --balance_mode all --seed 0 --workers 6 --fast --eval_every 2 --epochs 2".split()
    os.makedirs(os.path.join(HERE, "runs_test"), exist_ok=True)
    want = {"restart": (["--aug", "full", "--aug_to", "crop", "--aug_switch", "1", "--lr_restart", "1"], [0.0002, 0.0002], "epoch 1: augmentation policy full -> crop"),
            "single": (["--aug", "full", "--aug_to", "full", "--aug_switch", "1", "--lr_restart", "0"], [0.0002, 0.0004], "epoch 1: augmentation policy full -> full")}
    for name, (extra, lrs, msg) in want.items():
        out = os.path.join("runs_test", "cub_smoke_" + name)
        shutil.rmtree(os.path.join(HERE, out), ignore_errors=True)
        env = dict(os.environ, GPU_PRIORITY="high")
        r = subprocess.run(["bash", "gpu_lock.sh", "cub_smoke_" + name, "nice", "-n", "19", sys.executable, "train_game_curr2.py"] + P + extra + ["--out", out], cwd=HERE, env=env, capture_output=True, text=True)
        assert r.returncode == 0, (name, r.stderr[-800:])
        assert msg in r.stdout, (name, r.stdout[-500:])
        rows = list(csv.DictReader(open(os.path.join(HERE, out, "metrics.csv"))))
        got = [round(float(x["lr"]), 7) for x in rows]
        assert got == lrs, (name, got)
        args = json.load(open(os.path.join(HERE, out, "args.json")))
        assert args["lr_restart"] == int(extra[-1]), args
        print("smoke %s: learning rate %s, switch announced, args recorded: ok" % (name, got))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--smoke", action="store_true")
    if p.parse_args().smoke:
        test_smoke()
        print("all train_game_curr2 smoke tests passed")
    else:
        test_schedule()
        print("all train_game_curr2 schedule tests passed")

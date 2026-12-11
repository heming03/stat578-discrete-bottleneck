"""Checks of train_game_rs.py against train_game_bs.py, on the CPU with 256 training and 256 test images (the real data set, cut):  python tests_train_game_rs.py     (compute machine; a few minutes)

  (a) without the new options the run is train_game_bs.py's run, bit for bit (the manual learning rate has the values of the LambdaLR);
  (b) the parent after epoch 2 holds the weights that the uninterrupted run has after epoch 2;
  (c) a continuation from it at the same weight and schedule (arm A1) ends with the weights of the uninterrupted run, bit for bit (the random states are restored);
  (d) a continuation with the weight switched to 0.3 at epoch 2 (arm A3) ends with the weights of train_game_bs.py with --balance_to 0.3 --balance_switch 2, bit for bit;
  (e) the learning rates of the restarted arms are the restarted cosine without a warm-up, those of the others the original schedule;
  (f) the restart changes the run (A2 differs from A1, A4 from A2 and A3);
  (g) the symbols in use stored in the parent are those of the evaluation after epoch 2, and its symbols are written to codes_e2.npy;
  (h) --rs_log writes finite statistics and the symbols of every evaluation and does not change the weights;
  (i) a restart outside the run, and a run that is both a parent and a continuation, are refused.
Writes under runs_test/ only."""
import csv
import math
import os
import shutil
import subprocess
import sys

import numpy as np
import torch
from torch.utils.data import Subset

import train_game                            # first: it imports game.py, which puts the Mini-Project 1 modules on the path
import train_game_bs
import train_game_rs
import cifar_data

HERE = os.path.dirname(os.path.abspath(__file__))
N = 256
ORIG_SSL = cifar_data.get_ssl_dataset
ORIG_TEST = train_game.load_test
cifar_data.get_ssl_dataset = lambda *a, **k: Subset(ORIG_SSL(*a, **k), range(N))
_small = {}


def small_test(dataset, root, device):
    if not _small:
        x, y = ORIG_TEST(dataset, root, "cpu")
        _small["x"], _small["y"] = x[:N].clone(), y[:N].clone()
    return _small["x"].to(device), _small["y"].to(device)


train_game.load_test = small_test
train_game_bs.load_test = small_test
train_game_rs.load_test = small_test
COMMON = "--mode discrete --vocab 128 --emit argmax --tau 1 --balance_mode all --seed 0 --epochs 4 --warmup 1 --batch_size 64 --eval_every 1 --ckpt_every 1 --workers 0 --device cpu --save_epochs 2".split()


def run(mod, name, extra):
    out = os.path.join(HERE, "runs_test", "rs_%s" % name)
    shutil.rmtree(out, ignore_errors=True)
    sys.argv = [mod.__file__] + COMMON + extra.split() + ["--out", out]
    mod.main()
    return out


def weights(out, f="game.pt"):
    return torch.load(os.path.join(out, f), map_location="cpu")["model"]


def same(a, b):
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def lrs(out):
    return {int(r["epoch"]): float(r["lr"]) for r in csv.DictReader(open(os.path.join(out, "metrics.csv")))}


def main():
    torch.set_num_threads(4)
    small_test("cifar10", train_game.MP1_DATA, "cpu")
    r0 = run(train_game_bs, "bs_base", "--balance 0.01")
    r1 = run(train_game_rs, "rs_base", "--balance 0.01")
    parent = run(train_game_rs, "parent", "--balance 0.01 --parent_epoch 2 --stop_after_parent 1")
    pf = os.path.join(parent, "parent_e2.pt")
    a1 = run(train_game_rs, "a1", "--balance 0.01 --parent_load %s" % pf)
    bs3 = run(train_game_bs, "bs_sw", "--balance 0.01 --balance_to 0.3 --balance_switch 2")
    a3 = run(train_game_rs, "a3", "--balance 0.01 --balance_to 0.3 --balance_switch 2 --parent_load %s" % pf)
    a2 = run(train_game_rs, "a2", "--balance 0.01 --lr_restart_at 2 --parent_load %s" % pf)
    a4 = run(train_game_rs, "a4", "--balance 0.01 --balance_to 0.3 --balance_switch 2 --lr_restart_at 2 --parent_load %s" % pf)
    a1log = run(train_game_rs, "a1log", "--balance 0.01 --rs_log 1 --parent_load %s" % pf)
    ck = torch.load(pf, map_location="cpu")
    ev = {int(r["epoch"]): r for r in csv.DictReader(open(os.path.join(parent, "metrics.csv")))}
    warm = lambda e: train_game_rs.lr_scale(e, 4, 1)
    restart = lambda e: train_game_rs.restart_scale(e, 2, 4)
    l1, l2 = lrs(a1), lrs(a2)
    checks = [("(a) no new option = train_game_bs.py, final", same(weights(r1), weights(r0))),
              ("(a) no new option = train_game_bs.py, after epoch 2", same(weights(r1, "game_e2.pt"), weights(r0, "game_e2.pt"))),
              ("(b) the parent holds the weights of the uninterrupted run after epoch 2", same(ck["model"], weights(r0, "game_e2.pt")) and ck["epoch"] == 1),
              ("(c) arm A1 (same weight, same schedule) = the uninterrupted run, final", same(weights(a1), weights(r0))),
              ("(d) arm A3 (switch to 0.3 at epoch 2) = train_game_bs.py with the switch, final", same(weights(a3), weights(bs3))),
              ("(e) the learning rates of A1 are the original schedule", all(abs(l1[e] - 1e-3 * warm(e)) < 1e-18 for e in (2, 3)) and abs(l1[2] - 7.5e-4) < 1e-12),
              ("(e) the learning rates of A2 are the restart without a warm-up (peak, then half)", abs(l2[2] - 1e-3) < 1e-18 and abs(l2[3] - 1e-3 * restart(3)) < 1e-18 and abs(l2[3] - 5e-4) < 1e-12),
              ("(f) the restart changes the run (A2 differs from A1)", not same(weights(a2), weights(a1))),
              ("(f) A4 differs from A2 and from A3", not same(weights(a4), weights(a2)) and not same(weights(a4), weights(a3))),
              ("(g) the parent's symbols in use are those of the evaluation after epoch 2", int(ck["used_mask"].sum()) == int(float(ev[1]["used"])) and ck["used_mask"].dtype == torch.bool and len(ck["used_mask"]) == 128
                                                                                                    and set(np.load(os.path.join(parent, "codes_e2.npy")).tolist()) == set(np.nonzero(ck["used_mask"].numpy())[0].tolist()))]
    rows = list(csv.DictReader(open(os.path.join(a1log, "rslog.csv"))))
    finite = all(math.isfinite(float(r[k])) for r in rows for k in rows[0] if r[k] != "")
    codes = [np.load(os.path.join(a1log, "codes_e%d.npy" % e)) for e in (3, 4)]
    checks += [("(h) --rs_log: rslog.csv has the epochs 2 and 3 and finite statistics", [int(r["epoch"]) for r in rows] == [2, 3] and finite and all(r["nce_bits"] != "" for r in rows) and float(rows[-1]["logp_unused_median"]) <= 0.0),
               ("(h) --rs_log: the symbols of every evaluation are stored", all(c.shape == (N,) and c.min() >= 0 and c.max() < 128 for c in codes)),
               ("(h) --rs_log does not change the weights", same(weights(a1log), weights(a1)))]
    bad_restart = subprocess.run([sys.executable, os.path.join(HERE, "train_game_rs.py"), "--lr_restart_at", "4", "--epochs", "4", "--workers", "0", "--device", "cpu", "--out", os.path.join(HERE, "runs_test", "rs_bad1")], capture_output=True, text=True)
    both = subprocess.run([sys.executable, os.path.join(HERE, "train_game_rs.py"), "--parent_epoch", "2", "--parent_load", pf, "--epochs", "4", "--workers", "0", "--device", "cpu", "--out", os.path.join(HERE, "runs_test", "rs_bad2")], capture_output=True, text=True)
    checks += [("(i) a restart outside the run is refused", bad_restart.returncode != 0 and "inside the run" in bad_restart.stderr + bad_restart.stdout),
               ("(i) a parent that is also a continuation is refused", both.returncode != 0 and "either a parent" in both.stderr + both.stdout)]
    for name, ok in checks:
        print("%s  %s" % ("ok    " if ok else "FAILED", name))
    assert all(ok for _, ok in checks)
    print("all train_game_rs tests passed")


if __name__ == "__main__":
    main()

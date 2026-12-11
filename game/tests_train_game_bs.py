"""Checks of train_game_bs.py against train_game.py, on the CPU with 256 training and 256 test images (the real data set, cut):  python tests_train_game_bs.py     (compute machine; a few minutes)

  (a) without --balance_to the final weights are those of train_game.py, bit for bit (balance 0.01);
  (b) a switch to the same weight changes nothing (0.3 -> 0.3 at epoch 1 against train_game.py with 0.3);
  (c) 0.3 -> 0.01 at epoch 1: the weights after epoch 0 are those of train_game.py with 0.3, and the final weights differ from it;
  (d) 0.01 -> 0.3 at epoch 1: the weights after epoch 0 are those of train_game.py with 0.01, and the final weights differ from it;
  (e) --balance_to without --balance_switch is refused.
Writes under runs_test/ only."""
import os
import shutil
import subprocess
import sys

import torch
from torch.utils.data import Subset

import train_game                            # first: it imports game.py, which puts the Mini-Project 1 modules on the path
import train_game_bs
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
COMMON = "--mode discrete --vocab 128 --emit argmax --tau 1 --balance_mode all --seed 0 --epochs 3 --warmup 1 --batch_size 64 --eval_every 1 --ckpt_every 1 --workers 0 --device cpu --save_epochs 1".split()


def run(mod, name, extra):
    out = os.path.join(HERE, "runs_test", "bs_%s" % name)
    shutil.rmtree(out, ignore_errors=True)
    sys.argv = [mod.__file__] + COMMON + extra.split() + ["--out", out]
    mod.main()
    return {f: torch.load(os.path.join(out, f), map_location="cpu")["model"] for f in ("game_e1.pt", "game.pt")}


def same(a, b):
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def main():
    torch.set_num_threads(4)
    small_test("cifar10", train_game.MP1_DATA, "cpu")   # read once before any run: its loader draws a seed from the global generator, which would otherwise shift only the first run's random stream
    g01 = run(train_game, "g01", "--balance 0.01")
    g03 = run(train_game, "g03", "--balance 0.3")
    b01 = run(train_game_bs, "b01", "--balance 0.01")
    b33 = run(train_game_bs, "b33", "--balance 0.3 --balance_to 0.3 --balance_switch 1")
    ep = run(train_game_bs, "ep", "--balance 0.3 --balance_to 0.01 --balance_switch 1")
    lp = run(train_game_bs, "lp", "--balance 0.01 --balance_to 0.3 --balance_switch 1")
    checks = [("(a) no switch = train_game.py, after epoch 0", same(b01["game_e1.pt"], g01["game_e1.pt"])),
              ("(a) no switch = train_game.py, final", same(b01["game.pt"], g01["game.pt"])),
              ("(b) switch to the same weight = train_game.py, final", same(b33["game.pt"], g03["game.pt"])),
              ("(c) 0.3 -> 0.01: after epoch 0 = train_game.py at 0.3", same(ep["game_e1.pt"], g03["game_e1.pt"])),
              ("(c) 0.3 -> 0.01: final differs from 0.3", not same(ep["game.pt"], g03["game.pt"])),
              ("(d) 0.01 -> 0.3: after epoch 0 = train_game.py at 0.01", same(lp["game_e1.pt"], g01["game_e1.pt"])),
              ("(d) 0.01 -> 0.3: final differs from 0.01", not same(lp["game.pt"], g01["game.pt"])),
              ("(a') the two weights give different runs", not same(g01["game.pt"], g03["game.pt"]))]
    r = subprocess.run([sys.executable, os.path.join(HERE, "train_game_bs.py"), "--balance_to", "0.3", "--epochs", "3", "--workers", "0", "--device", "cpu", "--out", os.path.join(HERE, "runs_test", "bs_bad")],
                       capture_output=True, text=True)
    checks.append(("(e) --balance_to without --balance_switch is refused", r.returncode != 0 and "go together" in r.stderr + r.stdout))
    for name, ok in checks:
        print("%s  %s" % ("ok    " if ok else "FAILED", name))
    assert all(ok for _, ok in checks)
    print("all train_game_bs tests passed")


if __name__ == "__main__":
    main()

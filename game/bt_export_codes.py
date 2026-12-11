"""Block BT: the symbols that the Sender of every run sends for the 10,000 clean test images after epochs 5, 10, 25, 50 and at the end (the births and deaths of symbols; forward pass float32, evaluation mode,
contiguous memory, as in the audit of block LG).  Written before the first BT run.  Compute machine:
    bash gpu_lock.sh bt-codes nice -n 19 python card_guard.py -- python bt_export_codes.py        # writes runs_core/stability/bt_codes.npz (int16 arrays, keys <run>:<epoch>)
"""
import os

import numpy as np
import torch

from game import MP1_DATA, require_one_gpu      # first: it puts the Mini-Project 1 modules on the path
from device import pick_device
from make_bt_jobs import lines
from stability_audit import feats, load_model
from train_game import load_test

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "runs_core", "stability")
EPOCHS = ("5", "10", "25", "50", "final")


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    device = pick_device(None)
    require_one_gpu(device)
    x = load_test("cifar10", MP1_DATA, "cpu")[0].to(device)
    arrays = {}
    for line in lines():
        run = line.split()[0]
        for e in EPOCHS:
            model, _ = load_model(run, e if e == "final" else int(e), device)
            arrays["%s:%s" % (run, e)] = model.symbols(feats(model.sender, x)).cpu().numpy().astype(np.int16)
        print("codes: %s done" % run, flush=True)
    np.savez_compressed(os.path.join(OUT, "bt_codes.npz"), **arrays)
    print("wrote bt_codes.npz (%d arrays)" % len(arrays))


if __name__ == "__main__":
    main()

"""POST HOC (written after the TV gate had been read): the average softmax over the 10,000 clean test images (temperature of training) of every LG run at the snapshots of block TV, for the independence baseline of the
soft agreement that the gate reports.  Compute machine, one GPU, under the lock:  bash gpu_lock.sh tv_marginals nice -n 19 python tv_export_marginals.py
Writes runs_core/stability/tv_marginals.npz (keys <run>:<epoch>, 128 numbers each).
"""
import os

import numpy as np
import torch
import torch.nn.functional as F

from game import MP1_DATA, require_one_gpu      # first: it puts the Mini-Project 1 modules on the path
from device import pick_device
from stability_audit import feats, load_model
from train_game import load_test
from tv_export import EPOCHS, LG_ARMS, OUT


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    device = pick_device(None)
    require_one_gpu(device)
    x = load_test("cifar10", MP1_DATA, "cpu")[0].to(device)
    arrays = {}
    for arm, seeds in LG_ARMS.items():
        for s in seeds:
            run = "lg_V128_%s_s%d" % (arm, s)
            for e in EPOCHS:
                model, a = load_model(run, e if e == "final" else int(e), device)
                p = F.softmax(model.send_head(feats(model.sender, x)) / float(a["tau"]), dim=-1)
                arrays["%s:%s" % (run, e)] = p.double().mean(0).cpu().numpy()
            print("marginals: %s done" % run, flush=True)
    np.savez_compressed(os.path.join(OUT, "tv_marginals.npz"), **arrays)
    print("wrote tv_marginals.npz (%d arrays)" % len(arrays))


if __name__ == "__main__":
    main()

"""Export, for the independent recomputation of block LG (audit/recompute_headlines.py), the raw codes of the snapshots that the rules use and the saturation value of every test image (written 2026-11-28
before any LG run; not part of the registration; server, CPU).  The saturation is computed here from the pixels on its own (mean over pixels of max - min over the colour channels, images in [0, 1]), without
the audit's attribute module.

    python lg_export_codes.py        # writes runs_core/stability/lg_codes.npz
"""
import glob
import os

import numpy as np
import torch

from game import MP1_DATA                      # first: it puts the Mini-Project 1 modules on the path
import data                                    # Mini-Project 1 (the CIFAR normalisation constants)
from train_game import load_test

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "runs_core", "stability")
EPOCHS = ("25", "26", "50", "final")


def main():
    torch.set_num_threads(2)
    x, y = load_test("cifar10", MP1_DATA, "cpu")
    mean = torch.tensor(data.CIFAR_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(data.CIFAR_STD).view(1, 3, 1, 1)
    pix = (x * std + mean).clamp(0, 1).numpy()
    arrays = {"saturation": (pix.max(axis=1) - pix.min(axis=1)).reshape(len(pix), -1).mean(axis=1).astype(np.float64)}
    runs = sorted(os.path.basename(os.path.dirname(p)) for p in glob.glob(os.path.join(OUT, "lg_V128_*", "efinal.pt")))
    for run in runs:
        for e in EPOCHS:
            arrays["%s:%s" % (run, e)] = torch.load(os.path.join(OUT, run, "e%s.pt" % e), map_location="cpu")["s"].numpy().astype(np.int16)
    np.savez_compressed(os.path.join(OUT, "lg_codes.npz"), **arrays)
    print("wrote lg_codes.npz: %d runs, %d arrays" % (len(runs), len(arrays)))


if __name__ == "__main__":
    main()

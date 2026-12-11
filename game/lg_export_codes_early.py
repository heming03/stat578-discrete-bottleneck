"""POST HOC (written after the LG gate had been read): export the reference codes of the early snapshots of block LG (epochs 4 and 10), to ask from which epoch the set of symbols in use stays fixed.
Server, CPU:  python lg_export_codes_early.py        # writes runs_core/stability/lg_codes_early.npz (integer arrays only, keys <run>:<epoch>)
"""
import glob
import os

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "runs_core", "stability")
EPOCHS = ("4", "10")


def main():
    torch.set_num_threads(2)
    arrays = {}
    runs = sorted(os.path.basename(os.path.dirname(p)) for p in glob.glob(os.path.join(OUT, "lg_V128_*", "efinal.pt")))
    for run in runs:
        for e in EPOCHS:
            arrays["%s:%s" % (run, e)] = torch.load(os.path.join(OUT, run, "e%s.pt" % e), map_location="cpu")["s"].numpy().astype(np.int16)   # our own audit tensors
    np.savez_compressed(os.path.join(OUT, "lg_codes_early.npz"), **arrays)
    print("wrote lg_codes_early.npz: %d runs, %d arrays" % (len(runs), len(arrays)))


if __name__ == "__main__":
    main()

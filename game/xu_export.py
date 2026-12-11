"""Block XU (cross-time play under filled codebooks; pre-registered in report/REPORT_NOTES.md before this script's first run): the inputs for the Receivers at the end of the 20 runs of block BT.

    python xu_export.py [--device cpu|cuda]        # -> runs_core/stability/xu_raw.npz

Per BT run: the symbols after epochs 25, 50 and at the end on the 10,000 clean test images (bt_codes.npz, the symbols the Sender sends; forward pass float32, evaluation mode, contiguous memory), the end Receiver's
normalised image representations (float16) and symbol embeddings (the same computation as block XT's export), the clean-test game accuracy in metrics.csv at the last epoch (for the pipeline rule), and the three candidate
partitions of block XT.  With --device cpu no GPU is touched; the script then uses XT_THREADS threads (default 8) and waits while the other project's CPU timing processes exist.
"""
import argparse
import csv
import os

import numpy as np
import torch

from game import MP1_DATA, require_one_gpu      # first: it puts the Mini-Project 1 modules on the path
from make_bt_jobs import lines
from train_game import load_test
from xt_export import listener, partitions, polite_wait

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "runs_core", "stability")


def last_test_acc(run):
    rows = [r for r in csv.DictReader(open(os.path.join(HERE, "runs", run, "metrics.csv"))) if r.get("test_acc")]
    assert int(rows[-1]["epoch"]) == 99, run
    return float(rows[-1]["test_acc"])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = p.parse_args()
    torch.set_num_threads(int(os.environ.get("XT_THREADS", "8")) if args.device == "cpu" else 2)
    require_one_gpu(args.device)
    x = load_test("cifar10", MP1_DATA, "cpu")[0].to(args.device)
    arrays = {"perms": partitions(x.size(0)).numpy().astype(np.int32)}
    bt = np.load(os.path.join(OUT, "bt_codes.npz"), allow_pickle=False)
    for line in lines():
        run = line.split()[0]
        if args.device == "cpu":
            polite_wait()
        for e in ("25", "50", "final"):
            arrays["%s:codes:%s" % (run, e)] = bt["%s:%s" % (run, e)].astype(np.int16)
        z, E = listener(run, "final", x, args.device)
        arrays["%s:z:final" % run] = z.cpu().numpy().astype(np.float16)
        arrays["%s:E:final" % run] = E.cpu().numpy().astype(np.float32)
        arrays["%s:metrics_acc:final" % run] = np.float64(last_test_acc(run))
        print("raw: %s done" % run, flush=True)
    np.savez_compressed(os.path.join(OUT, "xu_raw.npz"), **arrays)
    print("wrote xu_raw.npz (%d arrays)" % len(arrays))


if __name__ == "__main__":
    main()

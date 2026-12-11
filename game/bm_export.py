"""Block BM (pre-registered in report/REPORT_NOTES.md, "Pre-registration, block BM", before this script's first run): what probability does the Sender give to the symbols it does not send, at the epoch of a push of the
balance weight?

    python bm_export.py [--device cpu]        # -> runs_core/stability/bm_stats.npz

Snapshots: the Sender after the epoch of the push of the 28 runs of block BW (epoch 10, 25 or 50) and of the late pulse of block BT (epoch 5): checkpoint game_e<P>.pt.  For the 10,000 clean test images (forward pass
float32, evaluation mode, as in the code exports): the logits of the 128 symbols and their softmax at temperature 1 in float64 (the softmax that the usage-balance loss is computed from).  Four arrays of 128 numbers
per snapshot, keys <run>:<P>:<name>:  count (the images whose largest logit is the symbol's), log10_pmean (log10 of the mean over the images of the softmax probability), log10_pmax (log10 of its maximum over the
images), margin_min (the smallest over the images of the largest logit minus the symbol's logit).  With --device cpu no GPU is touched; the script then uses XT_THREADS threads (default 8) and waits while the other
project's CPU timing processes exist.
"""
import argparse
import math
import os

import numpy as np
import torch

from game import MP1_DATA, require_one_gpu      # first: it puts the Mini-Project 1 modules on the path
from make_bt_jobs import lines as bt_lines
from make_bw_jobs import lines as bw_lines
from stability_audit import feats, load_model
from train_game import load_test
from xt_export import polite_wait

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "runs_core", "stability")
V = 128
LN10 = math.log(10.0)


def snapshots():
    """(run, epoch of the push): the 18 runs of block BW and the 10 late-pulse runs of block BT"""
    out = []
    for line in bw_lines():
        run = line.split()[0]                                   # bw_V128_<policy>_p<P>_s<seed>
        out.append((run, run.split("_p")[1].split("_")[0]))
    for line in bt_lines():
        run = line.split()[0]                                   # bt_V128_<policy>_<arm>_s<seed>
        if "_lp_" in run:
            out.append((run, "5"))
    return out


def summarise(logits):
    """logits: (N, V) tensor -> the four arrays of one snapshot, computed in float64"""
    z = logits.double()
    n = z.size(0)
    top = z.max(1, keepdim=True).values
    logp = z - torch.logsumexp(z, dim=1, keepdim=True)
    return {"count": torch.bincount(z.argmax(1), minlength=z.size(1)).numpy().astype(np.int32),
            "log10_pmean": ((torch.logsumexp(logp, dim=0) - math.log(n)) / LN10).numpy(),
            "log10_pmax": (logp.max(0).values / LN10).numpy(),
            "margin_min": (top - z).min(0).values.numpy()}


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = p.parse_args()
    torch.set_num_threads(int(os.environ.get("XT_THREADS", "8")) if args.device == "cpu" else 2)
    require_one_gpu(args.device)
    x = load_test("cifar10", MP1_DATA, "cpu")[0].to(args.device)
    arrays = {}
    for run, epoch in snapshots():
        if args.device == "cpu":
            polite_wait()
        model, _ = load_model(run, int(epoch), args.device)
        logits = model._factors(model.send_head(feats(model.sender, x)))
        assert logits.dim() == 2 and logits.size(1) == V, logits.shape
        for k, a in summarise(logits.cpu()).items():
            arrays["%s:%s:%s" % (run, epoch, k)] = a
        print("stats: %s after epoch %s done" % (run, epoch), flush=True)
    np.savez_compressed(os.path.join(OUT, "bm_stats.npz"), **arrays)
    print("wrote bm_stats.npz (%d arrays)" % len(arrays))


if __name__ == "__main__":
    main()

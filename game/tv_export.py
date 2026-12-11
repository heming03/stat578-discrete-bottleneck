"""Block TV (pre-registered in report/REPORT_NOTES.md before this script's first run): the exports its gate reads.  Compute machine, one GPU, under the GPU lock:
    bash gpu_lock.sh tv_export nice -n 19 python tv_export.py
Part T: for every run of block LG and the snapshots after epochs 25, 26, 50, 51, 99 and the final model, the Sender's two largest symbol logits on each of the 10,000 clean test images (the symbols, their gap and
the spread of the 128 logits; forward pass in float32, evaluation mode, contiguous memory, as in the audit), and for the pairs 25-26, 50-51 and 99-final the soft agreement sum_u p_a(u) p_b(u) of the two softmax
distributions at the training temperature, with each distribution's self-agreement sum_u p(u)^2.
Part V1: the audit's reference codes of the four hard V = 128 runs of block OPT (200 epochs) after epochs 20, 50, 100 and at the end, read from the stored audit tensors.
Writes runs_core/stability/tv_ties.npz and tv_opt_codes.npz (numbers only).
"""
import glob
import os

import numpy as np
import torch
import torch.nn.functional as F

from game import MP1_DATA, require_one_gpu      # first: it puts the Mini-Project 1 modules on the path
from device import pick_device
from stability_audit import feats, load_model
from train_game import load_test

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "runs_core", "stability")
EPOCHS = ("25", "26", "50", "51", "99", "final")
PAIRS = (("25", "26"), ("50", "51"), ("99", "final"))
LG_ARMS = {"FFr": range(5, 10), "CCr": range(5, 10), "FCr": range(5, 10), "CFr": range(5, 10), "FF": range(3), "CC": range(3), "full_b0.3": range(3)}
OPT_EPOCHS = ("20", "50", "100", "final")


@torch.no_grad()
def leading(model, x):
    logits = model.send_head(feats(model.sender, x))
    assert logits.dim() == 2 and logits.size(1) == model.vocab and logits.dtype == torch.float32
    top1 = logits.argmax(-1)                                        # the test-time symbol, as Game.symbols
    v2, top2 = logits.scatter(1, top1[:, None], float("-inf")).max(-1)
    gap = logits.gather(1, top1[:, None]).squeeze(1) - v2
    return logits, {"top1": top1.cpu().numpy().astype(np.int16), "top2": top2.cpu().numpy().astype(np.int16), "gap": gap.cpu().numpy().astype(np.float32),
                    "spread": logits.std(-1).cpu().numpy().astype(np.float32)}


def main():
    torch.set_num_threads(2)
    device = pick_device(None)
    require_one_gpu(device)
    x = load_test("cifar10", MP1_DATA, "cpu")[0].to(device)
    arrays = {}
    for arm, seeds in LG_ARMS.items():
        for s in seeds:
            run = "lg_V128_%s_s%d" % (arm, s)
            soft = {}
            for e in EPOCHS:
                model, a = load_model(run, e if e == "final" else int(e), device)
                logits, rec = leading(model, x)
                for k, v in rec.items():
                    arrays["%s:%s:%s" % (run, e, k)] = v
                if any(e in p for p in PAIRS):
                    soft[e] = F.softmax(logits / float(a["tau"]), dim=-1)
            for ea, eb in PAIRS:
                key = "%s:%s-%s:" % (run, ea, eb)
                arrays[key + "soft"] = (soft[ea] * soft[eb]).sum(-1).cpu().numpy().astype(np.float32)
                arrays[key + "self_a"] = (soft[ea] ** 2).sum(-1).cpu().numpy().astype(np.float32)
                arrays[key + "self_b"] = (soft[eb] ** 2).sum(-1).cpu().numpy().astype(np.float32)
            print("ties: %s done" % run, flush=True)
    np.savez_compressed(os.path.join(OUT, "tv_ties.npz"), **arrays)
    opt = {}
    for d in sorted(glob.glob(os.path.join(OUT, "opt_V128_full_s*")) + glob.glob(os.path.join(OUT, "opt_V128_crop_s*"))):
        if not os.path.isdir(d):
            continue
        run = os.path.basename(d)
        for e in OPT_EPOCHS:
            opt["%s:%s" % (run, e)] = torch.load(os.path.join(d, "e%s.pt" % e), map_location="cpu")["s"].numpy().astype(np.int16)     # our own audit tensors
    np.savez_compressed(os.path.join(OUT, "tv_opt_codes.npz"), **opt)
    print("wrote tv_ties.npz (%d arrays) and tv_opt_codes.npz (%d arrays)" % (len(arrays), len(opt)))


if __name__ == "__main__":
    main()

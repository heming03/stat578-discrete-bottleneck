"""AUDIT EXPORT (descriptive; no rules; not a registered block): the clean-test InfoNCE bound of the end models of the runs that the dissociation audit compares (default recipe, block CB, block BW), and the inputs of
cross-time play for the runs of block BW.

    python audit_export.py [--device cpu]        # -> runs_core/stability/audit_end.npz

Written after the BW and BM gates had been read and before this script's first run; the numbers it makes are descriptive (the audit, audit/audit_dissociation.py, applies no threshold).  For every run, the end model
(game.pt): on the 10,000 clean test images the Sender's symbol (argmax), the Receiver's normalised image representation z and the normalised symbol embeddings E (forward pass float32, evaluation mode, as in
block XT's export); the trainer's clean-test game (three fixed partitions into candidate sets of 128, generator seed 1234; 78 sets each): the accuracy (pipeline check against metrics.csv) and the mean cross-entropy
of the cosine scores divided by the training temperature (0.1), i.e. the InfoNCE bound log2 128 - CE/ln 2 on the information, in bits, that the message carries about the Receiver's other image (a critic-dependent
lower bound).  Stored per run: <run>:ce, <run>:acc, <run>:codes (int16); for block BW also <run>:z (float16) and <run>:E (float32), the inputs of block XU's computation.  With --device cpu no GPU is touched;
the script uses XT_THREADS threads (default 8) and waits while the other project's CPU timing processes exist.
"""
import argparse
import math
import os

import numpy as np
import torch
import torch.nn.functional as F

from game import MP1_DATA, require_one_gpu      # first: it puts the Mini-Project 1 modules on the path
from make_bw_jobs import lines as bw_lines
from stability_audit import feats, load_model
from train_game import load_test
from xt_export import N_CAND, partitions, polite_wait

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "runs_core", "stability")


def runs():
    """the 48 runs: the recipe (full, crop), block CB at weights 0.1 and 0.3 (both policies), block BW"""
    out = ["%sV128_s%d" % (pre, s) for pre in ("", "crop_") for s in range(5)]
    out += ["cb_V128_%s_b%s_s%d" % (pol, w, s) for w in ("0.1", "0.3") for pol in ("full", "crop") for s in range(5)]
    return out + [line.split()[0] for line in bw_lines()]


def game_numbers(msg, z, perms, tau):
    """msg (n, d) and z (n, d), both with unit rows; perms (3, m * 128): the mean cross-entropy of scores / tau over all candidate sets, and the accuracy"""
    ce, hits, sets = 0.0, 0, 0
    target = torch.arange(N_CAND)
    for p in perms:
        for idx in p.reshape(-1, N_CAND):
            s = msg[idx] @ z[idx].T
            ce += float(F.cross_entropy(s / tau, target))
            hits += int((s.argmax(1) == target).sum())
            sets += 1
    return ce / sets, hits / (sets * N_CAND)


@torch.no_grad()
def end_model(run, x):
    model, _ = load_model(run, "final", "cpu")
    codes = model.symbols(feats(model.sender, x))
    z = F.normalize(model.recv_head(feats(model.receiver, x)), dim=-1)
    E = F.normalize(model.embed.weight.detach(), dim=0)                  # column m: the embedding of symbol m
    assert z.dtype == torch.float32 and E.shape[1] == model.vocab == 128 and E.shape[0] == z.size(1)
    return codes, z, E, float(model.temperature)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", choices=["cpu"], default="cpu")
    p.parse_args()
    torch.set_num_threads(int(os.environ.get("XT_THREADS", "8")))
    require_one_gpu("cpu")
    x = load_test("cifar10", MP1_DATA, "cpu")[0]
    perms = partitions(x.size(0))
    arrays = {}
    for run in runs():
        polite_wait()
        codes, z, E, tau = end_model(run, x)
        msg = E[:, codes].T
        ce, acc = game_numbers(msg, z, perms, tau)
        arrays["%s:ce" % run], arrays["%s:acc" % run], arrays["%s:codes" % run] = np.float64(ce), np.float64(acc), codes.numpy().astype(np.int16)
        if run.startswith("bw_"):
            arrays["%s:z" % run], arrays["%s:E" % run] = z.numpy().astype(np.float16), E.numpy().astype(np.float32)
        arrays["tau"] = np.float64(tau)
        print("audit: %s done" % run, flush=True)
    arrays["perms"] = perms.numpy().astype(np.int32)
    np.savez_compressed(os.path.join(OUT, "audit_end.npz"), **arrays)
    print("wrote audit_end.npz (%d arrays)" % len(arrays))


if __name__ == "__main__":
    main()

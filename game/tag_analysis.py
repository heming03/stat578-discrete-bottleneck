"""Block F: what a planted shared tag does to the word and the backbone.

    python tag_analysis.py --ckpt runs/<name>/game.pt [--out runs_core/<name>/tag.json]

The tag (tagdata.py) is re-applied from the checkpoint's own arguments.  On the 10,000 clean tagged test images and the 50,000 clean tagged
training images it records, for a discrete Sender: H(W), I(W; class), I(W; tag), I(W; (class, tag)) (excess plug-in bits, shuffled baseline,
bits), eta = I(W; class) / H(W), the number of words used; for every Sender and Receiver: the linear-probe accuracy of the TAG from the
features (chance 2^-bits).  The class probe is already in readouts.json (read on the same tagged clean images).  Nothing here decides anything;
tag_gate.py applies the pre-registered rules.
"""
import argparse
import json
import os

import torch

import attr_lib as A
from game import MP1_DATA, build_game, require_one_gpu, set_seed          # first: it puts Mini-Project 1 on the path

import readouts as R
import tagdata
from attributes import PROBE_SEED, linear_acc
from device import pick_device


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--out", default=None)
    p.add_argument("--data", default=MP1_DATA)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--device", default=None)
    args = p.parse_args()
    device = pick_device(args.device)
    require_one_gpu(device)
    ck = torch.load(args.ckpt, map_location=device)
    set_seed(ck["args"]["seed"])
    model = build_game(ck["cfg"]).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    a = ck["args"]
    bits = int(a.get("tag_bits", 0))
    tagdata.set_tag(bits, a.get("tag_seed", 0), bool(a.get("tag_shared", 1)))
    feats = R.extract(model, device, args.data, args.workers, "cifar10")
    tr, te = feats["train"], feats["test"]
    rec = {"ckpt": args.ckpt, "mode": model.mode, "seed": a["seed"], "aug": a.get("aug", "full"), "tag_bits": bits,
           "tag_shared": bool(a.get("tag_shared", 1)), "protocol": {"version": 1, "log_base": 2, "n_test": int(te["y"].numel())}}
    if bits:
        t_tr, t_te = tagdata.tag_values(int(tr["y"].numel()), 0), tagdata.tag_values(int(te["y"].numel()), 1)
        rec["tag_chance"] = 2.0 ** -bits
        for who in ("sender", "receiver"):
            rec["tag_probe_" + who] = linear_acc(tr[who].to(device), t_tr.to(device), te[who].to(device), t_te.to(device), 2 ** bits, PROBE_SEED, n_val=5000)
    sym = te.get("sym")
    if sym is not None and model.mode == "discrete":
        w, y = sym.cpu().long(), te["y"].cpu().long()
        n_word = model.vocab ** model.n_symbols
        counts = torch.bincount(w, minlength=n_word).double()
        pr = counts[counts > 0] / counts.sum()
        rec["H_word"] = float(-(pr * torch.log2(pr)).sum())
        rec["used_words"] = int((counts > 0).sum())
        rec["I_class"] = A.excess_mi_bits(w, y, n_word, 10)
        rec["eta"] = rec["I_class"] / rec["H_word"]
        if bits:
            tg = tagdata.tag_values(int(te["y"].numel()), 1).long()
            rec["I_tag"] = A.excess_mi_bits(w, tg, n_word, 2 ** bits)
            rec["I_joint"] = A.excess_mi_bits(w, y * (2 ** bits) + tg, n_word, 10 * 2 ** bits)
    out = args.out or os.path.join(os.path.dirname(args.ckpt), "tag.json")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w") as f:
        json.dump(rec, f, indent=2, sort_keys=True)
    print(" ".join("%s %s" % (k, ("%.3f" % v) if isinstance(v, float) else v) for k, v in rec.items() if k not in ("ckpt", "protocol")))
    print("wrote", out)


if __name__ == "__main__":
    main()

"""The words of a SimCLR run with a k-bit projection: what the code says about the class, and how many bits it uses.

    python simclr_code_analysis.py --run runs/<name> [--out runs_core/<name>/simclr_code.json]

Reads <run>/args.json and <run>/last.pt (train_simclr.py saves the full SimCLRBits state there at the end), computes the k signs of the
projection of the encoder's features on the 10,000 clean CIFAR-10 test images, turns them into an integer word (bit j has weight 2^j) and records
H(word), I(word; class) (excess plug-in bits, shuffled baseline: the estimator of attributes.py and tag_analysis.py), eta = I / H, the number of
words used and the entropy of each bit.  The class probes of the same run are in readouts.json (the encoder is the Sender).
"""
import argparse
import json
import os

import torch

import attr_lib as A
from game import MP1_DATA, require_one_gpu, set_seed                      # first: it puts Mini-Project 1 on the path

import cifar_data
from device import pick_device
from train_simclr import SimCLRBits


@torch.no_grad()
def codes(model, device, root, workers):
    _, test = cifar_data.get_eval_datasets("cifar10", root)
    out, ys = [], []
    for x, y in torch.utils.data.DataLoader(test, batch_size=1000, shuffle=False, num_workers=workers):
        h = model.encoder(x.to(device)).float()
        z = model.projector(h)
        out.append((z >= 0).long().cpu())
        ys.append(y)
    bits = torch.cat(out)                                              # (n, k) of 0/1
    word = (bits * (2 ** torch.arange(bits.size(1)))).sum(1)
    return bits, word, torch.cat(ys)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--out", default=None)
    p.add_argument("--data", default=MP1_DATA)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--device", default=None)
    args = p.parse_args()
    a = json.load(open(os.path.join(args.run, "args.json")))
    if not a.get("bits"):
        raise SystemExit("%s has no bit projection (bits = 0): nothing to analyse" % args.run)
    device = pick_device(args.device)
    require_one_gpu(device)
    set_seed(a["seed"])
    model = SimCLRBits(a["proj_dim"], a["temperature"], a["bits"], a["quant"], bool(a.get("separate", 0)), a.get("head", "mlp"), a.get("loss", "ntxent")).to(device)
    model.load_state_dict(torch.load(os.path.join(args.run, "last.pt"), map_location=device)["model"])
    model.eval()
    bits, word, y = codes(model, device, args.data, args.workers)
    k = a["bits"]
    n_word = 2 ** k
    counts = torch.bincount(word, minlength=n_word).double()
    pr = counts[counts > 0] / counts.sum()
    H = float(-(pr * torch.log2(pr)).sum())
    I = A.excess_mi_bits(word, y, n_word, 10)
    p1 = bits.double().mean(0).clamp(1e-9, 1 - 1e-9)
    bit_H = (-(p1 * torch.log2(p1) + (1 - p1) * torch.log2(1 - p1))).tolist()
    rec = {"run": args.run, "seed": a["seed"], "aug": a.get("aug", "full"), "bits": k, "quant": a["quant"], "temperature": a["temperature"],
           "H_word": H, "I_class": I, "eta": I / H, "used_words": int((counts > 0).sum()), "bit_entropies": bit_H,
           "sum_bit_entropy": float(sum(bit_H)), "n_test": int(y.numel()), "protocol": {"version": 1, "log_base": 2}}
    out = args.out or os.path.join(args.run, "simclr_code.json")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    json.dump(rec, open(out, "w"), indent=2, sort_keys=True)
    print("k=%d  H(word) %.2f bits (sum of bit entropies %.2f)  I(word; class) %.3f  eta %.3f  words used %d of %d" % (k, H, rec["sum_bit_entropy"], I, I / H, rec["used_words"], n_word))
    print("wrote", out)


if __name__ == "__main__":
    main()

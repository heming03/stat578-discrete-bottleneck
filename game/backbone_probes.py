"""The backbone side of the information ledger: what the frozen Sender backbone retains about the nine pixel attributes and about the class.

    python backbone_probes.py --ckpt runs/<name>/game.pt [--out runs_core/<name>/backbone_probes.json]
    python backbone_probes.py --untrained --seed 0 --out runs_core/floor_s0/backbone_probes.json

For each target a linear probe is fitted on the 50,000 clean training features (5,000 of them held out to pick the weight decay, as in readouts.py) and evaluated on the
10,000 test images.  Targets: the nine attributes of attr_lib.pixel_attribute_values (mean_r, mean_g, mean_b, brightness, contrast, saturation, edges, top_minus_bottom,
left_minus_right), each cut into 5 bins whose EDGES come from the training images (so the same attribute has the same meaning on both splits; this is the cut used for
the word-attribute information of attributes.py, which cuts the test images by their own quantiles: the two differ negligibly), and the class (10).  Reported per target:
accuracy, and bits = log2(K) - CE / ln 2 on the test images, the information a LINEAR decoder extracts (usable information in the sense of Xu et al. 2020; it can be
negative; for the variational family of this probe it is a lower bound on the mutual information, nothing more).  For the class also the per-class accuracy and the
confusion matrix of the probe.  The words' side is word_info in attributes.py (plug-in mutual information of the word with the same attributes): a message and a
backbone are compared in bits, attribute by attribute.
"""
import argparse
import json
import math
import os

import torch
import torch.nn.functional as F

import attr_lib as A
from game import Game, MP1_DATA, build_game, require_one_gpu, set_seed          # first: it puts Mini-Project 1 on the path

import data
import readouts as R
from attributes import load_clean
from device import pick_device

EDGE_Q = (0.2, 0.4, 0.6, 0.8)


def bin_labels(v_train, v_test, bins=5):
    """equal-frequency bins of the training values and the test values cut at the training quantiles."""
    q = torch.tensor([i / bins for i in range(1, bins)], dtype=v_train.dtype)
    edges = torch.quantile(v_train.cpu(), q)
    return A.quantile_bins(v_train.cpu(), bins), torch.bucketize(v_test.cpu(), edges)


def probe(f_tr, y_tr, f_te, y_te, classes, seed=1234):
    """linear probe: (accuracy, bits, logits on the test features)."""
    ia, iv = (t.to(f_tr.device) for t in R.split(f_tr.size(0), seed, n_val=5000))
    xa, xv, xt = R.standardize(f_tr[ia], f_tr[iv], f_te)
    lin, _ = R.fit_linear(xa, y_tr[ia], xv, y_tr[iv], classes)
    with torch.no_grad():
        logits = lin(xt)
    ce = F.cross_entropy(logits, y_te).item()
    return (logits.argmax(1) == y_te).float().mean().item(), (math.log(classes) - ce) / math.log(2), logits


def confusion(logits, y, classes=10):
    """(classes, classes) counts: row = true class, column = predicted class."""
    return torch.bincount(y.cpu() * classes + logits.argmax(1).cpu(), minlength=classes * classes).view(classes, classes)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default=None)
    p.add_argument("--untrained", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    p.add_argument("--data", default=MP1_DATA)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--device", default=None)
    args = p.parse_args()
    if bool(args.ckpt) == bool(args.untrained):
        raise SystemExit("give exactly one of --ckpt and --untrained")
    device = pick_device(args.device)
    require_one_gpu(device)
    if args.untrained:
        set_seed(args.seed)
        model = Game("discrete", 4).to(device)
        meta = {"untrained": True, "seed": args.seed}
    else:
        ck = torch.load(args.ckpt, map_location=device)
        set_seed(ck["args"]["seed"])
        model = build_game(ck["cfg"]).to(device)
        model.load_state_dict(ck["model"])
        meta = {"untrained": False, "ckpt": args.ckpt, "seed": ck["args"]["seed"], "aug": ck["args"].get("aug", "full"), "mode": ck["cfg"]["mode"], "vocab": ck["cfg"]["vocab"]}
    model.eval()
    feats = R.extract(model, device, args.data, args.workers, "cifar10")
    tr, te = feats["train"], feats["test"]
    f_tr, f_te = tr["sender"].float(), te["sender"].float()
    x_tr, y_tr = load_clean("cifar10", args.data, True)
    x_te, y_te = load_clean("cifar10", args.data, False)
    mean = torch.tensor(data.CIFAR_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(data.CIFAR_STD).view(1, 3, 1, 1)
    v_tr, v_te = A.pixel_attribute_values(x_tr * std + mean), A.pixel_attribute_values(x_te * std + mean)
    out = dict(meta, protocol={"version": 1, "log_base": 2, "bins": 5, "n_train": int(f_tr.size(0)), "n_test": int(f_te.size(0))}, attr={}, **{"class": {}})
    for name in v_tr:
        l_tr, l_te = bin_labels(v_tr[name], v_te[name])
        acc, bits, _ = probe(f_tr, l_tr.to(device), f_te, l_te.to(device), 5)
        out["attr"][name] = {"acc": acc, "bits": bits}
    acc, bits, logits = probe(f_tr, y_tr.to(device), f_te, y_te.to(device), 10)
    conf = confusion(logits, y_te.to(device))
    out["class"] = {"acc": acc, "bits": bits, "per_class_acc": (conf.diag().double() / conf.sum(1).double()).tolist(), "confusion": conf.tolist()}
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=1)
    print("class acc %.3f bits %.3f | attributes (bits): %s" % (acc, bits, " ".join("%s %.2f" % (k[:9], v["bits"]) for k, v in out["attr"].items())))
    print("wrote", args.out)


if __name__ == "__main__":
    main()

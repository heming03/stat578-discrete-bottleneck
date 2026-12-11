"""Initial visibility of the nine pixel attributes in the UNTRAINED Sender backbone (exploratory; REPORT_NOTES.md, 'Exploratory ... visibility on CIFAR-10').

    python cifar_visibility.py --seeds 0 1 2 3 4 --out runs_core/cifar_visibility.json

For each seed the untrained Sender (the ResNet-18 of game.py, eval mode) is run on the 10,000 clean test images; each attribute of attr_lib.pixel_attribute_values is cut into 5 equal-frequency bins at the
training quantiles (as in backbone_probes.py), and the visibility of the attribute is the fraction of the total variance of the 512-d features that lies between the bins, trace(between) / trace(total): the
quantity that block E2 manipulates in the synthetic world (synth_accessibility.py).  Reads no result of any trained model.  Needs one visible GPU (GPU 3).
"""
import argparse
import json
import os

import torch

import attr_lib as A
from game import Game, MP1_DATA, require_one_gpu, set_seed          # first: it puts Mini-Project 1 on the path

import data
import readouts as R
from attributes import load_clean
from backbone_probes import bin_labels
from device import pick_device


def share_by_labels(feat, labels, k):
    """fraction of the total feature variance that lies between the k label values."""
    feat = feat.double()
    mu = feat.mean(0)
    total = float(((feat - mu) ** 2).sum())
    between = 0.0
    for v in range(k):
        m = labels == v
        n = int(m.sum())
        if n:
            between += n * float(((feat[m].mean(0) - mu) ** 2).sum())
    return between / total if total > 0 else 0.0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--out", required=True)
    p.add_argument("--data", default=MP1_DATA)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--device", default=None)
    args = p.parse_args()
    device = pick_device(args.device)
    require_one_gpu(device)
    x_tr, _ = load_clean("cifar10", args.data, True)
    x_te, _ = load_clean("cifar10", args.data, False)
    mean = torch.tensor(data.CIFAR_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(data.CIFAR_STD).view(1, 3, 1, 1)
    v_tr, v_te = A.pixel_attribute_values(x_tr * std + mean), A.pixel_attribute_values(x_te * std + mean)
    labels = {name: bin_labels(v_tr[name], v_te[name])[1] for name in v_tr}
    out = {"protocol": {"bins": 5, "n_test": int(x_te.size(0)), "feature_dim": 512}, "seeds": {}}
    for seed in args.seeds:
        set_seed(seed)
        model = Game("discrete", 4).to(device)
        model.eval()
        feats = R.extract(model, device, args.data, args.workers, "cifar10")
        f_te = feats["test"]["sender"].float().cpu()
        out["seeds"][str(seed)] = {name: share_by_labels(f_te, labels[name], 5) for name in labels}
        print("seed %d: %s" % (seed, " ".join("%s %.3f" % (k[:9], v) for k, v in out["seeds"][str(seed)].items())), flush=True)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=1)
    print("wrote", args.out)


if __name__ == "__main__":
    main()

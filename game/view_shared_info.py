"""Model-free: how much of each pixel attribute do two augmented views of the same image share?   (quantity 1 of the project)

    python view_shared_info.py [--n 10000] [--draws 3] --out runs_core/view_shared_info.json

For each augmentation policy (full = Mini-Project 1 pipeline, crop = random resized crop and flip only, color = flip + colour jitter + grayscale without the crop), draw two independent views of the
first n CIFAR-10 test images, compute nine low-level attributes on both, cut each into 5 equal-frequency bins (pooled over the two views)
and return the excess plug-in mutual information I(a(view 1); a(view 2)) in bits (shuffled-baseline corrected).  The ceiling is log2(5) =
2.32 bits.  The class label is shared by construction (H(Y) = log2 10 = 3.32 bits).  No network is involved: this is a property of the
data and the augmentation, the 'information shared across augmented views' of the three-way distinction, measured per attribute.
Repeated for several independent draws of the augmentation to show the sampling variation.
"""
import argparse
import json
import math
import os

import torch
from torch.utils.data import DataLoader, Subset

import attr_lib as A
from game import MP1_DATA

import cifar_data
import data


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=10000)
    p.add_argument("--draws", type=int, default=3)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--data", default=MP1_DATA)
    p.add_argument("--out", default="runs_core/view_shared_info.json")
    p.add_argument("--policies", default="full,crop", help="comma-separated augmentation policies (full, crop, color)")
    args = p.parse_args()
    mean = torch.tensor(data.CIFAR_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(data.CIFAR_STD).view(1, 3, 1, 1)
    result = {"n": args.n, "bins": 5, "max_bits": math.log2(5), "class_bits": math.log2(10), "policies": {}}
    for policy in args.policies.split(","):
        ds = Subset(cifar_data.get_ssl_dataset("cifar10", args.data, train=False, aug=policy), range(args.n))
        per_draw = []
        for draw in range(args.draws):
            torch.manual_seed(1000 + draw)
            v1, v2 = [], []
            for (a, b), _ in DataLoader(ds, batch_size=500, shuffle=False, num_workers=args.workers):
                v1.append(a * std + mean)
                v2.append(b * std + mean)
            v1, v2 = torch.cat(v1), torch.cat(v2)
            a1, a2 = A.pixel_attribute_values(v1), A.pixel_attribute_values(v2)
            per_draw.append({k: A.shared_attribute_info(a1[k], a2[k], 5, seed=draw)[0] for k in a1})
            print(policy, draw, " ".join("%s %.2f" % kv for kv in per_draw[-1].items()), flush=True)
        names = list(per_draw[0])
        result["policies"][policy] = {k: {"shared_bits": sum(d[k] for d in per_draw) / len(per_draw),
                                          "min": min(d[k] for d in per_draw), "max": max(d[k] for d in per_draw)} for k in names}
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(result, f, indent=2, sort_keys=True)
    print("wrote", args.out)


if __name__ == "__main__":
    main()

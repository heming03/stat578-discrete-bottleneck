"""CIFAR-10 and CIFAR-100 with the Mini-Project 1 augmentations and normalisation.

CIFAR-100 is downloaded only when ALLOW_DOWNLOAD=1 is set, so a missing data set fails loudly instead of fetching 160 MB.
"""
import os

import torchvision.transforms as T
from torchvision.datasets import CIFAR10, CIFAR100

import data                                    # Mini-Project 1 (game.py puts it on the path)
import tagdata                                 # block F: a planted shared code (inactive unless set_tag was called)

DATASETS = {"cifar10": (CIFAR10, 10), "cifar100": (CIFAR100, 100)}


def num_classes(name):
    return DATASETS[name][1]


def _make(name, root, train, transform):
    cls = DATASETS[name][0]
    download = name == "cifar10" or os.environ.get("ALLOW_DOWNLOAD") == "1"
    return cls(root, train=train, download=download, transform=transform)


def parse_aug(name):
    """Policy name -> (kind, parameter).  full | crop | color, and the dose policies of the dose-response block (report/REPORT_NOTES.md, block DR):
         jit<s>   the full pipeline with the colour augmentation scaled by s: ColorJitter(0.4 s, 0.4 s, 0.4 s, 0.1 s) applied with probability 0.8 and grayscale with probability 0.2 s
                  (jit1 is the full pipeline, jit0 is crop and flip only, jit2 is twice the default strength); the crop is the default one (scale 0.2 to 1)
         cs<m>    the full pipeline with the random resized crop restricted to scales m to 1 (cs0.2 is the full pipeline; cs1 has no crop and is the 'color' policy)"""
    if name in ("full", "crop", "color"):
        return name, None
    for prefix in ("jit", "cs"):
        if name.startswith(prefix):
            try:
                v = float(name[len(prefix):])
            except ValueError:
                break
            if prefix == "jit" and 0.0 <= v <= 3.0:
                return "jit", v
            if prefix == "cs" and 0.0 < v <= 1.0:
                return "cs", v
    raise ValueError("unknown augmentation policy %r (full, crop, color, jit<0..3>, cs<0..1>)" % name)


def check_aug(name):
    """argparse type for --aug."""
    import argparse
    try:
        parse_aug(name)
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e))
    return name


def ssl_transform(aug="full"):
    """full: the Mini-Project 1 pipeline (crop, flip, colour jitter, grayscale).  crop: crop and flip only, so the two views
    of an image share their colours (the nuisance the full pipeline removes).  color: flip, colour jitter and grayscale, NO crop, so
    the two views share their layout and texture (the other nuisance the full pipeline removes) and differ in colour; same jitter
    and grayscale parameters as the full pipeline.  jit<s> and cs<m>: the dose policies (parse_aug)."""
    kind, v = parse_aug(aug)
    norm = [T.ToTensor(), T.Normalize(data.CIFAR_MEAN, data.CIFAR_STD)]
    if kind == "full":
        return data.ssl_transform()
    if kind == "color":
        return T.Compose([T.RandomHorizontalFlip(), T.RandomApply([T.ColorJitter(0.4, 0.4, 0.4, 0.1)], p=0.8), T.RandomGrayscale(p=0.2)] + norm)
    if kind == "crop":
        return T.Compose([T.RandomResizedCrop(32, scale=(0.2, 1.0)), T.RandomHorizontalFlip()] + norm)
    if kind == "jit":
        return T.Compose([T.RandomResizedCrop(32, scale=(0.2, 1.0)), T.RandomHorizontalFlip(), T.RandomApply([T.ColorJitter(0.4 * v, 0.4 * v, 0.4 * v, 0.1 * v)], p=0.8),
                          T.RandomGrayscale(p=0.2 * v)] + norm)
    crop = [] if v >= 1.0 else [T.RandomResizedCrop(32, scale=(v, 1.0))]          # kind == "cs"
    return T.Compose(crop + [T.RandomHorizontalFlip(), T.RandomApply([T.ColorJitter(0.4, 0.4, 0.4, 0.1)], p=0.8), T.RandomGrayscale(p=0.2)] + norm)


def get_ssl_dataset(name, root, train=True, aug="full"):
    """Two independently augmented views of every image."""
    return tagdata.wrap(_make(name, root, train, data.TwoViewTransform(ssl_transform(aug))), 0 if train else 1, pair=True)


def get_eval_datasets(name, root):
    """Clean (train, test) sets."""
    return (tagdata.wrap(_make(name, root, True, data.eval_transform()), 0, pair=False),
            tagdata.wrap(_make(name, root, False, data.eval_transform()), 1, pair=False))

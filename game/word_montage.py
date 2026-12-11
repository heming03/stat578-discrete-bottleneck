"""What does a word look like?   python word_montage.py [--names V128_s0 crop_V128_s0 color_V128_s0]   (server, CPU)

For each V = 128 Sender (full, crop-only, colour-only augmentation, seed 0) the ten most frequent words on the first 5,000 clean test images: the mean
image of the images that get the word, the dominant class of those images and its share, the number of images.  Reads runs_core/<name>/attributes_feats.pt
(the words of attributes.py) and the CIFAR-10 test images; writes runs_core/word_montage.npz, which make_core_figures.py draws (fig_words).
"""
import argparse
import os

import numpy as np
import torch
from torchvision.datasets import CIFAR10

from game import MP1_DATA

HERE = os.path.dirname(os.path.abspath(__file__))
CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--names", nargs="+", default=["V128_s0", "crop_V128_s0", "color_V128_s0"])
    p.add_argument("--top", type=int, default=10)
    args = p.parse_args()
    ds = CIFAR10(MP1_DATA, train=False, download=False)
    imgs = ds.data[:5000].astype(np.float32) / 255.0
    labels = np.array(ds.targets[:5000])
    out = {"names": np.array(args.names)}
    means, dom, share, count = [], [], [], []
    for n in args.names:
        f = torch.load(os.path.join(HERE, "runs_core", n, "attributes_feats.pt"), map_location="cpu", weights_only=False)
        sym, y = f["sym"].numpy().astype(int), f["y"].numpy()
        assert (y == labels).all(), "the saved labels are not the first 5,000 test labels in order"
        words, cnt = np.unique(sym, return_counts=True)
        order = np.argsort(-cnt)[: args.top]
        m, d, s, c = [], [], [], []
        for w in words[order]:
            sel = sym == w
            m.append(imgs[sel].mean(0))
            hist = np.bincount(labels[sel], minlength=10)
            d.append(int(hist.argmax()))
            s.append(float(hist.max() / sel.sum()))
            c.append(int(sel.sum()))
        means.append(m), dom.append(d), share.append(s), count.append(c)
    out.update(means=np.array(means), dominant=np.array(dom), share=np.array(share), count=np.array(count), classes=np.array(CLASSES))
    np.savez(os.path.join(HERE, "runs_core", "word_montage.npz"), **out)
    print("wrote runs_core/word_montage.npz", {k: np.asarray(v).shape for k, v in out.items()})


if __name__ == "__main__":
    main()

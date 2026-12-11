"""CIFAR-10 pictures for the slides, and augmented views made with the same recipe as the experiments.

   python3 make_images.py            (from talk/beamer)  ->  cifar/*.png

Reads the CIFAR-10 test batch from CIFAR_DIR (a local copy of the public data set; nothing is trained or evaluated here),
cuts out the pictures that the slides use, and builds augmented views with Pillow in the way that Mini-Project 1 does
(torchvision RandomResizedCrop(32, scale=(0.2, 1)), RandomHorizontalFlip, RandomApply(ColorJitter(0.4, 0.4, 0.4, 0.1), p=0.8),
RandomGrayscale(p=0.2)).  The views are for illustration only; the experiments use torchvision itself.
"""
import colorsys
import math
import os
import pickle
import random

import numpy as np
from PIL import Image, ImageEnhance

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "cifar")
CIFAR_DIR = os.environ.get("CIFAR_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "miniproject1", "data", "cifar-10-batches-py"))
NAMES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]

# the pictures the slides use (index in the CIFAR-10 test batch)
PICK = {"airplane": [10, 44, 90], "automobile": [81, 82, 6], "bird": [67, 75], "cat": [0, 8], "deer": [36, 100],
        "dog": [16, 33], "frog": [29, 19], "horse": [48, 13], "ship": [2, 54], "truck": [23, 14]}


def load():
    with open(os.path.join(CIFAR_DIR, "test_batch"), "rb") as f:
        d = pickle.load(f, encoding="bytes")
    X = d[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    return X, np.array(d[b"labels"])


def up(im, size=256):
    return im.resize((size, size), Image.NEAREST)


def random_resized_crop(img, rng, scale=(0.2, 1.0), ratio=(3 / 4, 4 / 3)):
    W, H = img.size
    area = W * H
    for _ in range(10):
        target = area * rng.uniform(*scale)
        aspect = math.exp(rng.uniform(math.log(ratio[0]), math.log(ratio[1])))
        w, h = int(round(math.sqrt(target * aspect))), int(round(math.sqrt(target / aspect)))
        if 0 < w <= W and 0 < h <= H:
            i, j = rng.randint(0, H - h), rng.randint(0, W - w)
            return img.crop((j, i, j + w, i + h)).resize((32, 32), Image.BILINEAR)
    return img


def jitter(img, rng, b=0.4, c=0.4, s=0.4, h=0.1):
    ops = ["b", "c", "s", "h"]
    rng.shuffle(ops)
    for op in ops:
        if op == "b":
            img = ImageEnhance.Brightness(img).enhance(rng.uniform(1 - b, 1 + b))
        elif op == "c":
            img = ImageEnhance.Contrast(img).enhance(rng.uniform(1 - c, 1 + c))
        elif op == "s":
            img = ImageEnhance.Color(img).enhance(rng.uniform(1 - s, 1 + s))
        else:
            shift = rng.uniform(-h, h)
            arr = np.asarray(img).astype(np.float32) / 255.0
            out = np.empty_like(arr)
            for y in range(arr.shape[0]):
                for x in range(arr.shape[1]):
                    hh, ss, vv = colorsys.rgb_to_hsv(*arr[y, x])
                    out[y, x] = colorsys.hsv_to_rgb((hh + shift) % 1.0, ss, vv)
            img = Image.fromarray((out * 255).round().astype(np.uint8))
    return img


def view(img, seed, full=True, scale=(0.2, 1.0), gray=True):
    """One augmented view.  full: crop, flip, colour jitter (p=0.8), grayscale (p=0.2); otherwise crop and flip only."""
    rng = random.Random(seed)
    img = random_resized_crop(img, rng, scale=scale)
    if rng.random() < 0.5:
        img = img.transpose(Image.FLIP_LEFT_RIGHT)
    if full:
        if rng.random() < 0.8:
            img = jitter(img, rng)
        if rng.random() < 0.2 and gray:
            img = img.convert("L").convert("RGB")
    return img


# views used on the slides: (file, source picture, seed, full augmentation?)
VIEWS = [("v_horse_sender", 48, 4, True), ("v_horse_receiver", 48, 5, True),
         ("v_car_full1", 81, 101, True), ("v_car_full2", 81, 103, True), ("v_car_full3", 81, 106, True), ("v_car_full4", 81, 104, True),
         ("v_car_crop1", 81, 101, False), ("v_car_crop2", 81, 103, False), ("v_car_crop3", 81, 106, False), ("v_car_crop4", 81, 100, False)]


def main():
    os.makedirs(OUT, exist_ok=True)
    X, y = load()
    allidx = []
    for name, idxs in PICK.items():
        for i in idxs:
            up(Image.fromarray(X[i])).save(os.path.join(OUT, "c_%s%d.png" % (name, i)))
            allidx.append(i)
    for fname, i, seed, full in VIEWS:
        up(view(Image.fromarray(X[i]), seed, full)).save(os.path.join(OUT, fname + ".png"))
    # candidates: one moderately cropped augmented view of every picture, for the grid of 128 candidates
    for k, i in enumerate(allidx):
        up(view(Image.fromarray(X[i]), 5000 + i, True, scale=(0.5, 1.0), gray=False)).save(os.path.join(OUT, "cand_%02d.png" % k))
    print("saved", len(allidx), "pictures,", len(VIEWS), "views,", len(allidx), "candidates")


if __name__ == "__main__":
    main()

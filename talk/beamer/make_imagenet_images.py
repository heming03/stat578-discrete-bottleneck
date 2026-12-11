"""ImageNet photos for the slides about the paper, and augmented views of them (illustration only).

   python3 -I make_imagenet_images.py        (from talk/beamer)  ->  inet/*.jpg

Reads the 23 ILSVRC-2012 validation photos in ./imagenet (one photo per class, from the public repository
EliSchwartz/imagenet-sample-images), cuts square thumbnails, and draws augmented views with Pillow in the style of SimCLR, which the
paper follows: random crop and resize, colour jitter and grayscale, Gaussian blur.  Nothing is trained or evaluated here.  The views
are for illustration; the experiments of this project use torchvision's transforms on CIFAR-10 (see make_images.py).
"""
import glob
import math
import os
import random

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "imagenet")
OUT = os.path.join(HERE, "inet")

# short name -> ImageNet class name in the file name;  (cx, cy): where the square thumbnail is centred (0..1) when the photo is not square
PHOTOS = {
    "beagle": ("beagle", (0.5, 0.5)), "shepherd": ("German_shepherd", (0.5, 0.5)), "husky": ("Siberian_husky", (0.5, 0.6)),
    "goldfinch": ("goldfinch", (0.4, 0.5)), "jay": ("jay", (0.5, 0.5)), "eagle": ("bald_eagle", (0.5, 0.45)),
    "sports": ("sports_car", (0.45, 0.5)), "convertible": ("convertible", (0.5, 0.5)), "minivan": ("minivan", (0.5, 0.5)),
    "speedboat": ("speedboat", (0.55, 0.5)), "schooner": ("schooner", (0.5, 0.5)), "liner": ("liner", (0.5, 0.5)),
    "tabby": ("tabby", (0.5, 0.5)), "lion": ("lion", (0.5, 0.5)), "apple": ("Granny_Smith", (0.5, 0.5)),
    "zebra": ("zebra", (0.7, 0.5)), "airliner": ("airliner", (0.45, 0.5)), "daisy": ("daisy", (0.6, 0.5)),
    "train": ("steam_locomotive", (0.5, 0.5)), "strawberry": ("strawberry", (0.5, 0.5)), "monarch": ("monarch", (0.45, 0.5)),
    "guitar": ("acoustic_guitar", (0.5, 0.5)),
}
SIZE = 300


def load(short):
    cls = PHOTOS[short][0]
    path = glob.glob(os.path.join(SRC, "n*_%s.JPEG" % cls))[0]
    return Image.open(path).convert("RGB")


def square(im, size=SIZE, center=(0.5, 0.5)):
    w, h = im.size
    s = min(w, h)
    x0 = int(round(min(max(center[0] * w - s / 2, 0), w - s)))
    y0 = int(round(min(max(center[1] * h - s / 2, 0), h - s)))
    return im.crop((x0, y0, x0 + s, y0 + s)).resize((size, size), Image.LANCZOS)


def base(short, size=480):
    return square(load(short), size, PHOTOS[short][1])


def random_resized_crop(img, rng, scale=(0.25, 1.0), ratio=(3 / 4, 4 / 3), out=SIZE):
    W, H = img.size
    area = W * H
    for _ in range(20):
        target = area * rng.uniform(*scale)
        aspect = math.exp(rng.uniform(math.log(ratio[0]), math.log(ratio[1])))
        w, h = int(round(math.sqrt(target * aspect))), int(round(math.sqrt(target / aspect)))
        if 0 < w <= W and 0 < h <= H:
            i, j = rng.randint(0, H - h), rng.randint(0, W - w)
            return img.crop((j, i, j + w, i + h)).resize((out, out), Image.LANCZOS)
    return img.resize((out, out), Image.LANCZOS)


def hue_shift(img, shift):
    h, s, v = img.convert("HSV").split()
    h = h.point(lambda x: int((x + shift * 255) % 256))
    return Image.merge("HSV", (h, s, v)).convert("RGB")


def jitter(img, rng, b=0.8, c=0.8, s=0.8, h=0.2):
    """SimCLR's colour jitter with strength 1: brightness, contrast, saturation 0.8 and hue 0.2, in random order."""
    ops = ["b", "c", "s", "h"]
    rng.shuffle(ops)
    for op in ops:
        if op == "b":
            img = ImageEnhance.Brightness(img).enhance(rng.uniform(max(1 - b, 0.05), 1 + b))
        elif op == "c":
            img = ImageEnhance.Contrast(img).enhance(rng.uniform(max(1 - c, 0.05), 1 + c))
        elif op == "s":
            img = ImageEnhance.Color(img).enhance(rng.uniform(max(1 - s, 0.05), 1 + s))
        else:
            img = hue_shift(img, rng.uniform(-h, h))
    return img


def view(img, seed, scale=(0.25, 1.0), jit=True, jit_strength=1.0, p_gray=0.2, p_blur=0.5, force_gray=False, blur_radius=None):
    """One augmented view: crop and resize, colour jitter (p = 0.8), grayscale (p = 0.2), Gaussian blur (p = 0.5)."""
    rng = random.Random(seed)
    img = random_resized_crop(img, rng, scale=scale)
    if jit and rng.random() < 0.8:
        k = jit_strength
        img = jitter(img, rng, 0.8 * k, 0.8 * k, 0.8 * k, 0.2 * k)
    if force_gray or (jit and rng.random() < p_gray):
        img = img.convert("L").convert("RGB")
    if blur_radius is not None:
        img = img.filter(ImageFilter.GaussianBlur(radius=blur_radius * SIZE / 224))
    elif rng.random() < p_blur:
        img = img.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.1, 2.0) * SIZE / 224))
    return img


def save(img, name):
    img.convert("RGB").save(os.path.join(OUT, name + ".jpg"), quality=90)


# the views of the beagle that the slides use: (file, seed, crop scale, jitter strength, forced grayscale, blur radius)
HERO = [("h_sender", 9, (0.7, 1.0), 0.5, False, 0.0), ("h_receiver", 38, (0.3, 0.55), 0.7, False, 0.0),
        ("h_v1", 9, (0.7, 1.0), 0.5, False, 0.0), ("h_v2", 38, (0.3, 0.55), 0.7, False, 0.0),
        ("h_v3", 3, (0.35, 0.7), 0.7, True, 0.0), ("h_v4", 17, (0.5, 0.9), 0.7, False, 1.8)]


def main():
    os.makedirs(OUT, exist_ok=True)
    for f in glob.glob(os.path.join(OUT, "*.jpg")):
        os.remove(f)
    n = 0
    for short in PHOTOS:
        save(base(short, SIZE), "p_" + short)                                              # plain square thumbnail
        save(view(base(short), 900 + n, scale=(0.5, 1.0), p_gray=0.0, jit_strength=0.7), "c_" + short)   # a candidate: its own random view
        n += 1
    for name, seed, scale, k, gray, blur in HERO:
        save(view(base("beagle"), seed, scale=scale, jit_strength=k, p_gray=0.0, p_blur=0.0, force_gray=gray, blur_radius=blur), name)
    # a random-noise image, as in the paper's noise test (pixels drawn from a standard normal distribution)
    rng = np.random.RandomState(0)
    z = rng.randn(224, 224, 3)
    save(Image.fromarray(np.clip(128 + 64 * z, 0, 255).astype(np.uint8)).resize((SIZE, SIZE), Image.NEAREST), "noise")
    print("wrote", len(glob.glob(os.path.join(OUT, "*.jpg"))), "pictures to", OUT)


if __name__ == "__main__":
    main()

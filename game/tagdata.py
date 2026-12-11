"""Block F: a planted shared tag.  A class-independent code of `bits` bits is written into a corner of every image AFTER the augmentation, so that

  * shared (default): both views of an image carry the SAME code, whatever the augmentation does to the picture: exactly `bits` bits of information
    are shared across the two views, independent of the class and of everything else in the picture (a controlled, perfectly shareable nuisance);
  * unshared (placebo): the two views carry INDEPENDENT codes: the same pixels are changed, but the code carries no information about which
    image it is (the Receiver's candidates carry random codes too).

The code of an image is a deterministic function of (seed, split, index), never of the label or the pixels.  Bit j is a 2 x 2 block of the
normalised value +2 (1) or -2 (0) in all three channels, in rows 0-1 and columns 2j, 2j+1 (at most 16 columns, 3% of the pixels for 8 bits).

The setting is module-level state (set_tag) read by cifar_data.get_ssl_dataset and get_eval_datasets, so that train_game.py, readouts.py,
attributes.py and tag_analysis.py build their data sets identically; the checkpoint's args carry tag_bits, tag_seed, tag_shared.  No torchvision
here: this file is testable without it.
"""
import torch

STATE = {"bits": 0, "seed": 0, "shared": True}
LEVEL = 2.0


def set_tag(bits=0, seed=0, shared=True):
    STATE.update(bits=int(bits), seed=int(seed), shared=bool(shared))


def active():
    return STATE["bits"] > 0


def tag_values(n, split, which=0):
    """the codes (integers in [0, 2**bits)) of the n images of split 0 (train) or 1 (test); which = 0 is the code of the first view and of the
    clean image, which = 1 the independent code of the second view (used only when the tag is not shared)."""
    g = torch.Generator().manual_seed(1000003 * STATE["seed"] + 101 * split + 7919 * which + 12345)
    return torch.randint(0, 2 ** STATE["bits"], (n,), generator=g)


def plant(x, tag, bits):
    """a copy of the normalised image x (3, H, W) with the code `tag` written into its top-left corner."""
    x = x.clone()
    for j in range(bits):
        x[:, 0:2, 2 * j:2 * j + 2] = LEVEL if (int(tag) >> j) & 1 else -LEVEL
    return x


def read(x, bits):
    """the code planted in x."""
    return sum(int(x[:, 0, 2 * j].mean() > 0) << j for j in range(bits))


class Tagged(torch.utils.data.Dataset):
    """a data set whose items get the planted code: ((view1, view2), y) when pair, (image, y) otherwise."""

    def __init__(self, base, split, pair):
        self.base, self.pair = base, pair
        self.bits, self.shared = STATE["bits"], STATE["shared"]
        self.t1 = tag_values(len(base), split, 0)
        self.t2 = self.t1 if self.shared else tag_values(len(base), split, 1)

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        item, y = self.base[i]
        if self.pair:
            a, b = item
            return (plant(a, self.t1[i], self.bits), plant(b, self.t2[i], self.bits)), y
        return plant(item, self.t1[i], self.bits), y


def wrap(base, split, pair):
    """`base` itself when no tag is set (the default, so nothing changes for any earlier run), else the tagged version."""
    return Tagged(base, split, pair) if active() else base

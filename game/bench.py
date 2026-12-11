"""Where does an epoch go?   python bench.py        (exactly one visible GPU; takes about two minutes)

(a) the data loader alone, for a few worker counts;
(b) a training step on synthetic images: float32 (TF32 convolutions) against --fast (bf16 + channels_last).
If (a) is slower than (b) the GPU waits for the loader and a faster GPU path buys nothing.
"""
import time

import torch
from torch.utils.data import DataLoader

from game import Game, MP1_DATA, require_one_gpu

import data                                    # Mini-Project 1 (game.py puts it on the path)


def loader_rate(workers, steps=80, batch=128):
    ds = data.get_ssl_dataset(MP1_DATA, train=True)
    loader = DataLoader(ds, batch_size=batch, shuffle=True, num_workers=workers, drop_last=True)
    it = iter(loader)
    for _ in range(10):                                   # let the workers start
        next(it)
    t0 = time.time()
    for _ in range(steps):
        next(it)
    return steps / (time.time() - t0)


def step_rate(fast, steps=60, batch=128):
    torch.manual_seed(0)
    model = Game("discrete", vocab=2048, emit="argmax", balance=0.01).cuda()
    model.set_fast(fast)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    x1, x2 = torch.randn(batch, 3, 32, 32, device="cuda"), torch.randn(batch, 3, 32, 32, device="cuda")
    for i in range(10 + steps):
        if i == 10:
            torch.cuda.synchronize()
            t0 = time.time()
        loss, _ = model(x1, x2)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    torch.cuda.synchronize()
    return steps / (time.time() - t0)


if __name__ == "__main__":
    require_one_gpu("cuda")
    torch.backends.cudnn.benchmark = True
    print("an epoch is 390 steps; steps/s -> seconds per epoch")
    for w in (4, 8, 16):
        r = loader_rate(w)
        print("loader alone, %2d workers : %6.1f steps/s  -> %5.1f s/epoch" % (w, r, 390 / r))
    for fast in (False, True):
        r = step_rate(fast)
        print("GPU step, %-22s: %6.1f steps/s  -> %5.1f s/epoch" % ("bf16 + channels_last" if fast else "float32 (TF32)", r, 390 / r))

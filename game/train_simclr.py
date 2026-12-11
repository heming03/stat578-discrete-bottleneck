"""SimCLR in the pipeline of the referential game: the same CIFAR ResNet-18, augmentation, optimiser, schedule and readouts.

    python train_simclr.py --out runs/simclr_T0.5_s0                        # the usual continuous projection
    python train_simclr.py --temperature 0.1 --out runs/simclr_T0.1_s0     # the game's score temperature
    python train_simclr.py --bits 32 --quant sigmoid --out runs/simclrb32sig_s0   # the 128-d projection replaced by 32 bits

With --bits k the projector outputs k numbers and BOTH views are cut to their k signs before the loss (cosine on {-1, +1}^k):
  sign     the backward pass is the identity   (the textbook straight-through quantiser)
  sigmoid  the backward pass is the derivative of tanh(z/2), the softmax Jacobian of a two-way symbol
  clip     the identity inside |z| <= 1, zero outside
These are the three backward passes of the game's bit messages (game.py), so the same question is asked of SimCLR itself:
how many bits does a contrastive objective need, and does the gradient estimator matter there too?

What gets written to --out: args.json, metrics.csv (loss per epoch), last.pt (resume), and game.pt, a checkpoint in the layout
of train_game.py (a continuous Game whose two backbones are copies of the SimCLR encoder) so that readouts.py and attributes.py
read it unchanged.  The Sender and the Receiver readouts of such a run are therefore identical.
"""
import argparse
import csv
import json
import math
import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from game import Game, MP1_DATA, require_one_gpu, set_seed

import cifar_data
from device import pick_device
from methods import nt_xent                    # Mini-Project 1
from models import Projector, cifar_encoder

CSV_HEADER = ["epoch", "loss", "lr", "sec"]


def lr_scale(epoch, epochs, warmup):
    if epoch < warmup:
        return (epoch + 1) / warmup
    return 0.5 * (1.0 + math.cos(math.pi * (epoch - warmup) / max(1, epochs - warmup)))


class SimCLRBits(nn.Module):
    """SimCLR with an optional k-bit projection (bits = 0: the usual continuous projection of dimension proj_dim).

    The ladder from SimCLR to the referential game (block L, one factor at a time):
      separate  two encoders (and two heads), one per view, instead of one shared encoder: no weight sharing, the coordination
                between the views is no longer wired into the network
      head      "mlp": the projector of Mini-Project 1 (hidden layer and batch norm); "linear": one linear layer, as the game's heads
      loss      "ntxent": the symmetric NT-Xent over both views (2N - 2 negatives); "onesided": the game's loss, the cross-entropy of
                view 1 (the Sender) over the N view-2 candidates only (N - 1 negatives)
    With separate, linear heads and the one-sided loss at temperature 0.1 this IS the continuous game (game.py), which the tests and the
    ladder's last continuous rung compare with."""

    def __init__(self, proj_dim=128, temperature=0.5, bits=0, quant="sign", separate=False, head="mlp", loss="ntxent"):
        super().__init__()
        assert quant in ("sign", "sigmoid", "clip") and head in ("mlp", "linear") and loss in ("ntxent", "onesided")
        out = bits if bits else proj_dim
        self.encoder, feat = cifar_encoder()
        self.projector = Projector(feat, 512, out) if head == "mlp" else nn.Linear(feat, out)
        self.separate = separate
        if separate:
            self.encoder2, _ = cifar_encoder()
            self.projector2 = Projector(feat, 512, out) if head == "mlp" else nn.Linear(feat, out)
        self.temperature, self.bits, self.quant, self.fast, self.loss_kind = temperature, bits, quant, False, loss

    def quantise(self, z):
        if not self.bits:
            return z
        hard = (z >= 0).to(z.dtype) * 2 - 1
        soft = {"sign": z, "sigmoid": torch.tanh(z / 2), "clip": z.clamp(-1.0, 1.0)}[self.quant]
        return hard + (soft - soft.detach())              # forward: exactly the bits; backward: the chosen estimator

    def set_fast(self, on=True):
        self.fast = on
        fmt = torch.channels_last if on else torch.contiguous_format
        self.encoder.to(memory_format=fmt)
        if self.separate:
            self.encoder2.to(memory_format=fmt)

    def embed(self, x, view=0):
        enc, proj = (self.encoder2, self.projector2) if (self.separate and view == 1) else (self.encoder, self.projector)
        if self.fast:
            x = x.contiguous(memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.fast):
            h = enc(x)
        return self.quantise(proj(h.float()))

    def forward(self, x1, x2):
        z1, z2 = self.embed(x1, 0), self.embed(x2, 1)
        if self.loss_kind == "ntxent":
            return nt_xent(z1, z2, self.temperature)
        scores = F.normalize(z1, dim=-1) @ F.normalize(z2, dim=-1).T / self.temperature      # the game: Sender message i against candidate j
        return F.cross_entropy(scores, torch.arange(scores.size(0), device=scores.device))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--temperature", type=float, default=0.5, help="NT-Xent temperature")
    p.add_argument("--proj_dim", type=int, default=128)
    p.add_argument("--bits", type=int, default=0, help="0: continuous projection; k > 0: the projection cut to k bits")
    p.add_argument("--quant", choices=["sign", "sigmoid", "clip"], default="sign", help="backward pass of the bits")
    p.add_argument("--separate", type=int, choices=[0, 1], default=0, help="1: one encoder (and head) per view, no weight sharing (block L)")
    p.add_argument("--head", choices=["mlp", "linear"], default="mlp", help="projection head: the Mini-Project 1 MLP or one linear layer (block L)")
    p.add_argument("--loss", choices=["ntxent", "onesided"], default="ntxent", help="symmetric NT-Xent, or the game's one-sided loss (block L)")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=1e-2)
    p.add_argument("--ckpt_every", type=int, default=10)
    p.add_argument("--out", default="runs/simclr")
    p.add_argument("--data", default=MP1_DATA)
    p.add_argument("--dataset", choices=["cifar10", "cifar100"], default="cifar10")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--aug", type=cifar_data.check_aug, default="full")
    p.add_argument("--fast", action="store_true", help="bf16 autocast + channels_last for the backbone")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--device", default=None)
    args = p.parse_args()

    os.makedirs(args.out, exist_ok=True)
    set_seed(args.seed)
    device = pick_device(args.device)
    require_one_gpu(device)
    if device == "cuda":
        torch.backends.cudnn.benchmark = True
    with open(os.path.join(args.out, "args.json"), "w") as f:
        json.dump(dict(vars(args), device=device), f, indent=2, sort_keys=True)

    model = SimCLRBits(args.proj_dim, args.temperature, args.bits, args.quant, bool(args.separate), args.head, args.loss).to(device)
    if args.fast:
        model.set_fast(True)
    ds = cifar_data.get_ssl_dataset(args.dataset, args.data, train=True, aug=args.aug)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=args.workers, drop_last=True,
                        pin_memory=(device == "cuda"), persistent_workers=args.workers > 0)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda e: lr_scale(e, args.epochs, args.warmup))

    last_path = os.path.join(args.out, "last.pt")
    start = 0
    if args.resume and os.path.exists(last_path):
        ck = torch.load(last_path, map_location=device)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        start = ck["epoch"] + 1
        print("resumed from epoch %d" % start)

    csv_path = os.path.join(args.out, "metrics.csv")
    rows = [CSV_HEADER]
    if start and os.path.exists(csv_path):
        with open(csv_path, newline="") as f:
            rows += [r for r in csv.reader(f) if r and r[0].isdigit() and int(r[0]) < start]
    with open(csv_path, "w", newline="") as log:
        writer = csv.writer(log)
        writer.writerows(rows)
        log.flush()
        for epoch in range(start, args.epochs):
            t0 = time.time()
            model.train()
            tot, nb = 0.0, 0
            for (x1, x2), _ in loader:
                loss = model(x1.to(device, non_blocking=True), x2.to(device, non_blocking=True))
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                tot += loss.item()
                nb += 1
            lr = sched.get_last_lr()[0]
            sched.step()
            sec = time.time() - t0
            writer.writerow([epoch, tot / nb, lr, round(sec, 1)])
            log.flush()
            print("epoch %3d  %5.1fs  loss=%.4f" % (epoch, sec, tot / nb), flush=True)
            if (epoch + 1) % args.ckpt_every == 0 or epoch + 1 == args.epochs:
                torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                            "epoch": epoch}, last_path)

    # A checkpoint in the layout of train_game.py: a continuous Game whose Sender and Receiver backbones are the encoder (with --separate: the Sender is the
    # first view's encoder and the Receiver the second's).
    cfg = {"mode": "continuous", "vocab": 4, "msg_dim": args.proj_dim, "tau": 5.0, "temperature": 0.1, "emit": "sample",
           "balance": 0.0, "balance_mode": "bias", "head": "linear", "quant": "none", "n_symbols": 1, "bit_embed": "none"}
    game = Game(cfg["mode"], cfg["vocab"], cfg["msg_dim"], cfg["tau"], cfg["temperature"])
    game.sender.load_state_dict(model.encoder.state_dict())
    game.receiver.load_state_dict((model.encoder2 if model.separate else model.encoder).state_dict())
    torch.save({"model": game.state_dict(), "cfg": cfg, "args": vars(args)}, os.path.join(args.out, "game.pt"))
    print("saved", os.path.join(args.out, "game.pt"))


if __name__ == "__main__":
    main()

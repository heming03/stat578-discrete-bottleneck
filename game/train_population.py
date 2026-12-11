"""Block C: a population of K Senders and K Receivers, paired at random at every step.

    python train_population.py --agents 3 --mode discrete --vocab 128 --emit argmax --tau 1 --balance 0.01 --balance_mode all --out runs/pop3_V128_s0

Each step draws a batch of two views per image and a pairing of the Senders with the Receivers (a random permutation; with --pairing derange a
permutation without fixed points, so that Sender k and Receiver k never meet during training and the pairs (k, k) are a held-out test of whether the
convention works with a partner it has never played with).  The loss is the real game loss of game.py for each pair (Game.loss run on a Pair that
borrows the Sender side of one Game and the Receiver side of another: the symbol embedding and the Receiver's head belong to the Receiver); the K losses
are averaged.  Every backbone is updated at every step, so each agent has the same number of updates as in a single pair, K times the compute.

What gets written to --out: args.json, metrics.csv, last.pt (resume), and agent<k>/game.pt for k = 0 .. K-1: the k-th Game (Sender k, Receiver k and their
heads) in the layout of train_game.py, so that readouts.py and attributes.py read each agent unchanged; population_eval.py compares the agents.
"""
import argparse
import csv
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from game import Game, MP1_DATA, require_one_gpu, set_seed          # first: it puts Mini-Project 1 on the path

import cifar_data
import tagdata
from device import pick_device

CSV_HEADER = ["epoch", "loss", "acc", "lr", "sec", "test_acc_diag", "test_acc_off"]


class Pair:
    """The Sender side of game `gs` with the Receiver side (symbol embedding, bit map, head) of game `gr`, so that the unchanged Game methods run on them."""

    RECEIVER = ("embed", "recv_head", "bit_net")

    def __init__(self, gs, gr):
        self.gs, self.gr = gs, gr

    def __getattr__(self, name):
        return getattr(self.gr if name in Pair.RECEIVER else self.gs, name)


for _name in ("_emit", "_factors", "_read_bits", "scores", "loss"):
    setattr(Pair, _name, getattr(Game, _name))


def derangement(k, g):
    """a random permutation of range(k) without a fixed point (k >= 2)."""
    while True:
        p = torch.randperm(k, generator=g).tolist()
        if all(p[i] != i for i in range(k)):
            return p


def lr_scale(epoch, epochs, warmup):
    if epoch < warmup:
        return (epoch + 1) / warmup
    return 0.5 * (1.0 + math.cos(math.pi * (epoch - warmup) / max(1, epochs - warmup)))


@torch.no_grad()
def accuracy_matrix(games, x, batch=128, seed=1234):
    """(K, K) game accuracy of Sender i with Receiver j on the clean test images (argmax words, 128 candidates), the same partitions for every pair."""
    for g in games:
        g.eval()
    K = len(games)
    starts = range(0, x.size(0), 1000)
    h_s = [torch.cat([g.sender(x[i:i + 1000]) for i in starts]).float() for g in games]
    h_r = [torch.cat([g.receiver(x[i:i + 1000]) for i in starts]).float() for g in games]
    gen = torch.Generator().manual_seed(seed)
    perms = [torch.randperm(x.size(0), generator=gen).to(x.device) for _ in range(3)]
    target = torch.arange(batch, device=x.device)
    out = torch.zeros(K, K)
    for i in range(K):
        gs = games[i]
        if gs.mode == "discrete":
            m = F.one_hot(gs._factors(gs.send_head(h_s[i])).argmax(-1), gs.vocab).float()
        for j in range(K):
            pair = Pair(gs, games[j])
            msg = pair.embed(m.reshape(m.size(0), -1)) if gs.mode == "discrete" else gs.send_head(h_s[i])
            msg = F.normalize(msg, dim=-1)
            z = F.normalize(games[j].recv_head(h_r[j]), dim=-1)
            hits = trials = 0
            for perm in perms:
                for s in range(0, x.size(0) - batch + 1, batch):
                    idx = perm[s:s + batch]
                    hits += ((msg[idx] @ z[idx].T).argmax(1) == target).sum().item()
                    trials += batch
            out[i, j] = hits / trials
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--agents", type=int, default=3, help="K Senders and K Receivers")
    p.add_argument("--pairing", choices=["random", "derange"], default="random")
    p.add_argument("--mode", choices=["discrete", "continuous"], default="discrete")
    p.add_argument("--vocab", type=int, default=128)
    p.add_argument("--msg_dim", type=int, default=128)
    p.add_argument("--tau", type=float, default=5.0)
    p.add_argument("--temperature", type=float, default=0.1)
    p.add_argument("--emit", choices=["sample", "argmax", "relaxed"], default="sample")
    p.add_argument("--balance", type=float, default=0.0)
    p.add_argument("--balance_mode", choices=["all", "bias"], default="bias")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=1e-2)
    p.add_argument("--aug", type=cifar_data.check_aug, default="full")
    p.add_argument("--eval_every", type=int, default=5)
    p.add_argument("--ckpt_every", type=int, default=10)
    p.add_argument("--out", default="runs/pop")
    p.add_argument("--data", default=MP1_DATA)
    p.add_argument("--dataset", choices=["cifar10", "cifar100"], default="cifar10")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--fast", action="store_true", help="bf16 autocast + channels_last for the backbones")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--device", default=None)
    args = p.parse_args()
    assert args.agents >= 2 and (args.pairing == "random" or args.agents >= 3), "a derangement needs at least 3 agents to leave a choice"

    os.makedirs(args.out, exist_ok=True)
    set_seed(args.seed)
    tagdata.set_tag(0)
    device = pick_device(args.device)
    require_one_gpu(device)
    if device == "cuda":
        torch.backends.cudnn.benchmark = True
    with open(os.path.join(args.out, "args.json"), "w") as f:
        json.dump(dict(vars(args), device=device), f, indent=2, sort_keys=True)
    K = args.agents
    games = nn.ModuleList([Game(args.mode, args.vocab, args.msg_dim, args.tau, args.temperature, args.emit, args.balance, args.balance_mode) for _ in range(K)]).to(device)
    if args.fast:
        for g in games:
            g.set_fast(True)
    ds = cifar_data.get_ssl_dataset(args.dataset, args.data, train=True, aug=args.aug)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=args.workers, drop_last=True, pin_memory=(device == "cuda"), persistent_workers=args.workers > 0)
    _, test = cifar_data.get_eval_datasets(args.dataset, args.data)
    xt = torch.cat([x for x, _ in DataLoader(test, batch_size=1000, shuffle=False, num_workers=2)]).to(device)
    opt = torch.optim.AdamW(games.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda e: lr_scale(e, args.epochs, args.warmup))
    last_path = os.path.join(args.out, "last.pt")
    start = 0
    if args.resume and os.path.exists(last_path):
        ck = torch.load(last_path, map_location=device)
        games.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        start = ck["epoch"] + 1
        print("resumed from epoch %d" % start)
    pair_gen = torch.Generator().manual_seed(args.seed + 99)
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
            games.train()
            tot, acc, nb = 0.0, 0.0, 0
            for (x1, x2), _ in loader:
                x1, x2 = x1.to(device, non_blocking=True), x2.to(device, non_blocking=True)
                if args.fast:
                    x1, x2 = (x.contiguous(memory_format=torch.channels_last) for x in (x1, x2))
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.fast):
                    h_s = [g.sender(x1) for g in games]
                    h_r = [g.receiver(x2) for g in games]
                perm = torch.randperm(K, generator=pair_gen).tolist() if args.pairing == "random" else derangement(K, pair_gen)
                loss, a = 0.0, 0.0
                for i in range(K):
                    l, ac = Game.loss(Pair(games[i], games[perm[i]]), h_s[i].float(), h_r[perm[i]].float())
                    loss, a = loss + l / K, a + ac / K
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                tot, acc, nb = tot + loss.item(), acc + float(a), nb + 1
            lr = sched.get_last_lr()[0]
            sched.step()
            ev = ["", ""]
            if (epoch + 1) % args.eval_every == 0 or epoch + 1 == args.epochs:
                M = accuracy_matrix(list(games), xt)
                diag = float(M.diag().mean())
                off = float((M.sum() - M.diag().sum()) / (K * K - K))
                ev = [diag, off]
            sec = time.time() - t0
            writer.writerow([epoch, tot / nb, acc / nb, lr, round(sec, 1)] + ev)
            log.flush()
            print("epoch %3d  %5.1fs  loss=%.4f  train_acc=%.3f%s" % (epoch, sec, tot / nb, acc / nb, ("  | test acc (k,k) %.3f  (k,j) %.3f" % (ev[0], ev[1])) if ev[0] != "" else ""), flush=True)
            if (epoch + 1) % args.ckpt_every == 0 or epoch + 1 == args.epochs:
                torch.save({"model": games.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "epoch": epoch}, last_path)
    cfg = {"mode": args.mode, "vocab": args.vocab, "msg_dim": args.msg_dim, "tau": args.tau, "temperature": args.temperature, "emit": args.emit, "balance": args.balance,
           "balance_mode": args.balance_mode, "head": "linear", "quant": "none", "n_symbols": 1, "bit_embed": "none", "views": "rgb"}
    for k, g in enumerate(games):
        os.makedirs(os.path.join(args.out, "agent%d" % k), exist_ok=True)
        torch.save({"model": g.state_dict(), "cfg": cfg, "args": dict(vars(args), seed=args.seed, agent=k)}, os.path.join(args.out, "agent%d" % k, "game.pt"))
    print("saved %d agents under %s" % (K, args.out))


if __name__ == "__main__":
    main()

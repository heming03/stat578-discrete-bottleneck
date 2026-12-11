"""Frozen-backbone readouts: what a backbone retains, and how accessible it is.

Examples
--------
python readouts.py --ckpt runs/V4_s0/game.pt                         # -> runs/V4_s0/readouts.json
python readouts.py --untrained --seed 0 --out runs/floor_s0/readouts.json   # the backbones at initialisation

Everything is read off the 512-d backbone features of CLEAN images (no augmentation), for both agents:
  linear     logistic regression; weight decay chosen on a 5k validation split of the training set
  mlp        one hidden layer (1024), early-stopped on the same validation split
  knn        k = 20 weighted vote on cosine similarity of mean-centred features (the DINO protocol)
  knn_std    the same on standardised features, to show how much the metric matters
  eff_rank   effective rank of the test features (as in Mini-Project 1)
  color_r2   linear R^2 of the image's mean RGB, a nuisance variable the symbol need not keep
and, for discrete games, what the symbols say about the class (a symbol -> class table fitted on the
training set; for a bit message of at most 16 bits, the code read as an integer).  nats = log C - test cross-entropy:
a variational lower bound on I(features; class).
"""
import argparse
import json
import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

import capacity
from game import Game, MP1_DATA, build_game, require_one_gpu, set_seed

import cifar_data
import tagdata
import data                                    # Mini-Project 1 (game.py puts it on the path)
from device import pick_device
from metrics import effective_rank

CLASSES = 10


def split(n, seed, n_val=5000):
    """Fixed train / validation split of the training set (indices)."""
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n, generator=g)
    return perm[n_val:], perm[:n_val]


def standardize(ref, *others):
    """Standardise with the statistics of `ref`; returns [ref, *others] transformed."""
    mu, sd = ref.mean(0), ref.std(0) + 1e-6
    return [(t - mu) / sd for t in (ref,) + others]


def report(logits, y, classes=CLASSES):
    ce = F.cross_entropy(logits, y).item()
    return {"acc": (logits.argmax(1) == y).float().mean().item(), "ce": ce, "nats": math.log(classes) - ce}


def fit_linear(xa, ya, xv, yv, classes=CLASSES, wds=(1e-5, 1e-4, 1e-3, 1e-2)):
    """Multinomial logistic regression by full-batch L-BFGS; weight decay picked by validation CE."""
    best = None
    for wd in wds:
        lin = nn.Linear(xa.size(1), classes).to(xa.device)
        opt = torch.optim.LBFGS(lin.parameters(), lr=1.0, max_iter=200, history_size=20,
                                line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            loss = F.cross_entropy(lin(xa), ya) + 0.5 * wd * lin.weight.pow(2).sum()
            loss.backward()
            return loss

        opt.step(closure)
        with torch.no_grad():
            val_ce = F.cross_entropy(lin(xv), yv).item()
        if best is None or val_ce < best[0]:
            best = (val_ce, wd, lin)
    return best[2], best[1]


def fit_mlp(xa, ya, xv, yv, classes=CLASSES, hidden=1024, epochs=40, wd=1e-2, seed=0):
    """One-hidden-layer probe trained with AdamW; the epoch with the best validation CE is kept."""
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(xa.size(1), hidden), nn.ReLU(), nn.Linear(hidden, classes)).to(xa.device)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=wd)
    best_ce, best_state = float("inf"), None
    for _ in range(epochs):
        net.train()
        perm = torch.randperm(xa.size(0), device=xa.device)
        for i in range(0, xa.size(0), 512):
            idx = perm[i:i + 512]
            loss = F.cross_entropy(net(xa[idx]), ya[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            ce = F.cross_entropy(net(xv), yv).item()
        if ce < best_ce:
            best_ce, best_state = ce, {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_state)
    return net.eval()


@torch.no_grad()
def knn_acc(xtr, ytr, xte, yte, k=20, temp=0.07, classes=CLASSES):
    """Weighted k-NN (votes exp(cos / temp)) on mean-centred, L2-normalised features."""
    mu = xtr.mean(0)
    a, b = F.normalize(xtr - mu, dim=1), F.normalize(xte - mu, dim=1)
    hits = 0
    for i in range(0, b.size(0), 500):
        w, idx = (b[i:i + 500] @ a.T).topk(k, dim=1)
        votes = torch.zeros(w.size(0), classes, device=xtr.device).scatter_add_(1, ytr[idx], (w / temp).exp())
        hits += (votes.argmax(1) == yte[i:i + 500]).sum().item()
    return hits / b.size(0)


@torch.no_grad()
def ridge_r2(xa, ya, xv, yv, xt, yt, lams=(0.1, 1.0, 10.0, 100.0, 1000.0)):
    """Ridge regression of a (n, q) target on standardised features; mean test R^2 over the q columns."""
    mu = ya.mean(0)
    eye = torch.eye(xa.size(1), device=xa.device)
    xtx, xty = xa.T @ xa, xa.T @ (ya - mu)
    best = None
    for lam in lams:
        beta = torch.linalg.solve(xtx + lam * eye, xty)
        mse = ((xv @ beta + mu - yv) ** 2).mean().item()
        if best is None or mse < best[0]:
            best = (mse, beta)
    pred = xt @ best[1] + mu
    r2 = 1.0 - ((pred - yt) ** 2).sum(0) / ((yt - yt.mean(0)) ** 2).sum(0)
    return r2.mean().item()


def readout_suite(xtr, ytr, xte, yte, rgb_tr, rgb_te, seed, classes=CLASSES):
    ia, iv = (t.to(xtr.device) for t in split(xtr.size(0), seed))
    xa, xv, xt = standardize(xtr[ia], xtr[iv], xte)
    ya, yv = ytr[ia], ytr[iv]
    lin, wd = fit_linear(xa, ya, xv, yv, classes)
    mlp = fit_mlp(xa, ya, xv, yv, classes)
    with torch.no_grad():
        res = {"linear": dict(report(lin(xt), yte, classes), wd=wd),
               "mlp": report(mlp(xt), yte, classes)}
    res["knn"] = knn_acc(xtr, ytr, xte, yte, classes=classes)
    str_, ste = standardize(xtr, xte)
    res["knn_std"] = knn_acc(str_, ytr, ste, yte, classes=classes)
    res["eff_rank"] = effective_rank(xte)[0]
    res["color_r2"] = ridge_r2(xa, rgb_tr[ia], xv, rgb_tr[iv], xt, rgb_te)
    return res


def symbol_readouts(sym_tr, y_tr, sym_te, y_te, vocab, classes=CLASSES, alpha=0.5):
    """What the symbols say about the class: a lookup table symbol -> class, fitted on the training set."""
    counts = torch.zeros(vocab, classes, device=sym_tr.device)
    counts.index_put_((sym_tr, y_tr), torch.ones(sym_tr.numel(), device=sym_tr.device), accumulate=True)
    maj = counts.argmax(1)
    p = (counts + alpha) / (counts.sum(1, keepdim=True) + classes * alpha)
    ce = -p[sym_te, y_te].log().mean().item()
    _, _, exp_h, used = capacity.usage(torch.bincount(sym_te, minlength=vocab).cpu().numpy())
    out = {"lookup_acc": (maj[sym_te] == y_te).float().mean().item(), "lookup_ce": ce,
           "nats": math.log(classes) - ce, "cap_nats": capacity.label_cap(vocab, classes),
           "exp_H": exp_h, "used": used}
    try:
        from sklearn.metrics import adjusted_mutual_info_score
        out["ami"] = float(adjusted_mutual_info_score(y_te.cpu().numpy(), sym_te.cpu().numpy()))
    except ImportError:
        pass
    return out


@torch.no_grad()
def extract(model, device, root, workers, dataset="cifar10"):
    """Backbone features (both agents), labels, mean RGB and symbols for the clean train and test sets."""
    model.eval()
    train_ds, test_ds = cifar_data.get_eval_datasets(dataset, root)
    mean = torch.tensor(data.CIFAR_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(data.CIFAR_STD, device=device).view(1, 3, 1, 1)
    out = {}
    for name, ds in (("train", train_ds), ("test", test_ds)):
        parts = {"sender": [], "receiver": [], "rgb": [], "y": [], "sym": []}
        for x, y in DataLoader(ds, batch_size=1000, shuffle=False, num_workers=workers):
            x = x.to(device)
            h_s = model.sender(x)
            parts["sender"].append(h_s)
            parts["receiver"].append(model.receiver(x))
            parts["rgb"].append((x * std + mean).mean(dim=(2, 3)))       # un-normalised mean R, G, B
            parts["y"].append(y.to(device))
            if model.mode == "discrete":
                if model.n_symbols == 1:
                    parts["sym"].append(model.symbols(h_s))
                elif model.vocab ** model.n_symbols <= 65536:                       # a short message: its joint code
                    parts["sym"].append(model.joint_codes(h_s))
            elif model.quant != "none" and model.msg_dim <= 16:                 # a short code is a symbol of 2^k
                bits = model.codes(h_s).long()
                parts["sym"].append((bits << torch.arange(model.msg_dim, device=device)).sum(1))
        out[name] = {k: torch.cat(v) for k, v in parts.items() if v}
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default=None, help="game.pt written by train_game.py")
    p.add_argument("--untrained", action="store_true", help="read out the backbones at initialisation instead")
    p.add_argument("--mode", choices=["discrete", "continuous"], default="discrete", help="(--untrained only)")
    p.add_argument("--vocab", type=int, default=4, help="(--untrained only)")
    p.add_argument("--views", choices=["rgb", "lumchroma", "lum"], default="rgb", help="(--untrained only) what the agents see (block X)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--data", default=MP1_DATA)
    p.add_argument("--dataset", choices=["cifar10", "cifar100"], default=None,
                   help="default: the checkpoint's data set, CIFAR-10 for --untrained")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--device", default=None, help="cuda | cpu")
    p.add_argument("--out", default=None, help="default: <ckpt dir>/readouts.json")
    args = p.parse_args()
    if bool(args.ckpt) == bool(args.untrained):
        raise SystemExit("give exactly one of --ckpt and --untrained")
    if args.untrained and not args.out:
        raise SystemExit("--untrained needs --out")

    device = pick_device(args.device)
    require_one_gpu(device)
    set_seed(args.seed)
    if args.untrained:
        model = Game(args.mode, args.vocab, views=args.views).to(device)       # same call as train_game.py: same initial backbones
        record = {"untrained": True, "mode": args.mode, "vocab": args.vocab, "seed": args.seed}
    else:
        ck = torch.load(args.ckpt, map_location=device)
        model = build_game(ck["cfg"]).to(device)
        model.load_state_dict(ck["model"])
        record = {"untrained": False, "ckpt": args.ckpt, "seed": ck["args"]["seed"], **ck["cfg"]}
        args.seed = ck["args"]["seed"]
        tagdata.set_tag(ck["args"].get("tag_bits", 0), ck["args"].get("tag_seed", 0), bool(ck["args"].get("tag_shared", 1)))
    dataset = args.dataset or ("cifar10" if args.untrained else ck["args"].get("dataset", "cifar10"))
    classes = cifar_data.num_classes(dataset)
    record.update(dataset=dataset, classes=classes)
    feats = extract(model, device, args.data, args.workers, dataset)
    tr, te = feats["train"], feats["test"]

    for who in ("sender", "receiver"):
        record[who] = readout_suite(tr[who], tr["y"], te[who], te["y"], tr["rgb"], te["rgb"], args.seed, classes)
        r = record[who]
        print("%-8s linear %.2f%%  mlp %.2f%%  knn %.2f%%  knn_std %.2f%%  | erank %.1f  color_r2 %.3f"
              "  | nats: linear %.3f  mlp %.3f" % (who, 100 * r["linear"]["acc"], 100 * r["mlp"]["acc"],
                                                   100 * r["knn"], 100 * r["knn_std"], r["eff_rank"],
                                                   r["color_r2"], r["linear"]["nats"], r["mlp"]["nats"]),
              flush=True)
    if "sym" in tr and not args.untrained:
        vocab = model.vocab ** model.n_symbols if model.mode == "discrete" else 2 ** model.msg_dim
        record["symbol"] = symbol_readouts(tr["sym"], tr["y"], te["sym"], te["y"], vocab, classes)
        s = record["symbol"]
        print("symbol   lookup acc %.2f%%  nats %.3f (cap %.3f)  exp_H %.1f  used %d%s"
              % (100 * s["lookup_acc"], s["nats"], s["cap_nats"], s["exp_H"], s["used"],
                 "  ami %.3f" % s["ami"] if "ami" in s else ""))

    out = args.out or os.path.join(os.path.dirname(args.ckpt), "readouts.json")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w") as f:
        json.dump(record, f, indent=2, sort_keys=True)
    print("wrote", out)


if __name__ == "__main__":
    main()

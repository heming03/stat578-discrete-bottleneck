"""What a frozen backbone retains besides the class label, and how reachable it is.  (The extra readouts of the final report.)

    python attributes.py --ckpt runs/V128_s0/game.pt                          # -> runs/V128_s0/attributes.json
    python attributes.py --untrained --seed 0 --out runs/floor_s0/attributes.json

For BOTH backbones (Sender, Receiver), all read off the 512-d features of clean or transformed images, linear probes only:
  tasks     six controlled transformations with known labels (attr_lib.py): rot4, perm6, bright3, flip2, zoom3, quad4.
            Accuracy of a linear probe that must say which transformation was applied.  Chance is 1/k.  A backbone that is
            invariant to a transformation (as the training augmentation asks for flip, zoom, colour) should sit near chance.
  reid      instance re-identification on 5,000 test images: are the features of one random augmented view the nearest
            neighbour (top-1, top-5) of the features of another augmented view of the same image, among all 5,000?
  align, uniform   alignment and uniformity of the same pairs (Wang & Isola 2020), on centred, normalised features.
  c100      linear probe on CIFAR-100 (100 classes) fitted on the frozen features: does what the backbone kept transfer?
  label_eff linear probe and k-NN on CIFAR-10 fitted from only n = 10, 50, 250 labelled images per class (5 random draws):
            how much labelled data a reader needs.
  nc1       class-variability collapse tr(S_W S_B^+)/C of the CIFAR-10 test features (0 = every class a point).
  robust    accuracy of the CLEAN-fitted linear probe on shifted test images (gray, noise, blur, brightness, contrast, perm, pixelate).
For the game checkpoints only (not the SimCLR ones, whose heads are untrained):
  channel   InfoNCE-certified information of the message about the Receiver's OTHER augmented view, log2 N - CE, in bits, with
            N = 5000 (all candidates) and N = 128 (the training size); "test" = the message the Sender sends at test time (hard
            symbol, bits), "train" = the message of the training pass (for the relaxed channel the soft, noisy Gumbel vector).
            The difference between the two is the size of the leak, in the same bits.
  words     reliability of the Sender's word under augmentation (Cohen's kappa and agreement between its words for two views), and
            the information the word carries about the class and about nine pixel attributes (excess plug-in MI, in bits).
It also writes <out>_feats.pt: the features, words and labels of the first 5,000 clean test images, for comparisons between runs.
Everything uses fixed seeds (PROBE_SEED), so every checkpoint answers the same questions about the same images.
"""
import argparse
import json
import math
import os

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

import attr_lib as A
from game import Game, MP1_DATA, build_game, require_one_gpu, set_seed    # first: it puts Mini-Project 1 on the path

import cifar_data
import tagdata
import data                                    # Mini-Project 1
import readouts as R
from device import pick_device

N_TRAIN_ATTR = 10000        # training images behind each transformation probe (the first 10,000 of the training set)
N_INSTANCE = 5000           # test images for re-identification, alignment and uniformity
LABEL_EFF = (10, 50, 250)   # labelled images per class
LABEL_EFF_DRAWS = 5
LABEL_EFF_WD = 1e-1         # fixed weight decay on standardised features (no validation data exists with 10 labels per class)
PROBE_SEED = 1234


def load_clean(dataset, root, train, n=None):
    """Normalised clean images (n, 3, 32, 32) and labels of a CIFAR split."""
    tr, te = cifar_data.get_eval_datasets(dataset, root)
    ds = tr if train else te
    if n is not None:
        ds = Subset(ds, range(n))
    xs, ys = zip(*DataLoader(ds, batch_size=1000, shuffle=False, num_workers=2))
    return torch.cat(xs), torch.cat(ys)


@torch.no_grad()
def encode(net, x, device, bs=1000):
    net.eval()
    return torch.cat([net(x[i:i + bs].to(device)) for i in range(0, x.size(0), bs)]).float()


def linear_acc(f_tr, y_tr, f_te, y_te, classes, seed, n_val=2000):
    """Linear probe on standardised features; weight decay picked on a validation part of the training features."""
    ia, iv = (t.to(f_tr.device) for t in R.split(f_tr.size(0), seed, n_val=n_val))
    xa, xv, xt = R.standardize(f_tr[ia], f_tr[iv], f_te)
    lin, _ = R.fit_linear(xa, y_tr[ia], xv, y_tr[iv], classes)
    with torch.no_grad():
        return (lin(xt).argmax(1) == y_te).float().mean().item()


def transformation_tasks(net, device, pix_tr, pix_te, mean, std):
    """Linear-probe accuracy for each controlled transformation (attr_lib.TASKS)."""
    out = {}
    for task, k in A.TASKS.items():
        g = torch.Generator().manual_seed(PROBE_SEED)
        y_tr, y_te = A.balanced_labels(pix_tr.size(0), k, g), A.balanced_labels(pix_te.size(0), k, g)
        x_tr = (A.apply_task(task, pix_tr, y_tr) - mean) / std
        x_te = (A.apply_task(task, pix_te, y_te) - mean) / std
        f_tr, f_te = encode(net, x_tr, device), encode(net, x_te, device)
        out[task] = linear_acc(f_tr, y_tr.to(device), f_te, y_te.to(device), k, PROBE_SEED)
    return out


def label_efficiency(f_tr, y_tr, f_te, y_te, classes=10):
    """Linear probe and k-NN from n labelled images per class, mean over LABEL_EFF_DRAWS random draws."""
    xs_tr, xs_te = R.standardize(f_tr, f_te)
    out = {}
    for n in LABEL_EFF:
        lin_accs, knn_accs = [], []
        for draw in range(LABEL_EFF_DRAWS):
            idx = A.subsample_per_class(y_tr, n, classes, PROBE_SEED + draw).to(f_tr.device)
            lin, _ = R.fit_linear(xs_tr[idx], y_tr[idx], xs_tr[idx], y_tr[idx], classes, wds=(LABEL_EFF_WD,))
            with torch.no_grad():
                lin_accs.append((lin(xs_te).argmax(1) == y_te).float().mean().item())
            knn_accs.append(R.knn_acc(f_tr[idx], y_tr[idx], f_te, y_te, k=min(10, n), classes=classes))
        out[str(n)] = {"linear": sum(lin_accs) / len(lin_accs), "knn": sum(knn_accs) / len(knn_accs)}
    return out


def corruption_robustness(net, device, f_tr, y_tr, f_te, y_te, pix_te, mean, std, classes=10):
    """Accuracy of a linear probe fitted on CLEAN training features, on clean and on shifted test images."""
    ia, iv = (t.to(f_tr.device) for t in R.split(f_tr.size(0), PROBE_SEED, n_val=5000))
    mu, sd = f_tr[ia].mean(0), f_tr[ia].std(0) + 1e-6
    lin, _ = R.fit_linear((f_tr[ia] - mu) / sd, y_tr[ia], (f_tr[iv] - mu) / sd, y_tr[iv], classes)

    def acc(f):
        with torch.no_grad():
            return (lin((f - mu) / sd).argmax(1) == y_te).float().mean().item()

    out = {"clean": acc(f_te)}
    for c in A.CORRUPTIONS:
        out[c] = acc(encode(net, (A.corrupt(c, pix_te, seed=PROBE_SEED) - mean) / std, device))
    return out


@torch.no_grad()
def channel_information(model, device, views):
    """InfoNCE lower bound (in bits) on the information the message carries about the Receiver's OTHER augmented view, for the
    Receiver this game was trained with (a critic-dependent lower bound, not the mutual information).  views[0] goes to the Sender and
    views[1] to the Receiver (two independent augmentations of the same test images).  Candidates: all n images (N = n) and disjoint
    random groups of 128 (the training size).  "test" = the message the Sender sends at test time (argmax symbol, signs of the bits);
    "train" = the message of the training pass (for the relaxed channel the soft, noisy Gumbel vector, so it also differs in noise and
    in the Receiver's mismatch, not only in information).  The interval is a percentile bootstrap over the query images."""
    model.eval()
    h_s, h_r = encode(model.sender, views[0], device), encode(model.receiver, views[1], device)
    n = h_s.size(0)
    target = torch.arange(n, device=device)
    g = torch.Generator().manual_seed(PROBE_SEED)
    idx = torch.randperm(n, generator=g).to(device)[: (n // 128) * 128].view(-1, 128)
    t128 = torch.arange(128, device=device).repeat(idx.size(0))
    out = {}
    for tag, sample in (("test", False), ("train", True)):
        torch.manual_seed(PROBE_SEED)                                # the same Gumbel noise for every checkpoint
        scores = model.scores(model.message(h_s, sample=sample), h_r)         # (n, n): row i = message of image i vs every candidate
        sub = A.group_scores(scores, idx)
        per, per128 = A.infonce_bits(scores, target), A.infonce_bits(sub, t128)
        m, lo, hi = A.bootstrap_mean_ci(per)
        m128, lo128, hi128 = A.bootstrap_mean_ci(per128)
        out[tag] = {"bits_all": m, "bits_all_lo": lo, "bits_all_hi": hi, "acc_all": (scores.argmax(1) == target).float().mean().item(),
                    "bits_128": m128, "bits_128_lo": lo128, "bits_128_hi": hi128, "acc_128": (sub.argmax(1) == t128).float().mean().item()}
    return out


@torch.no_grad()
def word_reliability(model, f1, f2):
    """How often the Sender gives the same word to two augmented views of an image: Cohen's kappa and the raw agreement (for k bits:
    the mean over the bits and the share of images whose whole code is equal)."""
    out = {}
    if model.mode == "discrete" and model.n_symbols == 1:
        w1, w2 = model.symbols(f1).cpu(), model.symbols(f2).cpu()
        out["kappa"], out["agree"] = A.kappa(w1, w2, model.vocab)
        if model.vocab <= 4096:
            out["ari_views"] = A.ari(w1, w2, model.vocab, model.vocab)
    elif model.mode == "continuous" and model.quant != "none":
        c1, c2 = model.codes(f1).cpu(), model.codes(f2).cpu()
        out["agree"] = (c1 == c2).float().mean().item()
        out["full_agree"] = (c1 == c2).all(1).float().mean().item()
        out["kappa"] = sum(A.kappa(c1[:, j].long(), c2[:, j].long(), 2)[0] for j in range(c1.size(1))) / c1.size(1)
    return out


def word_information(model, sym_te, pix_te, y_te):
    """What the Sender's word says about the class and about nine pixel attributes on the CLEAN test images (excess plug-in mutual
    information in bits, after subtracting the value for shuffled attributes), and the entropy of the words."""
    if sym_te is None:
        return None
    n_word = model.vocab ** model.n_symbols if model.mode == "discrete" else 2 ** model.msg_dim
    w = sym_te.cpu()
    attrs = {"class": (y_te.cpu(), 10), **A.pixel_attributes(pix_te)}
    out = {k: A.excess_mi_bits(w, lab, n_word, nb) for k, (lab, nb) in attrs.items()}
    counts = torch.bincount(w).double()
    p = counts[counts > 0] / counts.sum()
    out["H_word"] = float(-(p * torch.log2(p)).sum())
    return out


def two_views(aug, root, workers):
    """Two independent augmented views (the training pipeline `aug`) of the first N_INSTANCE test images; fixed seed."""
    ds = cifar_data.get_ssl_dataset("cifar10", root, train=False, aug=aug)
    torch.manual_seed(PROBE_SEED)
    pairs = [(a, b) for (a, b), _ in DataLoader(Subset(ds, range(N_INSTANCE)), batch_size=500, shuffle=False, num_workers=workers)]
    return [torch.cat(v) for v in zip(*pairs)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default=None, help="game.pt written by train_game.py (or train_simclr.py)")
    p.add_argument("--untrained", action="store_true", help="read out the backbones at initialisation instead")
    p.add_argument("--mode", choices=["discrete", "continuous"], default="discrete", help="(--untrained only)")
    p.add_argument("--vocab", type=int, default=4, help="(--untrained only)")
    p.add_argument("--views", choices=["rgb", "lumchroma", "lum"], default="rgb", help="(--untrained only) what the agents see (block X)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--data", default=MP1_DATA)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--device", default=None, help="cuda | cpu")
    p.add_argument("--core", action="store_true", help="only what the channel-by-augmentation experiment needs: skip CIFAR-100, label "
                   "efficiency and the corruption probes")
    p.add_argument("--eval_aug", choices=["both", "full", "crop", "color", "all"], default="both",
                   help="augmentation of the two views behind the channel information, word reliability, re-identification")
    p.add_argument("--skip_c100", action="store_true", help="skip the CIFAR-100 probe (when its files are missing)")
    p.add_argument("--out", default=None, help="default: <ckpt dir>/attributes.json")
    args = p.parse_args()
    if bool(args.ckpt) == bool(args.untrained):
        raise SystemExit("give exactly one of --ckpt and --untrained")
    if args.untrained and not args.out:
        raise SystemExit("--untrained needs --out")

    device = pick_device(args.device)
    require_one_gpu(device)
    set_seed(args.seed)
    is_game = False
    if args.untrained:
        model = Game(args.mode, args.vocab, views=args.views).to(device)       # same call as readouts.py: same initial backbones
        record = {"untrained": True, "seed": args.seed, "train_aug": None}
    else:
        ck = torch.load(args.ckpt, map_location=device)
        model = build_game(ck["cfg"]).to(device)
        model.load_state_dict(ck["model"])
        record = {"untrained": False, "ckpt": args.ckpt, "seed": ck["args"]["seed"], "train_aug": ck["args"].get("aug", "full")}
        args.seed = ck["args"]["seed"]
        tagdata.set_tag(ck["args"].get("tag_bits", 0), ck["args"].get("tag_seed", 0), bool(ck["args"].get("tag_shared", 1)))
        is_game = "proj_dim" not in ck["args"]              # the SimCLR checkpoints of train_simclr.py carry untrained heads
    model.eval()
    mean = torch.tensor(data.CIFAR_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(data.CIFAR_STD).view(1, 3, 1, 1)
    policies = {"both": ("full", "crop"), "all": ("full", "crop", "color")}.get(args.eval_aug, (args.eval_aug,))
    record["protocol"] = {"version": 2, "log_base": 2, "n_instance": N_INSTANCE, "eval_views": list(policies), "probe_seed": PROBE_SEED,
                          "nce_candidates": [N_INSTANCE, 128], "bootstrap": 200, "core": args.core, "workers": args.workers,
                          "message_tests": "test = argmax symbol / sign bits; train = the training-pass message"}

    # images: transformation probes (pixels in [0, 1]), augmented views, clean CIFAR-10, CIFAR-100
    x_tr, _ = load_clean("cifar10", args.data, True, N_TRAIN_ATTR)
    x_te, _ = load_clean("cifar10", args.data, False)
    pix_tr, pix_te = x_tr * std + mean, x_te * std + mean
    views = {pol: two_views(pol, args.data, args.workers) for pol in policies}
    clean = R.extract(model, device, args.data, args.workers, "cifar10")
    c100 = None
    if not (args.core or args.skip_c100):
        try:
            c100 = (load_clean("cifar100", args.data, True), load_clean("cifar100", args.data, False))
        except Exception as e:                                # the data set is not on this machine
            print("CIFAR-100 unavailable (%s: %s); skipping its probe" % (type(e).__name__, e))

    out = args.out or os.path.join(os.path.dirname(args.ckpt), "attributes.json")
    tr, te = clean["train"], clean["test"]
    if is_game:
        record["channel"], record["words"] = {}, {}
        for pol in policies:
            record["channel"][pol] = channel_information(model, device, views[pol])
            f1, f2 = encode(model.sender, views[pol][0], device), encode(model.sender, views[pol][1], device)
            record["words"][pol] = word_reliability(model, f1, f2)
            c = record["channel"][pol]
            print("channel[%s views]  bound at N=%d: test %.2f [%.2f, %.2f] bits (acc %.3f)  train %.2f (acc %.3f) | N=128: test %.2f train %.2f | "
                  "words %s" % (pol, views[pol][0].size(0), c["test"]["bits_all"], c["test"]["bits_all_lo"], c["test"]["bits_all_hi"],
                                c["test"]["acc_all"], c["train"]["bits_all"], c["train"]["acc_all"], c["test"]["bits_128"],
                                c["train"]["bits_128"], " ".join("%s %.3f" % kv for kv in record["words"][pol].items())), flush=True)
        record["word_info"] = word_information(model, te.get("sym"), pix_te, te["y"])

    for who in ("sender", "receiver"):
        net = getattr(model, who)
        res = {"tasks": transformation_tasks(net, device, pix_tr, pix_te, mean, std), "reid": {}, "align": {}, "uniform": {}}
        for pol in policies:
            fa, fb = encode(net, views[pol][0], device), encode(net, views[pol][1], device)
            rr = A.reid(fa, fb)
            res["reid"][pol] = {"top1": rr[1], "top5": rr[5]}
            res["align"][pol], res["uniform"][pol] = A.alignment_uniformity(fa, fb)
        res["nc1"] = A.nc1(te[who], te["y"], 10)
        if not args.core:
            res["robust"] = corruption_robustness(net, device, tr[who], tr["y"], te[who], te["y"], pix_te, mean, std)
            res["label_eff"] = label_efficiency(tr[who], tr["y"], te[who], te["y"])
        if c100 is not None:
            (xc_tr, yc_tr), (xc_te, yc_te) = c100
            res["c100"] = linear_acc(encode(net, xc_tr, device), yc_tr.to(device), encode(net, xc_te, device), yc_te.to(device),
                                     100, PROBE_SEED, n_val=5000)
        record[who] = res
        t = res["tasks"]
        pol0 = policies[0]
        print("%-8s rot4 %.3f perm6 %.3f bright3 %.3f flip2 %.3f zoom3 %.3f quad4 %.3f | reid[%s] %.3f/%.3f align %.3f unif %.3f | nc1 %.3f" % (
            who, t["rot4"], t["perm6"], t["bright3"], t["flip2"], t["zoom3"], t["quad4"], pol0, res["reid"][pol0]["top1"],
            res["reid"][pol0]["top5"], res["align"][pol0], res["uniform"][pol0], res["nc1"]), flush=True)

    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w") as f:
        json.dump(record, f, indent=2, sort_keys=True)
    feats = {"sender": te["sender"][:5000].half().cpu(), "receiver": te["receiver"][:5000].half().cpu(), "y": te["y"][:5000].cpu()}
    if te.get("sym") is not None:
        feats["sym"] = te["sym"][:5000].int().cpu()
    torch.save(feats, os.path.splitext(out)[0] + "_feats.pt")
    print("wrote", out)


if __name__ == "__main__":
    main()

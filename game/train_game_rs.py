"""train_game_bs.py with a parent state, a learning-rate restart and extra logs (pilot of the learning-rate restart under the strong balance weight, 2026-12-05; report/REPORT_NOTES.md):

    parent:        python train_game_rs.py <train_game.py options> --epochs 100 --parent_epoch 50 --stop_after_parent 1 --out runs/rs_parent_s0
    an arm:        python train_game_rs.py <the same options> --parent_load runs/rs_parent_s0/parent_e50.pt [--balance 0.01 --balance_to 0.3 --balance_switch 50] [--lr_restart_at 50] [--rs_log 1] --out runs/rs_arm_s0

--parent_epoch E writes, after epoch E - 1 has been trained and evaluated, parent_e<E>.pt: the model, the optimiser state (Adam moments and step counts), the random-number states, the symbols in use on the clean
test images and the arguments; --stop_after_parent 1 ends the run there.  --parent_load PATH starts a run from that state at epoch E (the continuation draws the data and the augmentations that the uninterrupted run
would have drawn: checked bit for bit on the CPU by tests_train_game_rs.py).  The learning rate of epoch e is lr * scale(e): the single warm-up + cosine of train_game.py (the same floating-point values as its
LambdaLR), or, from --lr_restart_at E2 on, a restart WITHOUT a new warm-up: scale(e) = 0.5 (1 + cos(pi (e - E2) / (epochs - E2))), i.e. back at the peak at epoch E2 and decaying to zero at the end.
The usage-balance weight can still change at an epoch (--balance_to, --balance_switch, as in train_game_bs.py).  --rs_log 1 writes rslog.csv (per epoch: the mean gradient norm of the Sender head's rows of the
symbols that were unused / used at the parent, the displacement of those rows, the mean normalised Adam step |m_hat| / (sqrt(v_hat) + eps) and sqrt(v_hat) of those rows; at the evaluations the clean-test InfoNCE bound
and the median over the unused symbols of log10 of the mean probability) and codes_e<epoch>.npy (the symbols of the 10,000 clean test images at every evaluation).  Without these options the run is the run of
train_game_bs.py (same weights bit for bit on the CPU).

Train the referential game on CIFAR-10; log game accuracy, symbol usage and backbone rank.

Examples
--------
python train_game.py --mode discrete --vocab 4 --out runs/V4_s0
python train_game.py --mode continuous --out runs/cont_s0
python train_game.py --mode discrete --vocab 128 --n_cand 32 --out runs/V128_N32_s0   # N decoupled from the batch
python train_game.py --mode continuous --msg_dim 9 --quant sign --out runs/quantk9_s0   # a 9-bit message

What gets written to --out
--------------------------
args.json     every hyper-parameter of this run (so a results folder is self-describing)
metrics.csv   one row per epoch; the test columns are filled on the epochs where we evaluate
last.pt       model + optimizer + random states (the schedule is a function of the epoch), every --ckpt_every epochs (`--resume` continues from here)
game.pt       the final model (both backbones and heads) and the config needed to rebuild it

Test-time game: clean images, symbol = argmax, candidate sets of N images drawn from the 10,000 test images
(three fixed random partitions).  Test columns of metrics.csv:
  test_acc          accuracy of the Receiver
  A_V               A(V, N): ceiling for ANY Sender/Receiver pair with V equally used symbols
  A_phat            A(p_hat, N) for THIS Sender's symbol frequencies p_hat: its own ceiling
  eta               test_acc / A_phat: how much of that ceiling the Receiver reaches
  exp_H             exp(entropy of the symbols): the effective vocabulary (--quant sign: of the distinct k-bit codes)
  used              number of distinct symbols used on the test set
  H_pol             mean entropy (nats) of the Sender's softmax over symbols: how noisy a sampled symbol is
                    (log V = every symbol equally likely, 0 = the symbol is a deterministic function of the image)
  rank_s, rank_r    effective rank of the Sender / Receiver backbone features (512-d)
"""
import argparse
import csv
import json
import math
import os
import random
import time

import numpy as np

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

import capacity
from game import Game, MP1_DATA, candidate_mask, require_one_gpu, set_seed

import cifar_data
from gradstats import GradLogger
import tagdata
import data                                    # Mini-Project 1 (game.py puts it on the path)
from device import pick_device
from metrics import effective_rank

CSV_HEADER = ["epoch", "loss", "train_acc", "lr", "sec",
              "test_acc", "A_V", "A_phat", "eta", "exp_H", "used", "H_pol", "rank_s", "rank_r"]


def lr_scale(epoch, epochs, warmup):
    """Linear warm-up, then cosine decay (stepped once per epoch)."""
    if epoch < warmup:
        return (epoch + 1) / warmup
    return 0.5 * (1.0 + math.cos(math.pi * (epoch - warmup) / max(1, epochs - warmup)))


def restart_scale(epoch, restart_at, epochs):
    """the schedule restarted at epoch `restart_at` without a new warm-up: the peak at that epoch, cosine to zero at the end"""
    return 0.5 * (1.0 + math.cos(math.pi * (epoch - restart_at) / max(1, epochs - restart_at)))


def lr_schedule(args):
    if args.lr_restart_at:
        assert 0 < args.lr_restart_at < args.epochs, "--lr_restart_at must lie inside the run"
        return lambda e: restart_scale(e, args.lr_restart_at, args.epochs) if e >= args.lr_restart_at else lr_scale(e, args.epochs, args.warmup)
    return lambda e: lr_scale(e, args.epochs, args.warmup)


def get_rng():
    return {"torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None, "numpy": np.random.get_state(), "python": random.getstate()}


def set_rng(st):
    if not st:
        return
    torch.set_rng_state(st["torch"].cpu())
    if st.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([x.cpu() for x in st["cuda"]])
    np.random.set_state(st["numpy"])
    random.setstate(st["python"])


@torch.no_grad()
def test_codes(model, x):
    """the symbols of the clean test images (evaluation mode, no autocast, as in evaluate)"""
    model.eval()
    h = torch.cat([model.sender(x[i:i + 1000]) for i in range(0, x.size(0), 1000)])
    codes = model.symbols(h)
    model.train()
    return codes


@torch.no_grad()
def extra_eval(model, x, args, used_mask, epoch_done):
    """clean-test InfoNCE bound (bits) on the trainer's three partitions, the median over the symbols unused at the parent of log10 of their mean probability, and the symbols themselves (codes_e<epoch>.npy)"""
    model.eval()
    starts = range(0, x.size(0), 1000)
    h_s = torch.cat([model.sender(x[i:i + 1000]) for i in starts])
    h_r = torch.cat([model.receiver(x[i:i + 1000]) for i in starts])
    msg = F.normalize(model.message(h_s, sample=False), dim=-1)
    z = F.normalize(model.recv_head(h_r), dim=-1)
    n = args.batch_size
    gen = torch.Generator().manual_seed(1234)
    target = torch.arange(n, device=x.device)
    ce, sets = 0.0, 0
    for _ in range(3):
        perm = torch.randperm(x.size(0), generator=gen).to(x.device)
        for i in range(0, x.size(0) - n + 1, n):
            idx = perm[i:i + n]
            ce += float(F.cross_entropy(msg[idx] @ z[idx].T / args.temperature, target))
            sets += 1
    logits = model.send_head(h_s).double()
    logp = logits - torch.logsumexp(logits, dim=1, keepdim=True)
    s = (torch.logsumexp(logp, dim=0) - math.log(logits.size(0))) / math.log(10.0)
    unused = ~used_mask.to(s.device) if used_mask is not None else torch.zeros_like(s, dtype=torch.bool)
    codes = model.symbols(h_s).cpu().numpy().astype(np.int16)
    np.save(os.path.join(args.out, "codes_e%d.npy" % epoch_done), codes)
    model.train()
    return {"nce_bits": math.log2(n) - ce / sets / math.log(2.0), "logp_unused_median": float(s[unused].median()) if bool(unused.any()) else float("nan")}


class RsLogger:
    """per-epoch statistics of the Sender head's rows (symbols unused / used at the parent): gradient norms, displacement, the Adam step"""
    HEADER = ["epoch", "lr", "grad_unused", "grad_used", "gradb_unused", "gradb_used", "disp_unused", "disp_used", "adam_unused", "adam_used", "sqrtv_unused", "sqrtv_used", "nce_bits", "logp_unused_median"]

    def __init__(self, model, used_mask, path, append):
        self.head = model.send_head
        self.used = used_mask.to(self.head.weight.device)
        self.unused = ~self.used
        self.file = open(path, "a" if append and os.path.exists(path) else "w", newline="")
        self.writer = csv.writer(self.file)
        if self.file.tell() == 0:
            self.writer.writerow(self.HEADER)

    def epoch_start(self):
        self.w0 = self.head.weight.detach().clone()
        self.acc = torch.zeros(4, device=self.w0.device)
        self.steps = 0

    def after_backward(self):
        g, gb = self.head.weight.grad, self.head.bias.grad
        self.acc += torch.stack([g[self.unused].norm(), g[self.used].norm(), gb[self.unused].norm(), gb[self.used].norm()])
        self.steps += 1

    def epoch_end(self, opt, epoch, lr, ex):
        w = self.head.weight.detach()
        d = w - self.w0
        st = opt.state[self.head.weight]
        b1, b2 = opt.param_groups[0]["betas"]
        eps = opt.param_groups[0]["eps"]
        t = float(st["step"])
        mhat, vhat = st["exp_avg"] / (1 - b1 ** t), st["exp_avg_sq"] / (1 - b2 ** t)
        ratio = mhat.abs() / (vhat.sqrt() + eps)
        a = (self.acc / max(1, self.steps)).tolist()
        row = [epoch, lr] + a + [float(d[self.unused].norm()), float(d[self.used].norm()), float(ratio[self.unused].mean()), float(ratio[self.used].mean()),
                                 float(vhat.sqrt()[self.unused].mean()), float(vhat.sqrt()[self.used].mean())]
        row += [ex.get("nce_bits", ""), ex.get("logp_unused_median", "")] if ex else ["", ""]
        self.writer.writerow(row)
        self.file.flush()


def load_test(dataset, root, device):
    """The 10,000 clean test images as one tensor on the device (123 MB)."""
    _, test = cifar_data.get_eval_datasets(dataset, root)
    loader = DataLoader(test, batch_size=1000, shuffle=False, num_workers=2)
    xs, ys = zip(*loader)
    return torch.cat(xs).to(device), torch.cat(ys).to(device)


def load_train(dataset, root):
    """The clean (not augmented) training images as one CPU tensor (614 MB for CIFAR)."""
    train, _ = cifar_data.get_eval_datasets(dataset, root)
    loader = DataLoader(train, batch_size=1000, shuffle=False, num_workers=2)
    return torch.cat([xb for xb, _ in loader])


@torch.no_grad()
def evaluate(model, x, args):
    """Game accuracy on clean test images (symbol = argmax), symbol usage, and backbone effective rank."""
    model.eval()
    starts = range(0, x.size(0), 1000)
    h_s = torch.cat([model.sender(x[i:i + 1000]) for i in starts])
    h_r = torch.cat([model.receiver(x[i:i + 1000]) for i in starts])
    msg = F.normalize(model.message(h_s, sample=False), dim=-1)
    z = F.normalize(model.recv_head(h_r), dim=-1)
    n = args.batch_size
    n_cand = args.n_cand or n
    gen = torch.Generator().manual_seed(1234)                    # the same partitions at every evaluation
    target = torch.arange(n, device=x.device)
    hits, trials = 0, 0
    for _ in range(3):
        perm = torch.randperm(x.size(0), generator=gen).to(x.device)
        for i in range(0, x.size(0) - n + 1, n):
            idx = perm[i:i + n]
            s = msg[idx] @ z[idx].T
            if n_cand < n:
                s = s.masked_fill(~candidate_mask(n, n_cand, x.device), float("-inf"))
            hits += (s.argmax(1) == target).sum().item()
            trials += n
    out = {"test_acc": hits / trials, "rank_s": effective_rank(h_s)[0], "rank_r": effective_rank(h_r)[0]}
    if model.mode == "discrete" and model.n_symbols > 1:         # several symbols: count the distinct messages
        _, counts = torch.unique(model.symbols(h_s), dim=0, return_counts=True)
        p_hat, _, exp_h, used = capacity.usage(counts.cpu().numpy())
        a_phat = capacity.collision_bound(p_hat, n_cand)
        out.update(A_V=capacity.uniform_bound(float(model.vocab) ** model.n_symbols, n_cand), A_phat=a_phat,
                   eta=out["test_acc"] / a_phat, exp_H=exp_h, used=used)
    elif model.mode == "discrete":
        counts = torch.bincount(model.symbols(h_s), minlength=model.vocab).cpu().numpy()
        p_hat, _, exp_h, used = capacity.usage(counts)
        a_phat = capacity.collision_bound(p_hat, n_cand)
        pol = F.softmax(model.send_head(h_s), dim=-1)
        out.update(A_V=capacity.uniform_bound(model.vocab, n_cand), A_phat=a_phat,
                   eta=out["test_acc"] / a_phat, exp_H=exp_h, used=used,
                   H_pol=-(pol * pol.clamp_min(1e-12).log()).sum(-1).mean().item())
    elif model.quant != "none":                                  # k bits: count the distinct codes the Sender uses
        _, counts = torch.unique(model.codes(h_s), dim=0, return_counts=True)
        p_hat, _, exp_h, used = capacity.usage(counts.cpu().numpy())      # (at most the 10,000 test images)
        a_phat = capacity.collision_bound(p_hat, n_cand)
        out.update(A_V=capacity.uniform_bound(2.0 ** model.msg_dim, n_cand), A_phat=a_phat,
                   eta=out["test_acc"] / a_phat, exp_H=exp_h, used=used)
    model.train()
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["discrete", "continuous"], default="discrete")
    p.add_argument("--vocab", type=int, default=2048, help="V (ignored by --mode continuous)")
    p.add_argument("--n_cand", type=int, default=None,
                   help="candidates N per target, drawn inside the batch (default: the whole batch)")
    p.add_argument("--msg_dim", type=int, default=128)
    p.add_argument("--tau", type=float, default=5.0, help="Gumbel-Softmax temperature (backward pass only)")
    p.add_argument("--emit", choices=["sample", "argmax", "relaxed"], default="sample",
                   help="how the symbol is produced in training (see game.Game)")
    p.add_argument("--balance", type=float, default=0.0, help="weight of the symbol-usage balance loss")
    p.add_argument("--balance_to", type=float, default=None, help="the usage-balance weight from epoch --balance_switch on (default: --balance throughout)")
    p.add_argument("--balance_switch", type=int, default=0, help="the epoch (0-based) at which --balance_to starts")
    p.add_argument("--parent_epoch", type=int, default=0, help="write parent_e<E>.pt (model, optimiser, random states, the symbols in use) after E epochs; 0: none")
    p.add_argument("--stop_after_parent", type=int, choices=[0, 1], default=0, help="1: end the run after writing the parent")
    p.add_argument("--parent_load", default=None, help="start from a parent_e<E>.pt at epoch E (model, optimiser and random states)")
    p.add_argument("--lr_restart_at", type=int, default=0, help="restart the learning-rate schedule at this epoch without a new warm-up (the peak there, cosine to zero at the end); 0: none")
    p.add_argument("--rs_log", type=int, choices=[0, 1], default=0, help="1: write rslog.csv and codes_e<epoch>.npy (needs --parent_load or a parent of its own)")
    p.add_argument("--balance_mode", choices=["all", "bias"], default="bias",
                   help="'bias': the balance loss updates only the per-symbol biases, not the backbone")
    p.add_argument("--temperature", type=float, default=0.1, help="temperature of the cosine scores")
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--warmup", type=int, default=5, help="linear warm-up epochs")
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=1e-2)
    p.add_argument("--eval_every", type=int, default=5)
    p.add_argument("--ckpt_every", type=int, default=10)
    p.add_argument("--grad_log", type=int, choices=[0, 1], default=0, help="1: write gradlog.csv, per epoch the mean gradient norm and the mean cosine between the gradients of successive steps "
                   "of the Sender backbone, the Receiver backbone and the heads (gradstats.py; optimisation diagnostics, block OPT)")
    p.add_argument("--save_epochs", default="", help="comma-separated epochs (1-based) at which a copy of the checkpoint is kept as game_e<epoch>.pt (early/late analyses)")
    p.add_argument("--out", default="runs/exp")
    p.add_argument("--data", default=MP1_DATA)
    p.add_argument("--dataset", choices=["cifar10", "cifar100"], default="cifar10")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--head", choices=["linear", "mlp"], default="linear",
                   help="Sender head: linear (as in the paper) or one hidden layer")
    p.add_argument("--quant", choices=["none", "sign", "sigmoid", "clip"], default="none",
                   help="--mode continuous only: the msg_dim coordinates become that many bits; sign: identity gradient; "
                        "sigmoid: softmax-Jacobian gradient of the symbol recipe (use with --balance and --balance_mode all); "
                        "clip: identity inside |z| <= 1, zero outside")
    p.add_argument("--n_symbols", type=int, default=1,
                   help="--mode discrete: the message is this many independent symbols of --vocab values each (2^k messages "
                        "as one symbol, as k two-way symbols, or in between)")
    p.add_argument("--bit_embed", choices=["none", "linear", "mlp"], default="none",
                   help="--quant only: the Receiver reads the k bits through a learned map to 128 dimensions (linear, or one "
                        "hidden layer) instead of comparing them directly with its k-dimensional projection")
    p.add_argument("--aug", type=cifar_data.check_aug, default="full",
                   help="full: crop, flip, colour jitter, grayscale (Mini-Project 1); crop: crop and flip only; "
                        "color: flip, colour jitter and grayscale without the crop")
    p.add_argument("--views", choices=["rgb", "lumchroma", "lum"], default="rgb",
                   help="block X: what the agents see.  rgb: the image (both); lumchroma: the Sender the luminance, the Receiver the colour "
                        "differences (heterogeneous parties, no weight sharing possible); lum: both the luminance (control)")
    p.add_argument("--tag_bits", type=int, default=0, help="block F: plant a class-independent code of this many bits in the corner of every "
                   "image after the augmentation (0 = none)")
    p.add_argument("--tag_seed", type=int, default=0, help="seed of the assignment of codes to images")
    p.add_argument("--tag_shared", type=int, choices=[0, 1], default=1,
                   help="1: both views carry the same code (information shared across views); 0: independent codes (placebo)")
    p.add_argument("--fast", action="store_true", help="bf16 autocast + channels_last for the backbones (training only)")
    p.add_argument("--resume", action="store_true", help="continue from --out/last.pt")
    p.add_argument("--device", default=None, help="cuda | cpu (default: best available)")
    args = p.parse_args()

    os.makedirs(args.out, exist_ok=True)
    set_seed(args.seed)
    tagdata.set_tag(args.tag_bits, args.tag_seed, bool(args.tag_shared))
    device = pick_device(args.device)
    require_one_gpu(device)
    if device == "cuda":
        torch.backends.cudnn.benchmark = True
        print("device: cuda (%s)" % torch.cuda.get_device_name(0))
    with open(os.path.join(args.out, "args.json"), "w") as f:
        json.dump(dict(vars(args), device=device), f, indent=2, sort_keys=True)

    # Built straight after the seed so that the backbones' initialisation depends on the seed alone.
    model = Game(args.mode, args.vocab, args.msg_dim, args.tau, args.temperature,
                 args.emit, args.balance, args.balance_mode, args.head, args.quant, args.n_symbols, args.bit_embed, args.views).to(device)
    if args.fast:
        model.set_fast(True)
    assert (args.balance_to is None) == (args.balance_switch == 0), "--balance_to and --balance_switch go together"
    assert 0 <= args.balance_switch < args.epochs, "--balance_switch must be smaller than --epochs"
    ds = cifar_data.get_ssl_dataset(args.dataset, args.data, train=True, aug=args.aug)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=args.workers,
                        drop_last=True, pin_memory=(device == "cuda"), persistent_workers=args.workers > 0)
    x_test, _ = load_test(args.dataset, args.data, device)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    scale = lr_schedule(args)
    assert not (args.parent_load and args.parent_epoch), "a run is either a parent or a continuation of one"
    assert not (args.stop_after_parent and not args.parent_epoch), "--stop_after_parent needs --parent_epoch"

    last_path = os.path.join(args.out, "last.pt")
    start_epoch, used_mask = 0, None
    if args.resume and os.path.exists(last_path):
        ck = torch.load(last_path, map_location=device)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        set_rng(ck.get("rng"))
        used_mask = ck.get("used_mask")
        start_epoch = ck["epoch"] + 1
        print("resumed from epoch %d" % start_epoch)
    elif args.parent_load:
        ck = torch.load(args.parent_load, map_location=device)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        set_rng(ck["rng"])
        used_mask = ck["used_mask"]
        start_epoch = ck["epoch"] + 1
        print("started from %s at epoch %d" % (os.path.basename(args.parent_load), start_epoch))
    assert not args.rs_log or used_mask is not None or args.parent_epoch, "--rs_log needs the symbols in use at a parent"

    cfg = {"mode": args.mode, "vocab": args.vocab, "msg_dim": args.msg_dim, "tau": args.tau,
           "temperature": args.temperature, "emit": args.emit, "balance": args.balance,
           "balance_mode": args.balance_mode, "head": args.head, "quant": args.quant, "n_symbols": args.n_symbols,
           "bit_embed": args.bit_embed, "views": args.views}
    save_epochs = {int(e) for e in args.save_epochs.split(",") if e.strip()}
    gl, gl_writer, gl_file = None, None, None
    if args.grad_log:
        head_r = list(model.recv_head.parameters()) + (list(model.embed.parameters()) if getattr(model, "embed", None) is not None else [])
        gl = GradLogger({"sender": model.sender.parameters(), "receiver": model.receiver.parameters(), "send_head": model.send_head.parameters(), "recv_head": head_r})
        gl_path = os.path.join(args.out, "gradlog.csv")
        gl_file = open(gl_path, "a" if start_epoch and os.path.exists(gl_path) else "w", newline="")
        gl_writer = csv.writer(gl_file)
        if gl_file.tell() == 0:
            gl_writer.writerow(["epoch"] + ["%s_%s" % (n, k) for n in ("sender", "receiver", "send_head", "recv_head") for k in ("norm", "cos")])

    rs = RsLogger(model, used_mask, os.path.join(args.out, "rslog.csv"), bool(start_epoch)) if (args.rs_log and used_mask is not None) else None

    csv_path = os.path.join(args.out, "metrics.csv")
    rows = [CSV_HEADER]
    if start_epoch and os.path.exists(csv_path):
        # last.pt is written every --ckpt_every epochs: keep the rows before start_epoch and drop the ones
        # about to be re-run, so every epoch appears exactly once.
        with open(csv_path, newline="") as f:
            rows += [r for r in csv.reader(f) if r and r[0].isdigit() and int(r[0]) < start_epoch]
    with open(csv_path, "w", newline="") as log:
        writer = csv.writer(log)
        writer.writerows(rows)
        log.flush()
        for epoch in range(start_epoch, args.epochs):
            if args.balance_to is not None:
                model.balance = args.balance_to if epoch >= args.balance_switch else args.balance
                if epoch in (start_epoch, args.balance_switch):
                    print("epoch %d: usage-balance weight %g" % (epoch, model.balance), flush=True)
            lr = args.lr * scale(epoch)
            for g in opt.param_groups:
                g["lr"] = lr
            t0 = time.time()
            model.train()
            tot, acc, nb = 0.0, 0.0, 0
            if rs is not None:
                rs.epoch_start()
            for (x1, x2), _ in loader:
                x1 = x1.to(device, non_blocking=True)
                x2 = x2.to(device, non_blocking=True)
                loss, a = model(x1, x2, args.n_cand)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                if rs is not None:
                    rs.after_backward()
                if gl is not None:
                    gl.step()
                opt.step()
                tot += loss.item()
                acc += a.item()
                nb += 1
            ev, ex = {}, {}
            if (epoch + 1) % args.eval_every == 0 or epoch + 1 == args.epochs:
                ev = evaluate(model, x_test, args)
                if rs is not None:
                    ex = extra_eval(model, x_test, args, used_mask, epoch + 1)
            sec = time.time() - t0
            writer.writerow([epoch, tot / nb, acc / nb, lr, round(sec, 1)] +
                            [ev.get(k, "") for k in CSV_HEADER[5:]])
            log.flush()
            line = "epoch %3d  %5.1fs  loss=%.4f  train_acc=%.3f" % (epoch, sec, tot / nb, acc / nb)
            if ev:
                line += "  | test_acc=%.3f  rank_s=%.1f rank_r=%.1f" % (ev["test_acc"], ev["rank_s"], ev["rank_r"])
                if "exp_H" in ev:
                    line += "  A_V=%.3f A_phat=%.3f eta=%.2f exp_H=%.1f used=%d" % (
                        ev["A_V"], ev["A_phat"], ev["eta"], ev["exp_H"], ev["used"])
                if "H_pol" in ev:
                    line += " H_pol=%.2f" % ev["H_pol"]
            print(line, flush=True)

            if rs is not None:
                rs.epoch_end(opt, epoch, lr, ex)
            if gl is not None:
                row = gl.summary()
                gl_writer.writerow([epoch] + [row["%s_%s" % (n, k)] for n in ("sender", "receiver", "send_head", "recv_head") for k in ("norm", "cos")])
                gl_file.flush()
                gl.reset()
            if (epoch + 1) % args.ckpt_every == 0 or epoch + 1 == args.epochs:
                torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "epoch": epoch, "rng": get_rng(), "used_mask": used_mask}, last_path)
            if (epoch + 1) in save_epochs:
                torch.save({"model": model.state_dict(), "cfg": cfg, "args": vars(args)}, os.path.join(args.out, "game_e%d.pt" % (epoch + 1)))
            if args.parent_epoch and epoch + 1 == args.parent_epoch:
                parent_codes = test_codes(model, x_test)
                used_mask = torch.bincount(parent_codes, minlength=args.vocab).cpu() > 0
                np.save(os.path.join(args.out, "codes_e%d.npy" % args.parent_epoch), parent_codes.cpu().numpy().astype(np.int16))
                torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "epoch": epoch, "rng": get_rng(), "used_mask": used_mask, "cfg": cfg, "args": vars(args)},
                           os.path.join(args.out, "parent_e%d.pt" % args.parent_epoch))
                print("parent written after epoch %d: %d symbols in use" % (epoch + 1, int(used_mask.sum())), flush=True)
                if args.stop_after_parent:
                    break

    if gl_file is not None:
        gl_file.close()
    if args.stop_after_parent:
        return
    torch.save({"model": model.state_dict(), "cfg": cfg, "args": vars(args)},
               os.path.join(args.out, "game.pt"))
    print("saved", os.path.join(args.out, "game.pt"))


if __name__ == "__main__":
    main()

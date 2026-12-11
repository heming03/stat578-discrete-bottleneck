"""Train the referential game on the synthetic factorised world (block E; report/MECHANISM_EXPERIMENTS.md) and evaluate it.

    python train_synth.py --cond colour_shared --mode discrete --vocab 8 --emit argmax --tau 1 --balance 0.01 --balance_mode all --seed 0 --out runs_synth/syn_cs_V8_s0

The sharing structure is a vector eps = (shape, colour, pos, scale, bg): each view independently redraws factor j with probability eps_j (synth_data.py).  --cond names one of
synth_data.CONDITIONS, --eps "shape=0.3,colour=0" overrides single entries, --colour_eps sets the colour entry (the dose-response runs).  Same game, same losses, same recipe as
game.py / train_game.py; the backbones are the small CNN of small_encoder.py (--arch small, the default here) or the CIFAR ResNet-18 (--arch resnet18).  A batch is 128 distinct
latent states (so 128 candidates, no duplicate image); images are generated on the device, so a run of 6,000 steps takes about a minute.
Writes runs_synth/<name>/{args.json, metrics.csv, game.pt, eval.json}; eval.json holds the final evaluation (synth_eval.py) and the training dynamics (probe bits of every factor at
steps 0, 300, 1000, 2500; step 0 is the untrained backbone, i.e. the floor).
"""
import argparse
import csv
import json
import math
import os
import time

import torch

from game import Game, require_one_gpu, set_seed          # first: it puts Mini-Project 1 on the path (device.py)

import synth_data as S
import synth_eval as E
from device import pick_device

DYN_STEPS = (300, 1000, 2500)


def parse_eps(s):
    out = {}
    for part in filter(None, (s or "").split(",")):
        k, v = part.split("=")
        assert k in S.FACTORS, k
        out[k] = float(v)
    return out


def lr_scale(step, steps, warmup):
    if step <= warmup:
        return step / warmup
    return 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / max(1, steps - warmup)))


def slim(rec):
    """The parts of a quick evaluation that the dynamics keep."""
    out = {"sender": {k: v["bits"] for k, v in rec["sender"].items()}, "receiver": {k: v["bits"] for k, v in rec["receiver"].items()},
           "message": {k: v["bits"] for k, v in rec["message"].items()}, "erank_sender": rec["erank_sender"]}
    if "word" in rec:
        out["word"] = {"H": rec["word"]["H"], "used": rec["word"]["used"], "mi_frac": rec["word"]["mi_frac"]}
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cond", default=None, choices=sorted(S.CONDITIONS))
    p.add_argument("--eps", default="")
    p.add_argument("--colour_eps", type=float, default=None)
    p.add_argument("--mode", choices=["discrete", "continuous"], default="discrete")
    p.add_argument("--vocab", type=int, default=8)
    p.add_argument("--msg_dim", type=int, default=128)
    p.add_argument("--quant", choices=["none", "sign", "sigmoid", "clip"], default="none")
    p.add_argument("--tau", type=float, default=1.0)
    p.add_argument("--temperature", type=float, default=0.1)
    p.add_argument("--emit", choices=["sample", "argmax", "relaxed"], default="argmax")
    p.add_argument("--balance", type=float, default=0.01)
    p.add_argument("--balance_mode", choices=["all", "bias"], default="all")
    p.add_argument("--dyn_steps", default="300,1000,2500", help="comma-separated steps at which the quick evaluation of the dynamics is made (block E3 adds later steps for the long runs); step 0 and the last step are always evaluated")
    p.add_argument("--bg_contrast", type=float, default=1.0, help="contrast of the four background patterns around the mid grey (block E2: 0.25 makes the background harder to read); 1 = block E1")
    p.add_argument("--arch", choices=["small", "resnet18"], default="small")
    p.add_argument("--steps", type=int, default=6000)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=1e-2)
    p.add_argument("--warmup", type=int, default=300)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    p.add_argument("--device", default=None)
    args = p.parse_args()
    if args.mode == "continuous" and args.quant == "none":
        args.balance = 0.0                       # the balance loss needs symbols or bits
    eps = dict(S.CONDITIONS[args.cond]) if args.cond else {}
    eps.update(parse_eps(args.eps))
    if args.colour_eps is not None:
        eps["colour"] = args.colour_eps
    eps = {f: float(eps.get(f, 0.0)) for f in S.FACTORS}

    os.makedirs(args.out, exist_ok=True)
    S.set_bg_contrast(args.bg_contrast)
    set_seed(args.seed)
    device = pick_device(args.device)
    require_one_gpu(device)
    cfg = {"mode": args.mode, "vocab": args.vocab, "msg_dim": args.msg_dim, "tau": args.tau, "temperature": args.temperature, "emit": args.emit, "balance": args.balance,
           "balance_mode": args.balance_mode, "head": "linear", "quant": args.quant, "n_symbols": 1, "bit_embed": "none", "views": "rgb", "arch": args.arch}
    with open(os.path.join(args.out, "args.json"), "w") as f:
        json.dump(dict(vars(args), eps=eps, device=device), f, indent=2, sort_keys=True)
    model = Game(args.mode, args.vocab, args.msg_dim, args.tau, args.temperature, args.emit, args.balance, args.balance_mode, quant=args.quant, arch=args.arch).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    g = torch.Generator(device=device).manual_seed(args.seed + 12345)

    dyn_steps = tuple(int(t) for t in args.dyn_steps.split(",") if t)
    dynamics = [dict(step=0, **slim(E.evaluate(model, eps, device, full=False, n=6000)))]
    t0 = time.time()
    rows = [["step", "loss", "acc", "lr", "sec"]]
    run_loss = run_acc = 0.0
    for step in range(1, args.steps + 1):
        model.train()
        lr = args.lr * lr_scale(step, args.steps, args.warmup)
        for pg in opt.param_groups:
            pg["lr"] = lr
        f = S.state_to_factors(S.sample_states(args.batch_size, device, g, distinct=True))
        x1, x2, _, _ = S.two_views(f, eps, g)
        loss, acc = model.loss(model.sender(x1), model.receiver(x2))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        run_loss, run_acc = run_loss + loss.item(), run_acc + float(acc)
        if step % 100 == 0:
            rows.append([step, run_loss / 100, run_acc / 100, lr, round(time.time() - t0, 1)])
            if step % 500 == 0:
                print("step %5d  %5.1fs  loss=%.4f  acc=%.3f" % (step, time.time() - t0, run_loss / 100, run_acc / 100), flush=True)
            run_loss = run_acc = 0.0
        if step in dyn_steps:
            dynamics.append(dict(step=step, **slim(E.evaluate(model, eps, device, full=False, n=6000))))
    with open(os.path.join(args.out, "metrics.csv"), "w", newline="") as fh:
        csv.writer(fh).writerows(rows)
    torch.save({"model": model.state_dict(), "cfg": cfg, "args": dict(vars(args), eps=eps)}, os.path.join(args.out, "game.pt"))
    rec = E.evaluate(model, eps, device, full=True)
    rec["dynamics"] = dynamics + [dict(step=args.steps, **slim(rec))]
    rec["eps"], rec["cross_view_information"], rec["args"] = eps, S.cross_view_information(eps), dict(vars(args))
    rec["train_seconds"] = round(time.time() - t0, 1)
    json.dump(rec, open(os.path.join(args.out, "eval.json"), "w"), indent=1)
    s = rec["sender"]
    print("done %.0fs | game acc %.3f bits %.2f | sender probe bits %s | word %s" % (
        time.time() - t0, rec["game"]["acc"], rec["game"]["bits_128"], " ".join("%s %.2f" % (k, v["bits"]) for k, v in s.items()),
        ("H %.2f mi_frac %s" % (rec["word"]["H"], " ".join("%s %.2f" % kv for kv in rec["word"]["mi_frac"].items()))) if "word" in rec else "-"), flush=True)


if __name__ == "__main__":
    main()

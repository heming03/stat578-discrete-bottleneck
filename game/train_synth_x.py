"""Training script of the interventions on the synthetic factorised world (blocks E8-E10; report/MECHANISM_EXPERIMENTS.md): train_synth.py plus four optional interventions and two extra records.

    python train_synth_x.py --cond w6_colour_shared --bg_contrast 0.05 --mode discrete --vocab 16 --emit argmax --tau 1 --balance 0.01 --balance_mode all --seed 40 --out runs_synth/<name> \
        [--pretrain class,colour --pretrain_agents sender,receiver --pretrain_steps 600]          guided initialisation of the backbones
        [--phases w5_class_only:3000,w6_colour_shared:3000]                                       curriculum: the sharing structure (a synth_data.CONDITIONS name) of consecutive phases
        [--reset_at 3000 --reset heads]                                                           reset of a component at a step (send_head, embed, recv_head, heads, receiver, sender, sender_backbone)
        [--grad_steps 0,25,50,100,200,400]                                                        the early gradient signal (default: these steps)
With none of the options the run is the run of train_synth.py (same random streams: the training batches come from one generator that nothing else touches; checked by tests_synth_x.py).

What the options do
  --pretrain F,...   before the game, the backbone of each agent in --pretrain_agents is trained SUPERVISED, for --pretrain_steps steps, to read the named factors (class = shape, colour, pos, scale, bg) from
                     single noisy views of the first phase's world; the heads are then discarded.  Each agent is pretrained separately (own generator), so that the Sender and the Receiver do not start with identical
                     weights (weight sharing alone explained most of the SimCLR-to-game gap, block L2).  This changes how easily the factors can be read at the start of the game and nothing else: the game, the
                     data and the information the two views share are untouched.  eval.json['pretrain'] records the probe bits of every factor of the backbones before and after (the manipulation check).
  --phases           a curriculum.  The learning-rate schedule (warm-up + cosine) runs over the TOTAL number of steps, so schedules with different phases have the same budget and the same learning rate at every step;
                     the evaluation of the game at the end uses the sharing structure of the LAST phase.  The probe dynamics are also evaluated at every phase boundary and at --dyn_rel steps after it.
  --reset_at/--reset the components are re-initialised (fresh draw from a separate generator) and their AdamW moments cleared; nothing else changes.
  gradient signal    at the steps of --grad_steps, on a fresh batch of 1,024 latent states (own generator, a deep copy of the model: the training is not touched): for the features of the Sender and of the Receiver, the share
                     of the variance of the per-image loss gradient that is explained by each factor's value (rho_j, with its chance level (K_j - 1)/(n - 1)) -- how much of what the loss tells the backbone to change is about factor j
                     (a gradient 'signal share'; it is not a probe of the representation).
Also writes codes.npy: the symbol the Sender sends for each of the 5,184 latent states (clean images), for a one-word channel.
"""
import argparse
import copy
import csv
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from game import Game, require_one_gpu, set_seed          # first: it puts Mini-Project 1 on the path (device.py)

import synth_data as S
import synth_eval as E
from device import pick_device
from train_synth import lr_scale, parse_eps, slim

RESET_SETS = {
    "send_head": ["send_head"], "embed": ["embed"], "recv_head": ["recv_head"], "heads": ["send_head", "embed", "recv_head"],
    "receiver": ["receiver", "recv_head", "embed"], "sender": ["sender", "send_head"], "sender_backbone": ["sender"],
}


def parse_phases(s, default_cond, steps):
    if not s:
        return [(default_cond, steps)]
    out = []
    for part in s.split(","):
        c, n = part.split(":")
        assert c in S.CONDITIONS, c
        out.append((c, int(n)))
    return out


def phase_eps(cond, override):
    eps = dict(S.CONDITIONS[cond]) if cond else {}
    eps.update(override)
    return {f: float(eps.get(f, 0.0)) for f in S.FACTORS}


@torch.no_grad()
def probe_backbone(net, device, n=6000):
    f, x = E.eval_set(device, n=n)
    return {k: v["bits"] for k, v in E.probe_all(E.features(net, x), f).items()}


def pretrain_backbone(net, factors, steps, eps, device, gen_seed, lr=1e-3, wd=1e-2, warmup=50, batch=128):
    """Supervised pretraining of one backbone to read `factors` from single views (the factors the view shows), then the heads are dropped."""
    idx = [S.FACTORS.index(f) for f in factors]
    heads = nn.ModuleList([nn.Linear(128, S.SIZE_LIST[j]) for j in idx]).to(device)
    params = list(net.parameters()) + list(heads.parameters())
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=wd)
    g = torch.Generator(device=device).manual_seed(gen_seed)
    net.train()
    for step in range(1, steps + 1):
        for pg in opt.param_groups:
            pg["lr"] = lr * lr_scale(step, steps, warmup)
        f = S.state_to_factors(S.sample_states(batch, device, g, distinct=True))
        x1, _, f1, _ = S.two_views(f, eps, g)
        h = net(x1)
        loss = sum(F.cross_entropy(hd(h), f1[:, j]) for hd, j in zip(heads, idx))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    net.eval()


def explained_share(gr, labels, k):
    """The share of the (centred) variance of the per-image gradients gr (n, d) that the values of one factor (labels, k values) explain: between-group sum of squares / total sum of squares, its chance level
    (k - 1)/(n - 1) for an unrelated factor, and the chance-adjusted share (rho - chance)/(1 - chance)."""
    n = gr.size(0)
    gc = gr - gr.mean(0, keepdim=True)
    tot = float((gc ** 2).sum())
    oh = F.one_hot(labels, k).double()
    cnt = oh.sum(0).clamp_min(1)
    gm = (oh.T @ gc) / cnt.unsqueeze(1)
    rho = float((cnt.unsqueeze(1) * gm ** 2).sum()) / max(tot, 1e-30)
    chance = (k - 1) / (n - 1)
    return rho, chance, (rho - chance) / (1 - chance)


def grad_signal(model, eps, device, step, n_chunks=8, batch=128):
    """Share of the variance of the loss gradient w.r.t. the Sender / Receiver features explained by each factor.  The gradient of each of n_chunks batches of 128 distinct states (the game's own candidate set,
    batch-norm in training mode, as in a training step) is collected image by image; computed on a deep copy, with its own generator: the training state and generators are untouched."""
    m = copy.deepcopy(model)
    m.train()
    g = torch.Generator(device=device).manual_seed(4242 + step)
    grads = {"sender": [], "receiver": []}
    facs = {"sender": [], "receiver": []}
    losses, accs = [], []
    for _ in range(n_chunks):
        f = S.state_to_factors(S.sample_states(batch, device, g, distinct=True))
        x1, x2, f1, f2 = S.two_views(f, eps, g)
        hs, hr = m.sender(x1), m.receiver(x2)
        hs.retain_grad()
        hr.retain_grad()
        m.zero_grad(set_to_none=True)
        loss, acc = m.loss(hs, hr)
        loss.backward()
        losses.append(float(loss))
        accs.append(float(acc))
        for side, h, fv in (("sender", hs, f1), ("receiver", hr, f2)):
            grads[side].append(h.grad.detach().double() * batch)          # undo the 1/batch of the mean loss: the gradient of the per-image loss
            facs[side].append(fv)
    out = {"step": step, "loss": float(np.mean(losses)), "acc": float(np.mean(accs))}
    for side in ("sender", "receiver"):
        gr, fv = torch.cat(grads[side]), torch.cat(facs[side])
        n = gr.size(0)
        rec = {"grad_norm": float(gr.norm(dim=1).mean())}
        for j, name in enumerate(S.FACTORS):
            rho, chance, adj = explained_share(gr, fv[:, j], S.SIZE_LIST[j])
            rec[name] = {"rho": rho, "chance": chance, "rho_adj": adj}
        out[side] = rec
    return out


def fresh_components(args, device, seed):
    torch.manual_seed(seed)
    return Game(args.mode, args.vocab, args.msg_dim, args.tau, args.temperature, args.emit, args.balance, args.balance_mode, quant=args.quant, arch=args.arch).to(device)


def reset_components(model, opt, names, args, device):
    fresh = fresh_components(args, device, args.seed * 7919 + 13)
    for nm in names:
        old, new = getattr(model, nm), getattr(fresh, nm)
        for p in old.parameters():
            opt.state.pop(p, None)
        old.load_state_dict(new.state_dict())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cond", default=None, choices=sorted(S.CONDITIONS))
    p.add_argument("--eps", default="")
    p.add_argument("--phases", default="")
    p.add_argument("--mode", choices=["discrete", "continuous"], default="discrete")
    p.add_argument("--vocab", type=int, default=8)
    p.add_argument("--msg_dim", type=int, default=128)
    p.add_argument("--quant", choices=["none", "sign", "sigmoid", "clip"], default="none")
    p.add_argument("--tau", type=float, default=1.0)
    p.add_argument("--temperature", type=float, default=0.1)
    p.add_argument("--emit", choices=["sample", "argmax", "relaxed"], default="argmax")
    p.add_argument("--balance", type=float, default=0.01)
    p.add_argument("--balance_mode", choices=["all", "bias"], default="all")
    p.add_argument("--dyn_steps", default="300,1000,2500")
    p.add_argument("--dyn_rel", default="100,300,600,1000,2000", help="steps after each phase boundary / reset at which the quick evaluation is made")
    p.add_argument("--grad_steps", default="0,25,50,100,200,400")
    p.add_argument("--bg_contrast", type=float, default=1.0)
    p.add_argument("--arch", choices=["small", "resnet18"], default="small")
    p.add_argument("--steps", type=int, default=6000)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=1e-2)
    p.add_argument("--warmup", type=int, default=300)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--pretrain", default="", help="factors to pretrain the backbones on, e.g. class,colour (class = shape)")
    p.add_argument("--pretrain_agents", default="sender,receiver")
    p.add_argument("--pretrain_steps", type=int, default=600)
    p.add_argument("--reset_at", type=int, default=0)
    p.add_argument("--reset", default="", choices=[""] + sorted(RESET_SETS))
    p.add_argument("--out", required=True)
    p.add_argument("--device", default=None)
    args = p.parse_args()
    if args.mode == "continuous" and args.quant == "none":
        args.balance = 0.0
    override = parse_eps(args.eps)
    phases = parse_phases(args.phases, args.cond, args.steps)
    total = sum(n for _, n in phases)
    if args.phases:
        args.steps = total
    assert (args.reset_at == 0) == (args.reset == ""), "--reset_at and --reset go together"
    os.makedirs(args.out, exist_ok=True)
    S.set_bg_contrast(args.bg_contrast)
    set_seed(args.seed)
    device = pick_device(args.device)
    require_one_gpu(device)
    phase_list = [(c, n, phase_eps(c, override)) for c, n in phases]
    eps0 = phase_list[0][2]
    cfg = {"mode": args.mode, "vocab": args.vocab, "msg_dim": args.msg_dim, "tau": args.tau, "temperature": args.temperature, "emit": args.emit, "balance": args.balance,
           "balance_mode": args.balance_mode, "head": "linear", "quant": args.quant, "n_symbols": 1, "bit_embed": "none", "views": "rgb", "arch": args.arch}
    with open(os.path.join(args.out, "args.json"), "w") as fh:
        json.dump(dict(vars(args), phases=phases, eps=eps0, device=device), fh, indent=2, sort_keys=True)
    model = Game(args.mode, args.vocab, args.msg_dim, args.tau, args.temperature, args.emit, args.balance, args.balance_mode, quant=args.quant, arch=args.arch).to(device)
    pre = {}
    if args.pretrain:
        facs = [f.strip().replace("class", "shape") for f in args.pretrain.split(",")]
        assert all(f in S.FACTORS for f in facs), facs
        pre = {"factors": facs, "steps": args.pretrain_steps, "agents": {}}
        for a_i, agent in enumerate(args.pretrain_agents.split(",")):
            net = getattr(model, agent)
            before = probe_backbone(net, device)
            pretrain_backbone(net, facs, args.pretrain_steps, eps0, device, args.seed + 54321 + 1000 * a_i)
            pre["agents"][agent] = {"before": before, "after": probe_backbone(net, device)}
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    g = torch.Generator(device=device).manual_seed(args.seed + 12345)
    boundaries, acc_steps = [], 0
    for c, n, _ in phase_list[:-1]:
        acc_steps += n
        boundaries.append(acc_steps)
    marks = ([args.reset_at] if args.reset_at else []) + boundaries
    dyn = set(int(t) for t in args.dyn_steps.split(",") if t) | set(b for b in marks)
    for b in marks:
        dyn |= {b + int(r) for r in args.dyn_rel.split(",") if r and b + int(r) < total}
    grad_steps = set(int(t) for t in args.grad_steps.split(",") if t)
    dynamics = [dict(step=0, **slim(E.evaluate(model, eps0, device, full=False, n=6000)))]
    gsig = [grad_signal(model, eps0, device, 0)] if 0 in grad_steps else []
    t0 = time.time()
    rows = [["step", "loss", "acc", "lr", "sec"]]
    run_loss = run_acc = 0.0
    ph_i, ph_end = 0, phase_list[0][1]
    for step in range(1, total + 1):
        if step > ph_end and ph_i < len(phase_list) - 1:
            ph_i += 1
            ph_end += phase_list[ph_i][1]
        eps = phase_list[ph_i][2]
        model.train()
        lr = args.lr * lr_scale(step, total, args.warmup)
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
        if step in dyn:
            dynamics.append(dict(step=step, **slim(E.evaluate(model, eps, device, full=False, n=6000))))
        if step in grad_steps:
            gsig.append(grad_signal(model, eps, device, step))
        if args.reset_at and step == args.reset_at:
            reset_components(model, opt, RESET_SETS[args.reset], args, device)
            dynamics.append(dict(step=step, after_reset=True, **slim(E.evaluate(model, eps, device, full=False, n=6000))))
    with open(os.path.join(args.out, "metrics.csv"), "w", newline="") as fh:
        csv.writer(fh).writerows(rows)
    torch.save({"model": model.state_dict(), "cfg": cfg, "args": dict(vars(args), phases=phases, eps=phase_list[-1][2])}, os.path.join(args.out, "game.pt"))
    eps_last = phase_list[-1][2]
    rec = E.evaluate(model, eps_last, device, full=True)
    dynamics.append(dict(step=total, **slim(rec)))
    rec["dynamics"] = sorted(dynamics, key=lambda d: (d["step"], bool(d.get("after_reset"))))
    rec["eps"], rec["cross_view_information"], rec["args"] = eps_last, S.cross_view_information(eps_last), dict(vars(args))
    rec["phases"] = [{"cond": c, "steps": n, "eps": e} for c, n, e in phase_list]
    rec["pretrain"], rec["grad_signal"] = pre, gsig
    rec["reset"] = {"at": args.reset_at, "components": args.reset}
    rec["train_seconds"] = round(time.time() - t0, 1)
    if args.mode == "discrete":
        h = E.features(model.sender, S.clean(S.state_to_factors(torch.arange(S.N_STATES, device=device))))
        codes, _ = E.word_codes(model, h)
        if codes is not None:
            np.save(os.path.join(args.out, "codes.npy"), codes.numpy().astype(np.int16))
    json.dump(rec, open(os.path.join(args.out, "eval.json"), "w"), indent=1)
    s = rec["sender"]
    print("done %.0fs | game acc %.3f bits %.2f | sender probe bits %s | word %s" % (
        time.time() - t0, rec["game"]["acc"], rec["game"]["bits_128"], " ".join("%s %.2f" % (k, v["bits"]) for k, v in s.items()),
        ("H %.2f mi_frac %s" % (rec["word"]["H"], " ".join("%s %.2f" % kv for kv in rec["word"]["mi_frac"].items()))) if "word" in rec else "-"), flush=True)


if __name__ == "__main__":
    main()

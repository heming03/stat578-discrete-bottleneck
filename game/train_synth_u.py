"""train_synth_u.py (blocks E12, E13): a copy of train_synth_r.py with one more optional intervention, PROTOTYPE INITIALISATION of the Sender's symbol head (--proto_init 1), and two records that
change nothing: eval.json['util_trace'] (every 100 steps, the number of distinct symbols and the perplexity of the hard symbols of the training batches since the previous record) and codes_dyn.npz (the symbol of
every clean latent state, Sender in evaluation mode, at step 0 and at every step of --dyn_steps).  With --proto_init 0 the run is the run of train_synth_r.py (same random streams, losses and weights;
checked by tests_synth_u.py).  Prototype initialisation (--proto_init 1): before the game (after any pretraining), the features of --proto_probe training views are computed with the batch statistics of the
batch itself (on a copy of the Sender, so that no running statistic of the model changes), clustered by k-means (k-means++ seeding, --proto_iters Lloyd steps, own generator) into V centres c_v, and the Sender
head becomes logit_v = a (h . c_v - |c_v|^2 / 2), whose argmax is the nearest centre; a is set so that the spread of the logits across symbols (standard deviation, averaged over the probe views) equals that of the
default head.  The backbones, the Receiver, the objective and the data stream are unchanged: only where the V symbols start differs.

train_synth_r.py (block E10): a copy of train_synth_x.py with one more optional intervention, the REVIVAL of unused symbols.  With --revive_every 0 (the default) the run is the run of train_synth_x.py
(same random streams, same losses, same weights; checked by tests_synth_r.py).  With --revive_every N (a discrete word only): at every step N, 2N, ... up to --revive_until, every symbol that no training image
has used since the previous event is revived, one after another: the donor is the symbol that currently wins the most images of a probe batch of --revive_probe latent states (the Sender's views of the current
phase, features in evaluation mode, drawn from the revival's own generator); one member x of the donor's probe cluster (mean mu) is drawn at random and the revived row and bias of the Sender head become
w_donor + delta and b_donor - delta.mu with delta = --revive_margin u / max_h |(h - mu).u| over the probe images h, u = (h_x - mu)/|h_x - mu|: logit_new - logit_donor = delta.(h - mu) is 0 at mu, positive for x,
and at most the margin in size on every probe image.  So the donor's cluster is cut in two by a plane through its mean and the new row can take images only where they were within the margin of the donor (a plain
random perturbation of the row would not cut a tight cluster of non-negative features; a first version with delta = margin (h_x - mu)/|h_x - mu|^2 could take whole other clusters, as its CPU test run showed).  The Receiver's embedding column of the new symbol is the donor's column plus a relative
Gaussian perturbation of --revive_noise; AdamW moments of the new row, bias and column: the first moment is zeroed, the second moment is copied from the donor.  A split needs a donor with two distinct members;
otherwise the remaining dead symbols stay dead until the next event.  The training batches come from the same generator as before (the revival has its own generators), so a run with revival and one without
share the data stream and the initial weights.  eval.json['revival'] records every event.  Everything below is the docstring of train_synth_x.py.

Training script of the interventions on the synthetic factorised world (blocks E8-E10; report/MECHANISM_EXPERIMENTS.md): train_synth.py plus four optional interventions and two extra records.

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


def split_dead_symbols(h, w, b, dead, margin, gen):
    """Cut the largest cluster once per dead symbol (see the module docstring).  h (n, d): probe features; w (V, d), b (V,): the Sender head (double, CPU, MODIFIED IN PLACE); dead: 1-D LongTensor of the symbols to
    revive; gen: a CPU generator.  Returns the list of (new symbol, donor) in the order of the splits.  The donor is the symbol that wins the most probe images (ties: the lowest index) among the symbols that were
    not dead or have been revived in this call; a split needs two distinct members, otherwise the loop stops."""
    logits = h @ w.T + b
    assign = logits.argmax(1)
    V = w.size(0)
    pending = torch.zeros(V, dtype=torch.bool)
    pending[dead] = True
    out = []
    for v in dead[torch.randperm(dead.numel(), generator=gen)].tolist():
        counts = torch.bincount(assign, minlength=V)
        counts[pending] = -1
        c = int(torch.nonzero(counts == counts.max())[0])
        members = torch.nonzero(assign == c).flatten()
        if members.numel() < 2:
            break
        mu = h[members].mean(0)
        dev = h[members] - mu
        nrm = (dev ** 2).sum(1)
        ok = torch.nonzero(nrm > 1e-12).flatten()
        if ok.numel() == 0:
            break
        i = int(ok[int(torch.randint(ok.numel(), (1,), generator=gen))])
        u = dev[i] / torch.sqrt(nrm[i])
        delta = margin * u / ((h - mu) @ u).abs().max()          # |logit_new - logit_donor| <= margin on every probe image, so the split takes images only from near the donor
        w[v] = w[c] + delta
        b[v] = b[c] - delta @ mu
        logits[:, v] = h @ w[v] + b[v]
        assign = logits.argmax(1)
        pending[v] = False
        out.append((v, c))
    return out


def copy_symbol_state(opt, params, v, c):
    """AdamW moments of a revived symbol: first moment zeroed, second moment copied from the donor.  params: [(parameter, axis of the symbol index)]."""
    for p, axis in params:
        st = opt.state.get(p)
        if not st:
            continue
        st["exp_avg"].select(axis, v).zero_()
        st["exp_avg_sq"].select(axis, v).copy_(st["exp_avg_sq"].select(axis, c))


@torch.no_grad()
def revive_event(model, opt, usage, eps, device, gen_dev, gen_cpu, args, step):
    """One revival event: the dead symbols are those with usage == 0 (hard symbols of the training batches since the previous event)."""
    dead = torch.nonzero(usage == 0).flatten()
    rec = {"step": step, "used_in_training": int((usage > 0).sum()), "dead": int(dead.numel()), "revived": 0}
    if dead.numel() == 0:
        return rec
    f = S.state_to_factors(S.sample_states(args.revive_probe, device, gen_dev, distinct=True))
    x, _, _, _ = S.two_views(f, eps, gen_dev)
    h = E.features(model.sender, x).double().cpu()
    head, emb = model.send_head, model.embed
    w, b = head.weight.detach().double().cpu().clone(), head.bias.detach().double().cpu().clone()
    rec["probe_used_before"] = int(torch.unique((h @ w.T + b).argmax(1)).numel())
    hc = E.features(model.sender, S.clean(S.state_to_factors(torch.arange(S.N_STATES, device=device)))).double().cpu()          # the 5,184 clean states (the eval-time word), recorded only
    rec["clean_used_before"] = int(torch.unique((hc @ w.T + b).argmax(1)).numel())
    splits = split_dead_symbols(h, w, b, dead, args.revive_margin, gen_cpu)
    rec["revived"] = len(splits)
    rec["probe_used_after"] = int(torch.unique((h @ w.T + b).argmax(1)).numel())
    rec["clean_used_after"] = int(torch.unique((hc @ w.T + b).argmax(1)).numel())
    for v, c in splits:
        head.weight[v] = w[v].to(head.weight.dtype).to(head.weight.device)
        head.bias[v] = b[v].to(head.bias.dtype).to(head.bias.device)
        col = emb.weight[:, c].clone()
        z = torch.randn(col.numel(), generator=gen_cpu).to(col.dtype).to(col.device)
        emb.weight[:, v] = col + args.revive_noise * col.norm() / math.sqrt(col.numel()) * z
        copy_symbol_state(opt, [(head.weight, 0), (head.bias, 0), (emb.weight, 1)], v, c)
    return rec


def kmeans_pp(h, k, gen, iters):
    """k-means on the rows of h (double, CPU) with k-means++ seeding from the CPU generator gen; an empty cluster is re-seeded at the point farthest from its centre.  Returns (centres, assignment)."""
    n = h.size(0)
    centres = h[int(torch.randint(n, (1,), generator=gen))].unsqueeze(0)
    d2 = ((h - centres[0]) ** 2).sum(1)
    for _ in range(1, k):
        tot = float(d2.sum())
        i = int(torch.multinomial(d2 / tot, 1, generator=gen)) if tot > 0 else int(torch.randint(n, (1,), generator=gen))
        centres = torch.cat([centres, h[i:i + 1]])
        d2 = torch.minimum(d2, ((h - h[i]) ** 2).sum(1))
    for _ in range(iters):
        dist = torch.cdist(h, centres)
        assign = dist.argmin(1)
        counts = torch.bincount(assign, minlength=k)
        new = torch.zeros_like(centres).index_add_(0, assign, h)
        full = counts > 0
        new[full] /= counts[full].unsqueeze(1).to(h.dtype)
        if (~full).any():
            far = dist.gather(1, assign.unsqueeze(1)).squeeze(1).argsort(descending=True)
            new[~full] = h[far[: int((~full).sum())]]
        centres = new
    return centres, torch.cdist(h, centres).argmin(1)


@torch.no_grad()
def proto_init(model, eps, device, seed, n_probe, iters):
    """Prototype initialisation of the Sender head (see the module docstring).  Returns a record."""
    gen_dev = torch.Generator(device=device).manual_seed(seed + 9001)
    gen_cpu = torch.Generator().manual_seed(seed + 9002)
    f = S.state_to_factors(S.sample_states(n_probe, device, gen_dev, distinct=True))
    x, _, _, _ = S.two_views(f, eps, gen_dev)
    net = copy.deepcopy(model.sender)
    net.train()
    h = net(x).double().cpu()
    V = model.vocab
    head = model.send_head
    w0, b0 = head.weight.detach().double().cpu(), head.bias.detach().double().cpu()
    old = h @ w0.T + b0
    used_before = int(torch.unique(old.argmax(1)).numel())
    centres, assign = kmeans_pp(h, V, gen_cpu, iters)
    raw = h @ centres.T - 0.5 * (centres ** 2).sum(1)
    alpha = float(old.std(dim=1).mean() / raw.std(dim=1).mean())
    head.weight.copy_((alpha * centres).to(head.weight.dtype).to(head.weight.device))
    head.bias.copy_((-0.5 * alpha * (centres ** 2).sum(1)).to(head.bias.dtype).to(head.bias.device))
    new = h @ head.weight.detach().double().cpu().T + head.bias.detach().double().cpu()
    agree = float((new.argmax(1) == assign).double().mean())
    return {"probe": n_probe, "iters": iters, "alpha": alpha, "used_before": used_before, "used_after": int(torch.unique(new.argmax(1)).numel()), "nearest_centre_agreement": agree,
            "logit_std_before": float(old.std(dim=1).mean()), "logit_std_after": float(new.std(dim=1).mean())}


@torch.no_grad()
def clean_codes(model, device):
    h = E.features(model.sender, S.clean(S.state_to_factors(torch.arange(S.N_STATES, device=device))))
    return model.symbols(h).cpu().numpy().astype(np.int16)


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
    p.add_argument("--revive_every", type=int, default=0, help="revive the symbols no training image used since the previous event, every N steps (0: never)")
    p.add_argument("--revive_until", type=int, default=0, help="no event after this step (0: until the step before the last)")
    p.add_argument("--revive_margin", type=float, default=0.5)
    p.add_argument("--revive_noise", type=float, default=0.05)
    p.add_argument("--revive_probe", type=int, default=1024)
    p.add_argument("--proto_init", type=int, default=0, help="1: set the Sender head to k-means prototypes of the initial features before the game")
    p.add_argument("--proto_probe", type=int, default=1024)
    p.add_argument("--proto_iters", type=int, default=25)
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
    assert not args.revive_every or args.mode == "discrete", "revival needs symbols"
    assert not args.proto_init or args.mode == "discrete", "prototypes need symbols"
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
    proto = proto_init(model, eps0, device, args.seed, args.proto_probe, args.proto_iters) if args.proto_init else {}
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
    revive_until = args.revive_until if args.revive_until > 0 else total - 1
    usage = torch.zeros(args.vocab if args.mode == "discrete" else 1, dtype=torch.long)
    revive_gen_dev = torch.Generator(device=device).manual_seed(args.seed + 777)
    revive_gen_cpu = torch.Generator().manual_seed(args.seed + 778)
    revive_log = []
    dynamics = [dict(step=0, **slim(E.evaluate(model, eps0, device, full=False, n=6000)))]
    codes_dyn = {"s0": clean_codes(model, device)} if args.mode == "discrete" else {}
    trace = torch.zeros(args.vocab if args.mode == "discrete" else 1, dtype=torch.long)
    util_trace = []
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
        h1 = model.sender(x1)
        loss, acc = model.loss(h1, model.receiver(x2))
        if args.mode == "discrete":
            with torch.no_grad():
                hard = torch.bincount(model.send_head(h1).argmax(-1), minlength=args.vocab).cpu()          # the hard symbols of this training batch
            trace += hard
            if args.revive_every:
                usage += hard
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        run_loss, run_acc = run_loss + loss.item(), run_acc + float(acc)
        if step % 100 == 0:
            rows.append([step, run_loss / 100, run_acc / 100, lr, round(time.time() - t0, 1)])
            if step % 500 == 0:
                print("step %5d  %5.1fs  loss=%.4f  acc=%.3f" % (step, time.time() - t0, run_loss / 100, run_acc / 100), flush=True)
            run_loss = run_acc = 0.0
        if step % 100 == 0 and args.mode == "discrete":
            p_ = trace[trace > 0].double() / trace.sum()
            util_trace.append({"step": step, "used": int((trace > 0).sum()), "perplexity": float(2 ** -(p_ * torch.log2(p_)).sum())})
            trace.zero_()
        if step in dyn:
            dynamics.append(dict(step=step, **slim(E.evaluate(model, eps, device, full=False, n=6000))))
            if args.mode == "discrete":
                codes_dyn["s%d" % step] = clean_codes(model, device)
        if step in grad_steps:
            gsig.append(grad_signal(model, eps, device, step))
        if args.reset_at and step == args.reset_at:
            reset_components(model, opt, RESET_SETS[args.reset], args, device)
            dynamics.append(dict(step=step, after_reset=True, **slim(E.evaluate(model, eps, device, full=False, n=6000))))
        if args.revive_every and step % args.revive_every == 0 and step <= revive_until:
            revive_log.append(revive_event(model, opt, usage, eps, device, revive_gen_dev, revive_gen_cpu, args, step))
            usage.zero_()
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
    rec["revival"] = {"every": args.revive_every, "until": revive_until if args.revive_every else 0, "margin": args.revive_margin, "noise": args.revive_noise, "probe": args.revive_probe,
                      "events": revive_log, "revived_total": sum(e["revived"] for e in revive_log)}
    rec["proto"] = proto
    rec["util_trace"] = util_trace
    if codes_dyn:
        np.savez_compressed(os.path.join(args.out, "codes_dyn.npz"), **codes_dyn)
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

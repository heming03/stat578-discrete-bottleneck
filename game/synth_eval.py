"""Evaluation of a game trained on the synthetic factorised world (synth_data.py).   Used by train_synth.py; can be run on a saved checkpoint:

    python synth_eval.py --ckpt runs_synth/<name>/game.pt          # -> runs_synth/<name>/eval.json

Because the generative factors are known, every statement is about named factors (shape = the class, colour, pos, scale, bg), on 20,000 fresh latent states rendered WITHOUT view noise:
  backbone   linear-probe accuracy and bits (log2 K - held-out cross-entropy / ln 2: the information a linear read-out can use, a lower bound for one probe family) of each factor
             from the frozen 128-d features of the Sender and of the Receiver; K is the number of values, every factor is uniform, so log2 K is its exact entropy
  word       (symbol channels and codes of at most 12 bits) the symbol the Sender sends at test time: entropy, symbols used, and the excess plug-in mutual information with every
             factor (bits, and as a fraction of the factor's entropy) -- the plug-in value minus its value after shuffling the factor
  message    linear-probe bits of each factor from the message vector the Receiver gets (every channel, the continuous one included)
  game       test-time accuracy and InfoNCE lower bound (bits, 128 candidates) on views made with the training sharing structure eps
Nothing here is the mutual information of a continuous variable; probe bits and InfoNCE values are lower bounds for one critic or one probe family.
"""
import argparse
import json
import math
import os

import numpy as np
import torch
import torch.nn.functional as F

import attr_lib as A
import synth_data as S

N_EVAL = 20000
EVAL_SEED = 777
PROBE_WD = (1e-4, 1e-3, 1e-2)


def eval_set(device, n=N_EVAL, seed=EVAL_SEED):
    g = torch.Generator(device=device).manual_seed(seed)
    f = S.state_to_factors(S.sample_states(n, device, g, distinct=False))
    return f, S.clean(f)


@torch.no_grad()
def features(net, x, bs=2000):
    net.eval()
    return torch.cat([net(x[i:i + bs]) for i in range(0, x.size(0), bs)]).float()


def probe_all(feat, f, iters=60):
    """Linear probes of all five factors at once: one multinomial logistic regression per factor on standardised features (the five problems are fitted together as one L-BFGS run, their
    losses add, so they stay independent), weight decay chosen per factor on the last fifth of the training part, accuracy and bits on the last quarter of the data.
    bits = log2 K - held-out cross-entropy / ln 2 (all factors are uniform, log2 K is the exact entropy); 'bits' is clipped at 0, 'bits_raw' is not."""
    feat, f = feat.detach().float().cpu(), f.cpu()              # tiny problems: on the CPU (many small GPU kernels are slow while another job shares the GPU)
    n = feat.size(0)
    n_tr = (3 * n) // 4
    nv = n_tr // 5
    mu, sd = feat[:n_tr].mean(0, keepdim=True), feat[:n_tr].std(0, keepdim=True) + 1e-6
    x = (feat - mu) / sd
    xa, xv, xt = x[:n_tr - nv], x[n_tr - nv:n_tr], x[n_tr:]
    ya, yv, yt = f[:n_tr - nv], f[n_tr - nv:n_tr], f[n_tr:]
    sizes = S.SIZE_LIST
    offs = [0]
    for k in sizes:
        offs.append(offs[-1] + k)

    def ce_blocks(logits, y):
        return [F.cross_entropy(logits[:, offs[j]:offs[j + 1]], y[:, j]) for j in range(len(sizes))]

    fits = []
    for wd in PROBE_WD:
        w = torch.zeros(x.size(1), offs[-1], device=x.device, requires_grad=True)
        b = torch.zeros(offs[-1], device=x.device, requires_grad=True)
        opt = torch.optim.LBFGS([w, b], lr=1.0, max_iter=iters, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            loss = sum(ce_blocks(xa @ w + b, ya)) + wd * (w ** 2).sum()
            loss.backward()
            return loss

        opt.step(closure)
        with torch.no_grad():
            val = [c.item() for c in ce_blocks(xv @ w + b, yv)]
            lt = xt @ w + b
            test = [c.item() for c in ce_blocks(lt, yt)]
            acc = [(lt[:, offs[j]:offs[j + 1]].argmax(1) == yt[:, j]).float().mean().item() for j in range(len(sizes))]
        fits.append((wd, val, test, acc))
    out = {}
    for j, name in enumerate(S.FACTORS):
        wd, val, test, acc = min(fits, key=lambda t: t[1][j])
        bits = math.log2(sizes[j]) - test[j] / math.log(2)
        out[name] = {"acc": acc[j], "bits": max(0.0, bits), "bits_raw": bits, "wd": wd}
    return out


def effective_rank(feat):
    x = feat - feat.mean(0, keepdim=True)
    s = torch.linalg.svdvals(x.double())
    p = s / s.sum()
    p = p[p > 0]
    return float(torch.exp(-(p * p.log()).sum()))


def word_codes(model, h):
    """Integer code per image of the test-time message and the number of possible codes, or (None, None) if the channel has no countable code (continuous, or more than 12 bits)."""
    if model.mode == "discrete" and model.n_symbols == 1:
        return model.symbols(h).cpu().long(), model.vocab
    if model.mode == "continuous" and model.quant != "none" and model.msg_dim <= 12:
        bits = model.codes(h).cpu().long()
        return (bits * (2 ** torch.arange(bits.size(1)))).sum(1), 2 ** bits.size(1)
    return None, None


def word_stats(codes, n_codes, f):
    counts = torch.bincount(codes, minlength=n_codes).double()
    p = counts / counts.sum()
    nz = p > 0
    h = float(-(p[nz] * torch.log2(p[nz])).sum())
    out = {"H": h, "eff_vocab": 2 ** h, "used": int(nz.sum()), "n_codes": n_codes, "mi": {}, "mi_frac": {}}
    fc = f.cpu()
    for j, name in enumerate(S.FACTORS):
        m = A.excess_mi_bits(codes, fc[:, j], n_codes, S.SIZES[name], n_perm=10)
        out["mi"][name] = m
        out["mi_frac"][name] = m / math.log2(S.SIZES[name])
    return out


@torch.no_grad()
def game_stats(model, eps, device, n_batches=40, batch=128, seed=991):
    model.eval()
    g = torch.Generator(device=device).manual_seed(seed)
    accs, bits = [], []
    tgt = torch.arange(batch, device=device)
    for _ in range(n_batches):
        f = S.state_to_factors(S.sample_states(batch, device, g, distinct=True))
        x1, x2, _, _ = S.two_views(f, eps, g)
        scores = model.scores(model.message(model.sender(x1), sample=False), model.receiver(x2))
        accs.append((scores.argmax(1) == tgt).float().mean().item())
        bits.append(A.infonce_bits(scores, tgt).mean().item())
    return {"acc": float(np.mean(accs)), "bits_128": float(np.mean(bits))}


def evaluate(model, eps, device, full=True, n=N_EVAL):
    """Everything above for one model; full=False: the quick version used for the training dynamics (smaller eval set, no game statistics)."""
    model.eval()
    f, x = eval_set(device, n=n)
    with torch.no_grad():
        hs, hr = features(model.sender, x), features(model.receiver, x)
        msg = torch.cat([model.message(hs[i:i + 2000], sample=False) for i in range(0, n, 2000)]).float()
    rec = {"sender": probe_all(hs, f), "receiver": probe_all(hr, f), "message": probe_all(msg, f), "erank_sender": effective_rank(hs), "erank_receiver": effective_rank(hr)}
    codes, n_codes = word_codes(model, hs)
    if codes is not None:
        rec["word"] = word_stats(codes, n_codes, f)
    if full:
        rec["game"] = game_stats(model, eps, device)
    return rec


def main():
    from game import build_game, require_one_gpu
    from device import pick_device
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--device", default=None)
    args = p.parse_args()
    device = pick_device(args.device)
    require_one_gpu(device)
    ck = torch.load(args.ckpt, map_location=device)
    model = build_game(ck["cfg"]).to(device)
    model.load_state_dict(ck["model"])
    eps = ck["args"]["eps"]
    S.set_bg_contrast(ck["args"].get("bg_contrast", 1.0))
    rec = evaluate(model, eps, device)
    rec["eps"], rec["cross_view_information"] = eps, S.cross_view_information(eps)
    out = os.path.join(os.path.dirname(args.ckpt), "eval.json")
    json.dump(rec, open(out, "w"), indent=1)
    print("wrote", out)


if __name__ == "__main__":
    main()

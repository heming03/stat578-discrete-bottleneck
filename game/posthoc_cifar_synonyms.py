"""POST HOC, EXPLORATORY (2026-11-27): near-synonym symbols in trained CIFAR-10 words.  CPU only, needs the checkpoints (server):  python posthoc_cifar_synonyms.py RUN [RUN ...]

For every run, on the 10,000 clean test images: the gap between the two largest logits of the Sender head; the number of distinct argmax symbols (the count that metrics.csv and readouts.json call 'used'); and
tau-synonym groups: two used symbols are linked when their logits differ by less than tau on at least 90% of the images whose argmax is either of them; the groups are the connected components.  Also the entropy (bits)
of the symbol and of the group, and the cosine between the Receiver's embedding columns within and between groups.  No probe and no label enters; nothing is written but this printout.
"""
import json
import os
import sys

import numpy as np
import torch

from game import build_game
from train_game import load_test

HERE = os.path.dirname(os.path.abspath(__file__))
TAUS = (0.001, 0.01, 0.1)  # the groups did not change between these


@torch.no_grad()
def sender_features(model, x, bs=500):
    """Sender features in evaluation mode, float32 (no autocast), in float64."""
    model.sender.eval()
    return torch.cat([model.sender(x[i:i + bs]).float() for i in range(0, x.size(0), bs)]).double()


def entropy_bits(x):
    p = np.bincount(x) / x.size
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def groups(lg, am, used, tau, share=0.9):
    parent = {v: v for v in used}

    def find(v):
        while parent[v] != v:
            parent[v] = parent[parent[v]]
            v = parent[v]
        return v

    for i, u in enumerate(used):
        for v in used[i + 1:]:
            m = (am == u) | (am == v)
            if (np.abs(lg[m, u] - lg[m, v]) < tau).mean() >= share:
                parent[find(u)] = find(v)
    lab = {v: find(v) for v in used}
    ids = {r: j for j, r in enumerate(sorted(set(lab.values())))}
    return {v: ids[lab[v]] for v in used}


def main():
    torch.set_num_threads(4)
    x_test = None
    for run in sys.argv[1:]:
        ck = torch.load(os.path.join(HERE, "runs", run, "game.pt"), map_location="cpu")
        m = build_game(ck["cfg"])
        m.load_state_dict(ck["model"])
        m.eval()
        if x_test is None:
            x_test, _ = load_test("cifar10", ck["args"]["data"], "cpu")
        h = sender_features(m, x_test)
        w, b = m.send_head.weight.detach().double(), m.send_head.bias.detach().double()
        lg = (h @ w.T + b).numpy()
        am = lg.argmax(1)
        order = np.argsort(lg, 1)[:, -2:]
        rows_ = np.arange(lg.shape[0])
        gap = lg[rows_, order[:, 1]] - lg[rows_, order[:, 0]]
        second_used = np.isin(order[:, 0], np.unique(am))
        used = [int(v) for v in np.unique(am)]
        emb = torch.nn.functional.normalize(m.embed.weight.detach().double(), dim=0).numpy()
        cos = emb.T @ emb
        used_logits = lg[:, used]
        ug = np.sort(used_logits, 1)[:, -2:]
        gap_used = ug[:, 1] - ug[:, 0]
        line = "%-16s used %3d  H(symbol) %.2f bit  top1-top2 gap: median %.5f, share < 0.001: %.2f; the second is a used symbol for %.2f of images; gap among used symbols only: median %.4f, share < 0.02: %.2f" % (
            run, len(used), entropy_bits(am), float(np.median(gap)), float((gap < 0.001).mean()), float(second_used.mean()), float(np.median(gap_used)), float((gap_used < 0.02).mean()))
        print(line)
        for tau in TAUS:
            g = groups(lg, am, used, tau)
            ng = len(set(g.values()))
            gm = np.array([g[int(v)] for v in am])
            within = [cos[u, v] for i, u in enumerate(used) for v in used[i + 1:] if g[u] == g[v]]
            between = [cos[u, v] for i, u in enumerate(used) for v in used[i + 1:] if g[u] != g[v]]
            print("    tau %-5s: %3d groups, H(group) %.2f bit; embedding cosine within groups %s, between %s" % (
                tau, ng, entropy_bits(gm), "%.3f" % np.mean(within) if within else "-", "%.3f" % np.mean(between) if between else "-"))


if __name__ == "__main__":
    main()

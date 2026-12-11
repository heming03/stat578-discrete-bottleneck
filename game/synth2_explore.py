"""Post hoc (exploratory) readings of block E2.  The registered rules are in synth2_gate.py and are not changed by anything here.

    python synth2_explore.py [--root DIR] > runs_core/synth2_explore.txt

(1) per cell (V in {4, 8}) x (background contrast c): the factor with the largest share in the word, seed by seed, and the mean shares of the colour, the background and the position;
(2) the same at steps 300, 1,000, 2,500 and 6,000 (the early commitment): the number of seeds in which each factor has the largest share;
(3) the agreement of four predictors of that factor with the observed one, per contrast and in total: information only (the colour), visibility only (the largest initial variance share), the registered product
    predictor P1 = (cross-view information in bits) x (initial variance share), and P2, defined after block E1 and before the E2 results were read but not registered, = (initial variance share) x
    (1 - eps_j)^2, the squared agreement between the two views' indicators of the factor's value (the analogue of a cross-covariance eigenvalue; THEORY_NOTES.md section 3b).
"""
import argparse
import os
from collections import Counter

import numpy as np

import synth_data as S
from synth2_gate import CONTRASTS, SEEDS5, run_name, shares, top
from exchange_analysis import jload

HERE = os.path.dirname(os.path.abspath(__file__))
FACTORS = list(S.FACTORS)


def load(root, name):
    return jload(os.path.join(root, "runs_synth", name, "eval.json"))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=HERE)
    root = p.parse_args().root
    sh = shares(root)
    eps = S.CONDITIONS["colour_shared"]
    cvi = S.cross_view_information(eps)
    out = ["POST HOC READINGS OF BLOCK E2 (exploratory; the registered rules are in synth2_gate.py)", ""]
    out.append("(1) the factor with the largest share in the word, by seed (seeds 0-4), and mean shares")
    for V in (4, 8):
        for c in CONTRASTS:
            rs = [load(root, run_name(V, c, s)) for s in SEEDS5]
            if not all(rs):
                out.append("  V=%d c=%-5s incomplete" % (V, c))
                continue
            out.append("  V=%d c=%-5s top: %-28s mean phi colour %.2f  background %.2f  position %.2f  shape %.2f   game acc %.3f" % (
                V, c, " ".join("%s(%.2f)" % (top(r)[:3], r["word"]["mi_frac"][top(r)]) for r in rs), np.mean([r["word"]["mi_frac"]["colour"] for r in rs]), np.mean([r["word"]["mi_frac"]["bg"] for r in rs]),
                np.mean([r["word"]["mi_frac"]["pos"] for r in rs]), np.mean([r["word"]["mi_frac"]["shape"] for r in rs]), np.mean([r["game"]["acc"] for r in rs])))
    out.append("")
    out.append("(2) number of seeds (of 5) in which each factor has the largest share in the word, at several steps")
    for V in (4, 8):
        for c in CONTRASTS:
            rs = [load(root, run_name(V, c, s)) for s in SEEDS5]
            if not all(rs):
                continue
            parts = []
            for st in (300, 1000, 2500, 6000):
                cnt = Counter()
                for r in rs:
                    q = {d["step"]: d for d in r["dynamics"]}.get(st)
                    if q and "word" in q:
                        cnt[max(FACTORS, key=lambda f: q["word"]["mi_frac"][f])] += 1
                parts.append("step %d: %s" % (st, ", ".join("%s %d" % kv for kv in cnt.most_common())))
            out.append("  V=%d c=%-5s %s" % (V, c, " | ".join(parts)))
    out.append("")
    out.append("(3) agreement of the predictors with the observed top factor (cells V in {4, 8}, five seeds each)")
    tot = Counter()
    n_tot = 0
    for c in CONTRASTS:
        agree, n = Counter(), 0
        for V in (4, 8):
            for s in SEEDS5:
                r = load(root, run_name(V, c, s))
                share = sh.get((round(c, 4), s))
                if r is None or share is None:
                    continue
                obs = top(r)
                pred = {"information": max(FACTORS, key=lambda f: cvi[f]), "visibility": max(FACTORS, key=lambda f: share[f]),
                        "P1 product": max(FACTORS, key=lambda f: cvi[f] * share[f]), "P2 variance x agreement": max(FACTORS, key=lambda f: share[f] * (1 - eps[f]) ** 2)}
                n += 1
                for k, v in pred.items():
                    agree[k] += v == obs
        if n:
            out.append("  c=%-5s n=%2d  %s" % (c, n, "  ".join("%s %d" % (k, agree[k]) for k in ("information", "visibility", "P1 product", "P2 variance x agreement"))))
            tot.update(agree)
            n_tot += n
    if n_tot:
        out.append("  total  n=%2d  %s" % (n_tot, "  ".join("%s %d" % (k, tot[k]) for k in ("information", "visibility", "P1 product", "P2 variance x agreement"))))
    # (4) the data-level predictor, defined AFTER the E2 results were seen (post hoc): information x the factor's share of the PIXEL variance over the 5,184 states
    import torch
    f_all = S.state_to_factors(torch.arange(S.N_STATES))

    def pixel_shares(c):
        S.set_bg_contrast(c)
        try:
            x = torch.cat([S.clean(f_all[i:i + 512]) for i in range(0, S.N_STATES, 512)]).reshape(S.N_STATES, -1).double()
        finally:
            S.set_bg_contrast(1.0)
        mu = x.mean(0)
        tot = float(((x - mu) ** 2).sum())
        return {name: sum(int((f_all[:, j] == v).sum()) * float(((x[f_all[:, j] == v].mean(0) - mu) ** 2).sum()) for v in range(S.SIZE_LIST[j])) / tot for j, name in enumerate(FACTORS)}

    out.append("")
    out.append("(4) POST HOC data-level predictor: cross-view information x share of the pixel variance (independent of the network and of the seed); agreement with the observed top factor")
    tot = Counter()
    n_tot = 0
    for V in (4, 8):
        for c in CONTRASTS:
            ps = pixel_shares(c)
            pred = {"information": max(FACTORS, key=lambda f: cvi[f]), "visibility": max(FACTORS, key=lambda f: ps[f]), "data-level product": max(FACTORS, key=lambda f: cvi[f] * ps[f])}
            sc = sorted(((cvi[f] * ps[f], f) for f in FACTORS), reverse=True)
            rs = [load(root, run_name(V, c, s)) for s in SEEDS5]
            if not all(rs):
                continue
            agree = {k: sum(v == top(r) for r in rs) for k, v in pred.items()}
            tot.update({"V%d %s" % (V, k): a for k, a in agree.items()})
            out.append("  V=%d c=%-5s pixel shares colour %.3f bg %.3f (ratio %5.1f); product winner %-6s (top/second %.2f)  agreement of 5: %s" % (
                V, c, ps["colour"], ps["bg"], ps["bg"] / ps["colour"], pred["data-level product"], sc[0][0] / sc[1][0], "  ".join("%s %d" % kv for kv in agree.items())))
    for V in (4, 8):
        out.append("  total V=%d (25 runs): %s" % (V, "  ".join("%s %d" % (k, tot["V%d %s" % (V, k)]) for k in ("information", "visibility", "data-level product"))))
    # world W2 (colour shared): what the data-level product would predict at c = 1
    eps2 = S.CONDITIONS["w2_colour_shared"]
    cvi2 = S.cross_view_information(eps2)
    ps1 = pixel_shares(1.0)
    prod2 = {f: cvi2[f] * ps1[f] for f in FACTORS}
    w2 = [load(root, "syn2_w2cs_V%d_s%d" % (V, s_)) for V in (4, 8) for s_ in range(3)]
    if all(w2):
        out.append("  W2 colour shared, c = 1: data-level product bg %.3f, colour %.3f (predicted winner %s); observed top factor in the six runs (V = 4: 3 seeds, V = 8: 3 seeds): %s" % (
            prod2["bg"], prod2["colour"], max(FACTORS, key=lambda f: prod2[f]), " ".join(top(r)[:3] for r in w2)))
    print("\n".join(out))


if __name__ == "__main__":
    main()

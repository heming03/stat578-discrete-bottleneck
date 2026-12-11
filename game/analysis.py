"""Tables and figures for a sweep.   python analysis.py runs            (-> runs/analysis/, runs/analysis_c100/)

Reads <runs>/<name>/readouts.json and metrics.csv.  Run names (see make_jobs.py):
  floor_s<seed>  cont_s<seed>  V<v>_s<seed>            the untrained backbones, the continuous control, the main recipe
  V<v>_N<n>_s<seed>                                    N candidates instead of 128 (the N-shift)
  bigV<v>_s<seed>                                      the main recipe at V = 8192, 65536 (beyond the sweep)
  contk<k>_s<seed>                                     a continuous message of k dimensions (rank-matched control)
  quantk<k>_s<seed>                                    the same message cut to k bits (the quantised-message control)
  sigk<k>_s<seed>                                      k bits trained with the symbol recipe (softmax gradient + balance loss)
  sigk<k>_nobal_s<seed>, quantk<k>_bal_s<seed>         the other two cells: softmax gradient without balance, identity with it
  clipk<k>_s<seed>                                     k bits with the clipped identity gradient
  embk<k>_s<seed>, emblk<k>_s<seed>                    the bits of sigk<k>, read by the Receiver through a learned MLP (linear)
                                                       map to 128 dimensions, as a symbol is
  msym<m>x<v>_s<seed>                                  a message of m symbols of v values each
  crop_<any of the above>                              crop and flip only as augmentation (kinds are named crop_<kind>)
  V<v>_{nobal,mlp,relaxed,relaxedbal,e200}_s<seed>, V<v>_bal<w>_s<seed>, cont_e200_s<seed>   ablation arms
  c100_<any of the above>                              the same on CIFAR-100
Writes results.csv and the figures into <runs>/analysis[_c100]/ and prints the tables.  Every readout is also rescaled
between the untrained backbone (0) and the continuous-message control (1), seed by seed; V50 is the vocabulary size
(log-interpolated) at which the rescaled readout first reaches 0.5, which says WHERE along the sweep the backbone
catches up with the control.
"""
import csv
import glob
import json
import math
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import capacity

READOUTS = {                       # name -> how to read it from one backbone's record
    "linear": lambda r: r["linear"]["acc"],
    "mlp": lambda r: r["mlp"]["acc"],
    "knn": lambda r: r["knn"],
    "knn_std": lambda r: r["knn_std"],
    "eff_rank": lambda r: r["eff_rank"],
    "color_r2": lambda r: r["color_r2"],
    "nats_linear": lambda r: r["linear"]["nats"],
    "nats_mlp": lambda r: r["mlp"]["nats"],
}
BACKBONES = ("sender", "receiver")
SEED_COLORS = ("tab:blue", "tab:orange", "tab:green", "tab:red", "tab:purple", "tab:brown")
ARM_LABELS = {"V": "main recipe", "nobal": "no balance loss", "mlp": "MLP head", "relaxed": "relaxed (leaky)",
              "relaxedbal": "relaxed + balance", "e200": "200 epochs"}


def parse_name(name):
    """Run directory name -> dict(kind, seed, V, N, k, w, dataset), or None.  A 'c100_' prefix marks CIFAR-100."""
    dataset, aug = "cifar10", "full"
    if name.startswith("c100_"):
        dataset, name = "cifar100", name[len("c100_"):]
    if name.startswith("crop_"):                                   # crop and flip only: a separate family of kinds, crop_<kind>
        aug, name = "crop", name[len("crop_"):]
    table = (
        (r"(?:floor|untrained)_s(\d+)", lambda m: dict(kind="floor", seed=int(m[1]))),
        (r"cont_s(\d+)", lambda m: dict(kind="cont", seed=int(m[1]))),
        (r"cont_e200_s(\d+)", lambda m: dict(kind="cont_e200", seed=int(m[1]))),
        (r"sigk(\d+)_e200_s(\d+)", lambda m: dict(kind="sigk_e200", k=int(m[1]), seed=int(m[2]))),
        (r"contk(\d+)_s(\d+)", lambda m: dict(kind="contk", k=int(m[1]), seed=int(m[2]))),
        (r"quantk(\d+)_s(\d+)", lambda m: dict(kind="quantk", k=int(m[1]), seed=int(m[2]))),
        (r"sigk(\d+)_s(\d+)", lambda m: dict(kind="sigk", k=int(m[1]), seed=int(m[2]))),
        (r"clipk(\d+)_s(\d+)", lambda m: dict(kind="clipk", k=int(m[1]), seed=int(m[2]))),
        (r"embk(\d+)_s(\d+)", lambda m: dict(kind="embk", k=int(m[1]), seed=int(m[2]))),
        (r"emblk(\d+)_s(\d+)", lambda m: dict(kind="emblk", k=int(m[1]), seed=int(m[2]))),
        (r"msym(\d+)x(\d+)_s(\d+)", lambda m: dict(kind="msym", m=int(m[1]), V=int(m[2]), seed=int(m[3]))),
        (r"sigk(\d+)_nobal_s(\d+)", lambda m: dict(kind="signobal", k=int(m[1]), seed=int(m[2]))),
        (r"quantk(\d+)_bal_s(\d+)", lambda m: dict(kind="quantbal", k=int(m[1]), seed=int(m[2]))),
        (r"V(\d+)_s(\d+)", lambda m: dict(kind="V", V=int(m[1]), seed=int(m[2]))),
        (r"bigV(\d+)_s(\d+)", lambda m: dict(kind="bigV", V=int(m[1]), seed=int(m[2]))),
        (r"V(\d+)_N(\d+)_s(\d+)", lambda m: dict(kind="Vn", V=int(m[1]), N=int(m[2]), seed=int(m[3]))),
        (r"V(\d+)_(nobal|mlp|relaxed|relaxedbal|e200)_s(\d+)", lambda m: dict(kind=m[2], V=int(m[1]), seed=int(m[3]))),
        (r"V(\d+)_bal([0-9.]+)_s(\d+)", lambda m: dict(kind="bal", V=int(m[1]), w=float(m[2]), seed=int(m[3]))),
    )
    for pattern, make in table:
        m = re.fullmatch(pattern, name)
        if m:
            info = dict(V=None, N=128, k=None, w=None, m=None)
            info.update(make(m))
            info["dataset"], info["aug"] = dataset, aug
            if aug != "full":
                info["kind"] = aug + "_" + info["kind"]
            return info
    return None


def load_runs(root):
    runs = []
    for path in sorted(glob.glob(os.path.join(root, "*", "readouts.json"))):
        d = os.path.dirname(path)
        name = os.path.basename(d)
        info = parse_name(name)
        if info is None:
            continue
        with open(path) as f:
            rec = json.load(f)
        game, hours = None, 0.0
        if os.path.exists(os.path.join(d, "metrics.csv")):
            with open(os.path.join(d, "metrics.csv"), newline="") as f:
                epochs = list(csv.DictReader(f))
            done = [r for r in epochs if r["test_acc"] != ""]
            game = done[-1] if done else None
            hours = sum(float(r["sec"]) for r in epochs if r.get("sec")) / 3600.0      # training time of the run
        bits = None                                                     # bitstats.py, for the bit messages
        if os.path.exists(os.path.join(d, "bitstats.json")):
            with open(os.path.join(d, "bitstats.json")) as f:
                bits = json.load(f)
        syms = None                                                     # bitstats.py, for messages of several symbols
        if os.path.exists(os.path.join(d, "symstats.json")):
            with open(os.path.join(d, "symstats.json")) as f:
                syms = json.load(f)
        sym_ent = None                                                  # bitstats.py, for messages of one symbol
        if os.path.exists(os.path.join(d, "symbol_entropy.json")):
            with open(os.path.join(d, "symbol_entropy.json")) as f:
                sym_ent = json.load(f)
        info.update(name=name, rec=rec, game=game, hours=hours, bits=bits, syms=syms, sym_ent=sym_ent,
                    C=int(rec.get("classes", 100 if info["dataset"] == "cifar100" else 10)))
        runs.append(info)
    return runs


def pick(runs, kind):
    return {r["seed"]: r for r in runs if r["kind"] == kind}


def value(run, who, key):
    return READOUTS[key](run["rec"][who])


def v50(points):
    """points: [(V, score)] sorted by V.  First V (log-interpolated) where the score reaches 0.5."""
    if not points:
        return None
    if points[0][1] >= 0.5:
        return "<%d" % points[0][0]
    for (v0, s0), (v1, s1) in zip(points, points[1:]):
        if s0 < 0.5 <= s1:
            t = (0.5 - s0) / (s1 - s0)
            return "%.0f" % math.exp(math.log(v0) + t * (math.log(v1) - math.log(v0)))
    return ">%d" % points[-1][0]


def by_v(runs):
    out = {}
    for r in runs:
        if r["kind"] == "V":
            out.setdefault(r["V"], []).append(r)
    return dict(sorted(out.items()))


def mean_over(rs, fn):
    xs = [fn(r) for r in rs]
    return float(np.mean(xs)) if xs else float("nan")


def class_count(runs):
    return runs[0]["C"] if runs else 10


def style_axis(ax, vocabs, title, ylabel):
    ax.set_xscale("log", base=2)
    ax.set_xticks(vocabs)
    ax.set_xticklabels([str(v) for v in vocabs], fontsize=8)
    ax.set_xlabel("vocabulary size V")
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=10)
    ax.grid(alpha=0.25)


def panel(ax, runs, who, key, title, ylabel, scale=1.0):
    """One readout against V: a dot per seed, a line through the means, floor and control as dashed lines."""
    vs = by_v(runs)
    xs = list(vs)
    for i, seed in enumerate(sorted({r["seed"] for r in runs if r["kind"] == "V"})):
        pts = [(v, value(r, who, key) * scale) for v, rs in vs.items() for r in rs if r["seed"] == seed]
        ax.plot(*zip(*pts), "o", color=SEED_COLORS[i % len(SEED_COLORS)], ms=4, alpha=0.8, label="seed %d" % seed)
    ax.plot(xs, [mean_over(rs, lambda r: value(r, who, key) * scale) for rs in vs.values()], "-", color="gray", lw=1)
    for kind, ls, label in (("floor", ":", "untrained"), ("cont", "--", "continuous control")):
        ref = [value(r, who, key) * scale for r in runs if r["kind"] == kind]
        if ref:
            ax.axhline(np.mean(ref), color="black", ls=ls, lw=1, label=label)
    style_axis(ax, xs, title, ylabel)


def figure_readouts(runs, path):
    """The Sender's three readouts against V in <path>; the Receiver's in fig1b_receiver.png beside it."""
    for who, out in (("sender", path), ("receiver", path.replace("fig1_readouts", "fig1b_receiver"))):
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
        for col, (key, name) in enumerate((("linear", "linear probe"), ("mlp", "MLP probe"), ("knn", "k-NN"))):
            panel(axes[col], runs, who, key, "%s backbone: %s" % (who, name), "test accuracy (%)", 100.0)
        axes[0].legend(fontsize=6.5, ncol=2, loc="lower right")
        fig.tight_layout()
        fig.savefig(out, dpi=150)
        plt.close(fig)


def figure_geometry(runs, path):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    panel(axes[0], runs, "sender", "eff_rank", "Sender: effective rank of the backbone", "effective rank")
    panel(axes[1], runs, "sender", "color_r2", "Sender: linear R^2 of mean RGB", "R^2")
    vs = by_v(runs)
    xs = list(vs)
    gap = lambda r, who: 100 * (value(r, who, "mlp") - value(r, who, "linear"))
    for who, color in (("sender", "tab:blue"), ("receiver", "tab:orange")):
        axes[2].plot(xs, [mean_over(rs, lambda r: gap(r, who)) for rs in vs.values()], "o-", color=color, label=who)
    for kind, ls in (("floor", ":"), ("cont", "--")):
        ref = [gap(r, "sender") for r in runs if r["kind"] == kind]
        if ref:
            axes[2].axhline(np.mean(ref), color="black", ls=ls, lw=1, label="Sender, " + ("untrained" if kind == "floor" else "control"))
    axes[2].axhline(0, color="gray", lw=0.5)
    axes[2].legend(fontsize=7)
    style_axis(axes[2], xs, "MLP minus linear accuracy", "points")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def figure_information(runs, path):
    vs = by_v(runs)
    xs = list(vs)
    c = class_count(runs)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    ax = axes[0]
    ax.plot(xs, [capacity.label_cap(v, c) for v in xs], "k-", lw=1, label="cap min(log V, log C)")
    sym = [mean_over(rs, lambda r: r["rec"]["symbol"]["nats"]) if "symbol" in rs[0]["rec"] else float("nan") for rs in vs.values()]
    ax.plot(xs, sym, "s-", color="tab:red", label="symbol, I(M;Y)")
    for key, color, label in (("nats_linear", "tab:blue", "Sender, linear"), ("nats_mlp", "tab:cyan", "Sender, MLP")):
        ax.plot(xs, [mean_over(rs, lambda r: value(r, "sender", key)) for rs in vs.values()], "o-", color=color, label=label)
    for kind, ls in (("floor", ":"), ("cont", "--")):
        ref = [value(r, "sender", "nats_mlp") for r in runs if r["kind"] == kind]
        if ref:
            ax.axhline(np.mean(ref), color="black", ls=ls, lw=1, label="Sender MLP, " + ("untrained" if kind == "floor" else "control"))
    ax.axhline(math.log(c), color="gray", lw=0.5)
    style_axis(ax, xs, "class information in nats (log C = %.2f)" % math.log(c), "nats")
    ax.legend(fontsize=7)
    ax = axes[1]
    games = {v: [r for r in rs if r["game"] and r["game"].get("A_V")] for v, rs in vs.items()}
    games = {v: rs for v, rs in games.items() if rs}
    gx = list(games)
    ax.plot(gx, [mean_over(rs, lambda r: float(r["game"]["A_V"])) for rs in games.values()], "k-", label="A(V, N)")
    ax.plot(gx, [mean_over(rs, lambda r: float(r["game"]["A_phat"])) for rs in games.values()], "s-", color="tab:red", label="A(p_hat, N): its own symbol usage")
    ax.plot(gx, [mean_over(rs, lambda r: float(r["game"]["test_acc"])) for rs in games.values()], "o-", color="tab:blue", label="Receiver accuracy")
    style_axis(ax, gx or xs, "the game (N = 128)", "accuracy")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def results_table(runs, path):
    rows = []
    for r in runs:
        row = {"run": r["name"], "kind": r["kind"], "dataset": r["dataset"], "V": r["V"] or "", "N": r["N"],
               "k": r["k"] or "", "w": r["w"] if r["w"] is not None else "", "seed": r["seed"],
               "m": r["m"] or "", "aug": r.get("aug", "full"), "train_hours": round(r["hours"], 3)}
        if r["game"]:
            row.update({k: r["game"][k] for k in ("train_acc", "test_acc", "A_V", "A_phat", "eta", "exp_H", "used", "H_pol")
                        if k in r["game"]})
        for who in BACKBONES:
            for key in READOUTS:
                row["%s_%s" % (who, key)] = value(r, who, key)
        if "symbol" in r["rec"]:
            row.update({"symbol_" + k: v for k, v in r["rec"]["symbol"].items()})
        if r.get("bits"):
            row.update({"bits_" + k: r["bits"][k] for k in ("dead_bits", "mean_bit_entropy", "sum_bit_entropy", "eff_bits",
                                                              "mean_abs_corr", "distinct_codes")})
            row["bits_pair_nmi"] = r["bits"].get("pair_nmi")
        if r.get("syms"):
            row.update({"syms_" + k: r["syms"][k] for k in ("mean_entropy_bits", "balance", "sum_entropy_bits", "pair_nmi",
                                                             "distinct_codes")})
        rows.append(row)
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def print_summary(runs):
    floor, cont = pick(runs, "floor"), pick(runs, "cont")
    print("%-9s %-8s %5s %5s | %-24s | %-24s" % ("", "", "", "", "Sender: lin  mlp  knn  rank", "Receiver: lin  mlp  knn  rank"))

    def line(label, rs, game):
        cells = []
        for who in BACKBONES:
            cells.append("%5.1f %5.1f %5.1f %5.1f" % (100 * mean_over(rs, lambda r: value(r, who, "linear")),
                                                    100 * mean_over(rs, lambda r: value(r, who, "mlp")),
                                                    100 * mean_over(rs, lambda r: value(r, who, "knn")),
                                                    mean_over(rs, lambda r: value(r, who, "eff_rank"))))
        extra = ""
        if game:
            extra = " %5.3f %5.3f %5.1f" % (mean_over(rs, lambda r: float(r["game"]["test_acc"])),
                                             mean_over(rs, lambda r: float(r["game"]["A_phat"])),
                                             mean_over(rs, lambda r: float(r["game"]["exp_H"])))
        print("%-9s | %s | %s |%s  (n=%d)" % (label, cells[0], cells[1], extra, len(rs)))

    print("(columns after the bars, discrete runs only: test_acc, A(p_hat,N), exp(H))")
    if floor:
        line("untrained", list(floor.values()), False)
    for v, rs in by_v(runs).items():
        line("V=%d" % v, rs, all(r["game"] and r["game"].get("A_phat") for r in rs))
    if cont:
        line("control", list(cont.values()), False)
    print()
    for who in BACKBONES:
        for key in ("linear", "mlp", "knn", "eff_rank"):
            cells = []
            for seed in sorted(floor.keys() & cont.keys()):
                lo, hi = value(floor[seed], who, key), value(cont[seed], who, key)
                pts = [(v, (value(r, who, key) - lo) / (hi - lo)) for v, rs in by_v(runs).items()
                       for r in rs if r["seed"] == seed and abs(hi - lo) > 1e-9]
                cells.append("s%d:%s" % (seed, v50(pts)))
            print("%-8s %-9s V50  %s" % (who, key, "  ".join(cells)))


def average_ranks(x):
    x = np.asarray(x, dtype=float)
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x))
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and x[order[j + 1]] == x[order[i]]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0
        i = j + 1
    return ranks


def pearson(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def predictors(run):
    """The candidate explanatory variables of one discrete run."""
    v, n, c = run["V"], run["N"], run["C"]
    h = math.log(float(run["game"]["exp_H"]))
    return {
        "log V (raw information, nominal)": math.log(v),
        "semantic min(log V, log C), nominal": capacity.label_cap(v, c),
        "semantic min(H, log C), realised": min(h, math.log(c)),
        "discrimination A(V,N), nominal": capacity.uniform_bound(v, n),
        "discrimination A(p_hat,N), realised": float(run["game"]["A_phat"]),
        "log effective vocabulary H, realised": h,
    }


def discrete_runs(runs):
    return [r for r in runs if r["kind"] == "V" and r["game"] and r["game"].get("exp_H")]


def print_predictors(runs):
    disc = discrete_runs(runs)
    if len(disc) < 4:
        return
    cols = [("sender", "linear"), ("sender", "mlp"), ("sender", "knn"), ("receiver", "linear")]
    print("\nOne channel quantity against each readout, all %d discrete runs: Pearson R^2 (Spearman rho)" % len(disc))
    print("%-40s" % "" + "".join("%-22s" % ("%s %s" % c) for c in cols))
    for name in predictors(disc[0]):
        cells = []
        for who, key in cols:
            x = [predictors(r)[name] for r in disc]
            y = [value(r, who, key) for r in disc]
            cells.append("%.2f (%.2f)" % (pearson(x, y) ** 2, pearson(average_ranks(x), average_ranks(y))))
        print("%-40s" % name + "".join("%-22s" % c for c in cells))


def print_rising(runs):
    vs = by_v(runs)
    c = class_count(runs)
    below = [v for v in vs if v <= c]
    if not below or max(vs) <= max(below):
        return
    low, high = max(below), max(vs)               # the vocabulary at which the semantic cap has saturated, and the largest
    print("\nDo the readouts keep rising past V = %d (the largest V in the sweep up to C = %d)?  Accuracy points,"
          " V = %d minus V = %d, per seed; in brackets the seed-to-seed range at V = %d and at V = %d"
          % (low, c, high, low, low, high))
    for who in BACKBONES:
        for key in ("linear", "mlp", "knn"):
            seeds = sorted({r["seed"] for r in vs[low]} & {r["seed"] for r in vs[high]})
            diffs = ["%+.1f" % (100 * (value(next(r for r in vs[high] if r["seed"] == s), who, key)
                                        - value(next(r for r in vs[low] if r["seed"] == s), who, key))) for s in seeds]
            spread = lambda v: 100 * (max(value(r, who, key) for r in vs[v]) - min(value(r, who, key) for r in vs[v]))
            print("  %-8s %-7s %s   (%.1f, %.1f)" % (who, key, "  ".join(diffs), spread(low), spread(high)))


def nshift_cells(runs):
    cells = {}                                                   # (V, N) -> {seed: run}
    for r in runs:
        if r["kind"] in ("V", "Vn"):
            cells.setdefault((r["V"], r["N"]), {})[r["seed"]] = r
    return cells


def print_nshift(runs):
    if not any(r["kind"] == "Vn" for r in runs):
        return
    cells = nshift_cells(runs)
    ns = sorted({n for _, n in cells})
    vs = sorted({v for (v, n) in cells if n != 128})
    print("\nN-shift: readout at the same V for N candidates (mean over the seeds available; n in brackets)")
    for who, key in (("sender", "linear"), ("sender", "mlp"), ("sender", "knn"), ("receiver", "linear")):
        print("  %-8s %-7s   V   %s" % (who, key, "   ".join("N=%-6d" % n for n in ns)))
        for v in vs:
            row = []
            for n in ns:
                rs = list(cells.get((v, n), {}).values())
                row.append("%5.1f(%d)" % (100 * mean_over(rs, lambda r: value(r, who, key)), len(rs)) if rs else "   -    ")
            print("                       %5d  %s" % (v, "  ".join(row)))
    err = {"same V": [], "same V/N": []}
    print("  prediction errors of the Sender's linear probe, seed by seed (accuracy points)")
    for (v, n), by_seed in sorted(cells.items()):
        if n == 128:
            continue
        for seed, r in sorted(by_seed.items()):
            same, ratio = cells.get((v, 128), {}).get(seed), cells.get((v * 128 // n, 128), {}).get(seed)
            if same is None or ratio is None:
                continue
            x = 100 * value(r, "sender", "linear")
            e_same, e_ratio = abs(x - 100 * value(same, "sender", "linear")), abs(x - 100 * value(ratio, "sender", "linear"))
            err["same V"].append(e_same)
            err["same V/N"].append(e_ratio)
            print("    V=%-5d N=%-3d seed %d: same-V error %5.1f   same-V/N error %5.1f" % (v, n, seed, e_same, e_ratio))
    if err["same V"]:
        print("  mean absolute error over %d comparisons: same V %.2f, same V/N %.2f"
              % (len(err["same V"]), np.mean(err["same V"]), np.mean(err["same V/N"])))


def print_relaxed(runs):
    leaky = sorted((r for r in runs if r["kind"] == "relaxed"), key=lambda r: (r["V"], r["seed"]))
    if not leaky:
        return
    main = {(r["V"], r["seed"]): r for r in runs if r["kind"] == "V"}
    print("\nThe relaxed (leaky) channel against the hard recipe, same V and seed")
    for r in leaky:
        h, g = main.get((r["V"], r["seed"])), r["game"]
        print("  V=%-5d seed %d relaxed: train acc %.1f%%, hard-symbol test acc %.1f%%, eff. vocab %.0f | Sender linear %.1f"
              " (hard recipe %s) | knn %.1f (%s)" % (
                  r["V"], r["seed"], 100 * float(g["train_acc"]), 100 * float(g["test_acc"]), float(g["exp_H"]),
                  100 * value(r, "sender", "linear"), "%.1f" % (100 * value(h, "sender", "linear")) if h else "-",
                  100 * value(r, "sender", "knn"), "%.1f" % (100 * value(h, "sender", "knn")) if h else "-"))


def arm_label(r):
    if r["kind"] == "bal":
        return "balance weight %g" % r["w"]
    return ARM_LABELS.get(r["kind"])


def print_arms(runs):
    arms = {}
    for r in runs:
        label = arm_label(r)
        if label:
            arms.setdefault(label, {}).setdefault(r["V"], []).append(r)
    if len(arms) < 2:
        return
    print("\nAblation arms, mean over seeds (n):   Sender linear  mlp  knn  rank  colourR2 | eff.vocab  test acc")
    order = [ARM_LABELS["V"]] + sorted(k for k in arms if k != ARM_LABELS["V"])
    for label in order:
        for v, rs in sorted(arms.get(label, {}).items()):
            games = [r for r in rs if r["game"] and r["game"].get("exp_H")]
            extra = "%6.0f %7.1f%%" % (mean_over(games, lambda r: float(r["game"]["exp_H"])),
                                       100 * mean_over(games, lambda r: float(r["game"]["test_acc"]))) if games else ""
            print("  %-22s V=%-5d (%d) %5.1f %5.1f %5.1f %5.1f %5.2f | %s" % (
                label, v, len(rs), 100 * mean_over(rs, lambda r: value(r, "sender", "linear")),
                100 * mean_over(rs, lambda r: value(r, "sender", "mlp")), 100 * mean_over(rs, lambda r: value(r, "sender", "knn")),
                mean_over(rs, lambda r: value(r, "sender", "eff_rank")), mean_over(rs, lambda r: value(r, "sender", "color_r2")), extra))


def print_contk(runs):
    ck = {}
    for r in runs:
        if r["kind"] == "contk":
            ck.setdefault(r["k"], []).append(r)
    if not ck:
        return
    main = by_v(runs)
    print("\nRank-matched control: a continuous message of k = V - 1 dimensions against the V-symbol channel"
          " (Sender: linear mlp knn rank colourR2)")
    cells = lambda rs: "%5.1f %5.1f %5.1f %5.1f %5.2f (n=%d)" % (
        100 * mean_over(rs, lambda r: value(r, "sender", "linear")), 100 * mean_over(rs, lambda r: value(r, "sender", "mlp")),
        100 * mean_over(rs, lambda r: value(r, "sender", "knn")), mean_over(rs, lambda r: value(r, "sender", "eff_rank")),
        mean_over(rs, lambda r: value(r, "sender", "color_r2")), len(rs))
    for k, rs in sorted(ck.items()):
        print("  k=%-3d continuous: %s" % (k, cells(rs)))
        if k + 1 in main:
            print("  V=%-3d symbols   : %s" % (k + 1, cells(main[k + 1])))
    cont = list(pick(runs, "cont").values())
    if cont:
        print("  128-d control   : %s" % cells(cont))


BIT_KINDS = (("quantk", "k bits, identity gradient"), ("quantbal", "k bits, identity gradient + balance"),
             ("clipk", "k bits, clipped identity gradient"),
             ("signobal", "k bits, softmax gradient"), ("sigk", "k bits, softmax gradient + balance"),
             ("embk", "k bits, softmax gradient + balance, MLP-embedded"),
             ("emblk", "k bits, softmax gradient + balance, linearly embedded"))
BIT_RUN_KINDS = tuple(kind for kind, _ in BIT_KINDS)


def quant_pairs(runs, kind):
    """k -> [(bit run of this kind, unquantised run of the same k and seed or None)], seeds in order.  k = 128 pairs with
    the continuous control, the other k with the rank-matched contk<k>."""
    partner = {(r["k"], r["seed"]): r for r in runs if r["kind"] == "contk"}
    partner.update({(128, r["seed"]): r for r in runs if r["kind"] == "cont"})
    out = {}
    for r in sorted((r for r in runs if r["kind"] == kind), key=lambda r: (r["k"], r["seed"])):
        # an embedded bit message has a 128-d scoring space: the k-dimensional continuous message is not its partner
        out.setdefault(r["k"], []).append((r, None if kind in ("embk", "emblk") else partner.get((r["k"], r["seed"]))))
    return out


def print_quantk(runs):
    if not any(r["kind"] in BIT_RUN_KINDS for r in runs):
        return
    main = by_v(runs)
    print("\nBit-message controls: the continuous message of k dimensions cut to k bits (2^k messages), two ways to train it."
          "\n  Sender: linear  mlp  knn  rank  colourR2 | eff. codes  game acc  ceiling A(p_hat, N) | independent bits  (n = seeds)")
    cells = lambda rs: "%5.1f %5.1f %5.1f %5.1f %5.2f (n=%d)" % (
        100 * mean_over(rs, lambda r: value(r, "sender", "linear")), 100 * mean_over(rs, lambda r: value(r, "sender", "mlp")),
        100 * mean_over(rs, lambda r: value(r, "sender", "knn")), mean_over(rs, lambda r: value(r, "sender", "eff_rank")),
        mean_over(rs, lambda r: value(r, "sender", "color_r2")), len(rs))
    for kind, label in BIT_KINDS:
        pairs = quant_pairs(runs, kind)
        for k, ps in pairs.items():
            qs = [q for q, _ in ps]
            games = [q for q in qs if q["game"] and q["game"].get("exp_H")]
            extra = "| %7.0f  %5.1f%%  %5.3f" % (mean_over(games, lambda r: float(r["game"]["exp_H"])),
                                                100 * mean_over(games, lambda r: float(r["game"]["test_acc"])),
                                                mean_over(games, lambda r: float(r["game"]["A_phat"]))) if games else ""
            stats = [q["bits"]["eff_bits"] for q in qs if q.get("bits")]
            if stats:
                extra += " | %6.1f of %d" % (float(np.mean(stats)), k)
            print("  %-8s k=%-3d %-38s: %s %s" % (kind, k, "(" + label + ")", cells(qs), extra))
            both = [(q, c) for q, c in ps if c is not None]
            if both:
                print("        unquantised, same seeds                    : %s" % cells([c for _, c in both]))
                diffs = ["s%d %+.1f" % (q["seed"], 100 * (value(q, "sender", "linear") - value(c, "sender", "linear"))) for q, c in both]
                print("        linear, bits - unquantised                 : %s" % "  ".join(diffs))
            for v in sorted(main):                                 # the symbol channel with the closest number of messages
                if abs(math.log2(v) - k) < 0.5 or (k > 11 and v == max(main)):
                    print("        V=%-4d symbols (%2d bits)                    : %s" % (v, round(math.log2(v)), cells(main[v])))


BIT_STYLE = {"symbols": ("o-", "tab:blue", "V symbols (x = log2 V)"),
             "quantk": ("s-", "tab:red", "k bits, identity gradient"),
             "sigk": ("D-", "tab:orange", "k bits, symbol recipe (softmax gradient + balance)")}


def figure_quant(runs, path):
    """The Sender's linear probe and k-NN against the capacity of the channel in bits: V symbols (log2 V bits, the main sweep
    and the extension to V = 8192, 65536), k bits trained with the symbol recipe or with the identity gradient, and the
    unquantised k-dimensional message they are cut from (unbounded capacity).  The two other cells of the 2 x 2 at k = 128
    (softmax without balance, identity with balance) fall on the dots of their row and are in the tables."""
    if not any(r["kind"] in BIT_RUN_KINDS for r in runs):
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9))
    vs = by_v(runs)
    big = {}
    for r in runs:
        if r["kind"] == "bigV":
            big.setdefault(r["V"], []).append(r)
    for ax, key, title in ((axes[0], "linear", "Sender linear probe"), (axes[1], "knn", "Sender k-NN")):
        pts = [(math.log2(v), 100 * mean_over(rs, lambda r: value(r, "sender", key))) for v, rs in vs.items()]
        marker, color, name = BIT_STYLE["symbols"]
        ax.plot(*zip(*pts), marker, color=color, label=name)
        if big:                                                       # one-hot symbols past 2^11, joined to the sweep
            bpts = [(math.log2(v), 100 * mean_over(rs, lambda r: value(r, "sender", key))) for v, rs in sorted(big.items())]
            ax.plot([pts[-1][0]] + [p[0] for p in bpts], [pts[-1][1]] + [p[1] for p in bpts], ":", color=color)
            ax.plot([p[0] for p in bpts], [p[1] for p in bpts], "o", color=color, mfc="white", mew=1.5, label="V = 8192, 65536 (extension)")
        partners = {}
        for kind in ("quantk", "sigk"):
            pairs = quant_pairs(runs, kind)
            if not pairs:
                continue
            marker, color, name = BIT_STYLE[kind]
            qpts = [(k, 100 * mean_over([q for q, _ in ps], lambda r: value(r, "sender", key))) for k, ps in pairs.items()]
            ax.plot(*zip(*qpts), marker, color=color, ms=7, label=name)
            for k, ps in pairs.items():                            # one dot per seed
                ax.plot([k] * len(ps), [100 * value(q, "sender", key) for q, _ in ps], ".", color=color, alpha=0.5)
                if kind == "sigk":
                    partners.setdefault(k, []).extend(c for _, c in ps if c is not None)
        cpts = [(k, 100 * mean_over(list({id(c): c for c in cs}.values()), lambda r: value(r, "sender", key)))
                for k, cs in sorted(partners.items()) if cs]
        if cpts:
            ax.plot(*zip(*cpts), "k*--", ms=9, label="k real numbers (unquantised)")
        for kind, ls, name in (("floor", ":", "untrained"), ("cont", "--", "128-d control")):
            ref = [100 * value(r, "sender", key) for r in runs if r["kind"] == kind]
            if ref:
                ax.axhline(np.mean(ref), color="gray", ls=ls, lw=1, label=name)
        ax.set_xscale("log", base=2)
        ax.set_xticks([2, 4, 8, 16, 32, 64, 128])
        ax.set_xticklabels(["2", "4", "8", "16", "32", "64", "128"])
        ax.set_xlabel("capacity of the channel in bits (log2 V for symbols; k for k bits)")
        ax.set_ylabel("%s (%%)" % title)
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.25)
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def used_bits(r):
    """The information the message actually carries on the 10,000 test images, in bits: log2 of the effective vocabulary for one
    symbol; the sum of the symbols' entropies for several symbols (the entropy of the message if they are independent);
    the sum of the bits' entropies for bits.  None where it was not measured (bitstats.py not run)."""
    if r.get("syms"):
        return float(r["syms"]["sum_entropy_bits"])
    if r.get("bits"):
        return float(r["bits"]["sum_bit_entropy"])
    g = r.get("game")
    if g and g.get("exp_H") and r["kind"] in ("V", "bigV", "bal"):
        return math.log2(float(g["exp_H"]))
    return None


def train_bits(r):
    """Entropy of the symbol in bits on the 50,000 clean training images (bitstats.py, symbol_entropy.json), or None.  The
    plug-in estimate from n images cannot exceed log2 n, so for V = 65536 the 10,000 test images understate it; the two agree
    to 0.06 bits for V <= 2048."""
    if r.get("sym_ent") and r["kind"] in ("V", "bigV", "bal"):
        return float(r["sym_ent"]["train"]["entropy_bits"])
    return None


USED_STYLE = (("V", "o-", "tab:blue", "one symbol, V = 4 ... 2048", None),
              ("sigk", "D-", "tab:orange", "k bits, symbol recipe", None),
              ("quantk", "s-", "tab:red", "k bits, identity gradient", None),
              ("clipk", "v-", "tab:purple", "k bits, clipped identity gradient", None),
              ("embk", "^-", "tab:brown", "k bits, symbol recipe, MLP-embedded", None),
              ("bal", "X", "tab:cyan", "one symbol, other balance weights", None),
              ("msym", "P", "tab:green", "m symbols (same 2^16 or 2^32 messages)", None))


MSYM_LABEL_OFFSET = {"2x256": (-9, 6), "4x16": (-2, -11), "8x4": (8, -11), "2x65536": (6, -11), "4x256": (-18, 6), "8x16": (14, 6)}


def figure_used(runs, path):
    """The Sender's linear probe and k-NN against the information the message actually carries (see used_bits), for every message
    format: one symbol (and V = 8192, 65536), k bits with two backward passes, m symbols.  Nominal capacity overstates what a
    one-hot symbol carries (V = 2048 nominally 11 bits, 7.8 used), so the formats are compared at equal information."""
    pool = [r for r in runs if r["kind"] in [k for k, *_ in USED_STYLE] + ["bigV"] and used_bits(r) is not None]
    if len({r["kind"] for r in pool}) < 2:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.0))
    for ax, key, title in ((axes[0], "linear", "Sender linear probe"), (axes[1], "knn", "Sender k-NN")):
        for kind, style, color, label, _ in USED_STYLE:
            groups = {}
            for r in pool:
                if r["kind"] == kind:
                    gkey = (r["V"], r["m"]) if kind == "msym" else ((r["V"], r["w"]) if kind == "bal" else (r["k"] if kind != "V" else r["V"]))
                    groups.setdefault(gkey, []).append(r)
            if not groups:
                continue
            pts = sorted((np.mean([used_bits(r) for r in rs]), 100 * mean_over(rs, lambda r: value(r, "sender", key)), g, rs)
                         for g, rs in groups.items())
            isolated = kind in ("msym", "bal")                       # points, not a curve
            ax.plot([p[0] for p in pts], [p[1] for p in pts], style, color=color, ms=9 if isolated else 7,
                    lw=1.5, label=label, ls="none" if isolated else "-")
            for x, y, g, rs in pts:                                  # one dot per seed
                ax.plot([used_bits(r) for r in rs], [100 * value(r, "sender", key) for r in rs], ".", color=color, alpha=0.35)
                if kind == "msym":
                    tag = "%dx%d" % (g[1], g[0])
                    ax.annotate(tag, (x, y), fontsize=6.5, xytext=MSYM_LABEL_OFFSET.get(tag, (3, -9)), textcoords="offset points",
                                color=color, ha="center")
        big = sorted(((used_bits(r), 100 * value(r, "sender", key)) for r in pool if r["kind"] == "bigV"))
        if big:
            ax.plot([b[0] for b in big], [b[1] for b in big], "o", color="tab:blue", mfc="white", mew=1.5, label="V = 8192, 65536")
        for r in pool:                                               # the same symbol, measured on 50,000 training images
            more = train_bits(r)
            if more is not None and more - used_bits(r) > 0.25:
                ax.annotate("", xy=(more, 100 * value(r, "sender", key)), xytext=(used_bits(r), 100 * value(r, "sender", key)),
                            arrowprops=dict(arrowstyle="-|>", color="0.3", lw=1.1, mutation_scale=7, shrinkA=3, shrinkB=0))
        for kind, ls, name in (("floor", ":", "untrained"), ("cont", "--", "128-d control")):
            ref = [100 * value(r, "sender", key) for r in runs if r["kind"] == kind]
            if ref:
                ax.axhline(np.mean(ref), color="gray", ls=ls, lw=1, label=name)
        ax.set_xscale("log", base=2)
        ax.set_xticks([2, 4, 8, 16, 32, 64, 128])
        ax.set_xticklabels(["2", "4", "8", "16", "32", "64", "128"])
        ax.set_xlabel("information the message carries on the test images (bits)")
        ax.set_ylabel("%s (%%)" % title)
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.25)
    from matplotlib.lines import Line2D
    handles, labels = axes[0].get_legend_handles_labels()
    handles.append(Line2D([0], [0], color="0.3", lw=1.1, marker=">", ms=4, markevery=[1]))
    labels.append("arrow: same run on 50,000 training images")
    axes[0].legend(handles, labels, fontsize=6.5)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def format_groups(runs, capacities=(16, 32)):
    """capacity in bits -> [(m, v0, runs)]: the same 2^k messages as m symbols of v0 values, from one symbol (m = 1, the main
    sweep or bigV) through the msym runs to k bits (m = k, sigk)."""
    out = {}
    for bits in capacities:
        rows = []
        one = [r for r in runs if r["kind"] in ("V", "bigV") and r["V"] == 2 ** bits]
        if one:
            rows.append((1, 2 ** bits, one))
        for r in runs:
            if r["kind"] == "msym" and r["m"] * math.log2(r["V"]) == bits:
                rows.append((r["m"], r["V"], [x for x in runs if x["kind"] == "msym" and x["m"] == r["m"] and x["V"] == r["V"]]))
        two = [r for r in runs if r["kind"] == "sigk" and r["k"] == bits]
        if two:
            rows.append((bits, 2, two))
        seen, uniq = set(), []
        for m, v0, rs in sorted(rows, key=lambda t: t[0]):
            if (m, v0) not in seen:
                seen.add((m, v0))
                uniq.append((m, v0, rs))
        if len(uniq) > 1:
            out[bits] = uniq
    return out


def symbol_redundancy(rs):
    """(balance, pair NMI) averaged over the runs of one message format: the entropy of each symbol as a share of log2 v, and
    the mean pairwise normalised mutual information of the symbols (bits.json for bit messages, symstats.json for several
    symbols).  None where bitstats.py has not been run or the statistic is not defined (one symbol, alphabets above 16)."""
    bal, nmi = [], []
    for r in rs:
        if r.get("syms"):
            bal.append(r["syms"]["balance"])
            if r["syms"].get("pair_nmi") is not None:
                nmi.append(r["syms"]["pair_nmi"])
        elif r.get("bits"):
            bal.append(r["bits"]["mean_bit_entropy"])
            if r["bits"].get("pair_nmi") is not None:
                nmi.append(r["bits"]["pair_nmi"])
    return (float(np.mean(bal)) if bal else None), (float(np.mean(nmi)) if nmi else None)


def print_msym(runs):
    groups = format_groups(runs)
    if not groups:
        return
    print("\nMessage format at fixed capacity: 2^k messages as m symbols of v values (main recipe on every symbol)"
          "\n  Sender: linear  mlp  knn  rank  colourR2 | eff. messages  game acc | symbol balance  pair NMI  (n = seeds)")
    for bits, rows in groups.items():
        for m, v0, rs in rows:
            games = [r for r in rs if r["game"] and r["game"].get("exp_H")]
            extra = "| %7.0f  %5.1f%%" % (mean_over(games, lambda r: float(r["game"]["exp_H"])),
                                         100 * mean_over(games, lambda r: float(r["game"]["test_acc"]))) if games else ""
            bal, nmi = symbol_redundancy(rs)
            if bal is not None:
                extra += " | %5.2f  %s" % (bal, "%6.3f" % nmi if nmi is not None else "   n/a")
            print("  %2d bits  m=%-2d x v=%-6d: %5.1f %5.1f %5.1f %5.1f %5.2f (n=%d) %s" % (
                bits, m, v0, 100 * mean_over(rs, lambda r: value(r, "sender", "linear")),
                100 * mean_over(rs, lambda r: value(r, "sender", "mlp")), 100 * mean_over(rs, lambda r: value(r, "sender", "knn")),
                mean_over(rs, lambda r: value(r, "sender", "eff_rank")), mean_over(rs, lambda r: value(r, "sender", "color_r2")),
                len(rs), extra))


def figure_msym(runs, path):
    groups = format_groups(runs)
    if not groups:
        return
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    colors = {16: "tab:blue", 32: "tab:orange"}
    for ax, key, title in ((axes[0], "linear", "Sender linear probe"), (axes[1], "knn", "Sender k-NN")):
        for bits, rows in groups.items():
            xs = [math.log2(m) for m, _, _ in rows]
            ax.plot(xs, [100 * mean_over(rs, lambda r: value(r, "sender", key)) for _, _, rs in rows], "o-", color=colors.get(bits),
                    label="%d bits" % bits)
            for (m, v0, rs), x in zip(rows, xs):
                ax.annotate("%dx%d" % (m, v0), (x, 100 * mean_over(rs, lambda r: value(r, "sender", key))), fontsize=6,
                            xytext=(2, 4), textcoords="offset points")
        for kind, ls, name in (("floor", ":", "untrained"), ("cont", "--", "control")):
            ref = [100 * value(r, "sender", key) for r in runs if r["kind"] == kind]
            if ref:
                ax.axhline(np.mean(ref), color="black", ls=ls, lw=1, label=name)
        ticks = sorted({math.log2(m) for rows in groups.values() for m, _, _ in rows})
        ax.set_xticks(ticks)
        ax.set_xticklabels([str(int(round(2 ** t))) for t in ticks])
        ax.set_xlabel("number of symbols m in the message (the same 2^k messages)")
        ax.set_ylabel("%s (%%)" % title)
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.25)
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


AUG_CHANNELS = (("V", dict(V=4), "V = 4"), ("V", dict(V=128), "V = 128"), ("V", dict(V=2048), "V = 2048"),
                ("sigk", dict(k=128), "128 bits"), ("cont", dict(), "continuous"))


def aug_pairs(runs):
    """[(label, [(full run, crop-only run of the same seed)])]: the augmentation changes, the channel and the seed do not."""
    out = []
    for kind, kw, label in AUG_CHANNELS:
        full = {r["seed"]: r for r in runs if r["kind"] == kind and all(r[k] == v for k, v in kw.items())}
        crop = {r["seed"]: r for r in runs if r["kind"] == "crop_" + kind and all(r[k] == v for k, v in kw.items())}
        pairs = [(full[s], crop[s]) for s in sorted(crop) if s in full]
        if pairs:
            out.append((label, pairs))
    return out


def print_aug(runs):
    pairs = aug_pairs(runs)
    if not pairs:
        return
    print("\nAugmentation x capacity: the full augmentation against crop and flip only, same seeds (Sender: linear knn colourR2 rank)")
    cells = lambda rs: "%5.1f %5.1f %5.2f %5.1f" % (100 * mean_over(rs, lambda r: value(r, "sender", "linear")),
                                                    100 * mean_over(rs, lambda r: value(r, "sender", "knn")),
                                                    mean_over(rs, lambda r: value(r, "sender", "color_r2")),
                                                    mean_over(rs, lambda r: value(r, "sender", "eff_rank")))
    for label, ps in pairs:
        full, crop = [a for a, _ in ps], [b for _, b in ps]
        d = ["s%d %+.1f" % (a["seed"], 100 * (value(b, "sender", "linear") - value(a, "sender", "linear"))) for a, b in ps]
        print("  %-11s full: %s | crop only: %s | linear crop-full: %s (n=%d)" % (label, cells(full), cells(crop), "  ".join(d), len(ps)))


def figure_aug(runs, path):
    pairs = aug_pairs(runs)
    if not pairs:
        return
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    xs = list(range(len(pairs)))
    for ax, key, title, scale in ((axes[0], "linear", "Sender linear probe (%)", 100), (axes[1], "color_r2", "Sender colour R^2", 1)):
        for j, (name, col, sel_) in enumerate((("full augmentation", "tab:blue", 0), ("crop and flip only", "tab:orange", 1))):
            ys = [scale * mean_over([p[sel_] for p in ps], lambda r: value(r, "sender", key)) for _, ps in pairs]
            ax.plot(xs, ys, "o-", color=col, label=name)
            for x, (_, ps) in zip(xs, pairs):
                ax.plot([x] * len(ps), [scale * value(p[sel_], "sender", key) for p in ps], ".", color=col, alpha=0.5)
        ax.set_xticks(xs)
        ax.set_xticklabels([label for label, _ in pairs], fontsize=8)
        ax.set_ylabel(title)
        ax.grid(alpha=0.25)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


HARD_STYLE = {                     # hard-channel runs: kind -> (marker, colour, label)
    "V": ("o", "tab:blue", "main recipe"), "Vn": ("^", "tab:orange", "N = 16, 32, 64"),
    "nobal": ("s", "tab:brown", "no balance loss"), "bal": ("D", "tab:purple", "balance 0.003 / 0.03"),
    "mlp": ("P", "tab:green", "MLP head")}


def figure_capacity(runs, path):
    """The Sender's linear probe against three summaries of the channel, one dot per hard-channel run of every arm."""
    hard = [r for r in runs if r["kind"] in HARD_STYLE and r["game"] and r["game"].get("exp_H")]
    if not hard:
        return
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    xs = (("semantic cap, realised: min(H, log C) (nats)", lambda r: predictors(r)["semantic min(H, log C), realised"]),
          ("discrimination ceiling, realised: A(p_hat, N)", lambda r: float(r["game"]["A_phat"])),
          ("log effective vocabulary H (nats)", lambda r: math.log(float(r["game"]["exp_H"]))))
    for ax, (label, fx) in zip(axes, xs):
        for kind, (marker, color, name) in HARD_STYLE.items():
            pts = [(fx(r), 100 * value(r, "sender", "linear")) for r in hard if r["kind"] == kind]
            if pts:
                ax.plot([p[0] for p in pts], [p[1] for p in pts], marker, color=color, ms=4.5, alpha=0.75, label=name)
        for r in hard:                                           # label the main recipe once per V (seed 0)
            if r["kind"] == "V" and r["seed"] == 0:
                ax.annotate("V=%d" % r["V"], (fx(r), 100 * value(r, "sender", "linear")), fontsize=7, xytext=(3, 3),
                            textcoords="offset points")
        for kind, ls, name in (("floor", ":", "untrained"), ("cont", "--", "control")):
            ref = [100 * value(r, "sender", "linear") for r in runs if r["kind"] == kind]
            if ref:
                ax.axhline(np.mean(ref), color="black", ls=ls, lw=1, label=name)
        ax.set_xlabel(label)
        ax.set_ylabel("Sender linear probe (%)")
        ax.grid(alpha=0.25)
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def figure_nshift(runs, path):
    if not any(r["kind"] == "Vn" for r in runs):
        return
    cells = nshift_cells(runs)
    ns = sorted({n for _, n in cells})
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    cmap = plt.get_cmap("viridis")
    for i, n in enumerate(ns):
        pts = sorted((v, mean_over(list(by_seed.values()), lambda r: 100 * value(r, "sender", "linear")))
                     for (v, nn), by_seed in cells.items() if nn == n)
        color = cmap(i / max(1, len(ns) - 1))
        axes[0].plot([v for v, _ in pts], [y for _, y in pts], "o-", color=color, label="N = %d" % n)
        axes[1].plot([v / n for v, _ in pts], [y for _, y in pts], "o-", color=color, label="N = %d" % n)
    for ax, xlabel, title in ((axes[0], "vocabulary size V", "same V"), (axes[1], "V / N", "same V/N")):
        ax.set_xscale("log", base=2)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Sender linear probe (%)")
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.25)
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def seed_note(by_vocab):
    """'5 seeds', '2 seeds', '1-2 seeds': how many seeds an arm has at each of its vocabulary sizes."""
    counts = sorted({len({r["seed"] for r in rs}) for rs in by_vocab.values()})
    unit = lambda n: "%d seed%s" % (n, "" if n == 1 else "s")
    return unit(counts[0]) if len(counts) == 1 else "%d-%s" % (counts[0], unit(counts[-1]))


def figure_arms(runs, path):
    arms = {}
    for r in runs:
        label = arm_label(r)
        if label and r["kind"] != "e200":                        # 200 epochs are one seed: compared seed by seed in a table
            arms.setdefault(label, {}).setdefault(r["V"], []).append(r)
    ck = {}
    for r in runs:
        if r["kind"] == "contk":
            ck.setdefault(r["k"], []).append(r)
    if len(arms) < 2 and not ck:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, key, title in ((axes[0], "linear", "Sender linear probe"), (axes[1], "knn", "Sender k-NN")):
        for label in [ARM_LABELS["V"]] + sorted(k for k in arms if k != ARM_LABELS["V"]):
            if label not in arms:
                continue
            pts = sorted((v, 100 * mean_over(rs, lambda r: value(r, "sender", key))) for v, rs in arms[label].items())
            ax.plot([v for v, _ in pts], [y for _, y in pts], "o-" if len(pts) > 1 else "s",
                    label="%s (%s)" % (label, seed_note(arms[label])), lw=2 if label == ARM_LABELS["V"] else 1)
        if ck:
            pts = sorted((k + 1, 100 * mean_over(rs, lambda r: value(r, "sender", key))) for k, rs in ck.items())
            ax.plot([v for v, _ in pts], [y for _, y in pts], "k*--", ms=9,
                    label="continuous, k = V - 1 (%s)" % seed_note({k: rs for k, rs in ck.items()}))
        for kind, ls, name in (("floor", ":", "untrained"), ("cont", "--", "control")):
            ref = [100 * value(r, "sender", key) for r in runs if r["kind"] == kind]
            if ref:
                ax.axhline(np.mean(ref), color="black", ls=ls, lw=1, label=name)
        ax.set_xscale("log", base=2)
        ax.set_xlabel("vocabulary size V (or k + 1)")
        ax.set_ylabel("%s (%%)" % title)
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.25)
    axes[0].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def analyse(runs, out):
    os.makedirs(out, exist_ok=True)
    results_table(runs, os.path.join(out, "results.csv"))
    print_summary(runs)
    print_rising(runs)
    print_predictors(runs)
    print_nshift(runs)
    print_relaxed(runs)
    print_arms(runs)
    print_contk(runs)
    print_quantk(runs)
    print_msym(runs)
    print_aug(runs)
    if by_v(runs):
        figure_readouts(runs, os.path.join(out, "fig1_readouts.png"))
        figure_geometry(runs, os.path.join(out, "fig2_geometry.png"))
        figure_information(runs, os.path.join(out, "fig3_information.png"))
        figure_capacity(runs, os.path.join(out, "fig4_capacity.png"))
    figure_nshift(runs, os.path.join(out, "fig5_nshift.png"))
    figure_arms(runs, os.path.join(out, "fig6_arms.png"))
    figure_quant(runs, os.path.join(out, "fig7_quant.png"))
    figure_used(runs, os.path.join(out, "fig7b_used.png"))
    figure_msym(runs, os.path.join(out, "fig8_msym.png"))
    figure_aug(runs, os.path.join(out, "fig9_aug.png"))
    print("wrote", out)


def main(root):
    runs = load_runs(root)
    if not runs:
        raise SystemExit("no readouts.json found under %s" % root)
    for dataset, suffix in (("cifar10", ""), ("cifar100", "_c100")):
        subset = [r for r in runs if r["dataset"] == dataset]
        if subset:
            if suffix:
                print("\n================ %s ================" % dataset.upper())
            analyse(subset, os.path.join(root, "analysis" + suffix))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "runs")

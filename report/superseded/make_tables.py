"""Tables for the report, read from the saved results.   python make_tables.py        (from report/superseded)

Reads ../../game/runs/analysis/results.csv (written by analysis.py) and writes table_main.tex, table_nshift.tex,
table_arms.tex, table_relaxed.tex, table_robust.tex, table_seeds.tex, table_quant.tex, table_sweep.tex, table_msym.tex, table_aug.tex, table_c100.tex (when the CIFAR-100 runs are there) and numbers.json.  Nothing is typed by hand: every
number in the report's tables comes from here, and numbers.json holds the numbers quoted in the text, for checking them.
"""
import csv
import json
import math
import os
import statistics

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "..", "..", "game", "runs", "analysis", "results.csv")
RESULTS_C100 = os.path.join(HERE, "..", "..", "game", "runs", "analysis_c100", "results.csv")
RUNS = os.path.join(HERE, "..", "..", "game", "runs")


def load():
    with open(RESULTS, newline="") as f:
        return list(csv.DictReader(f))


def load_c100():
    """The CIFAR-100 rows (analysis.py writes them to analysis_c100/), or [] before those runs exist."""
    if not os.path.exists(RESULTS_C100):
        return []
    with open(RESULTS_C100, newline="") as f:
        return list(csv.DictReader(f))


def num(r, key):
    return float(r[key]) if r.get(key, "") != "" else float("nan")


def sel(rows, kind, **kw):
    return [r for r in rows if r["kind"] == kind and all(str(r[k]) == str(v) for k, v in kw.items())]


def mean(rs, key, scale=1.0):
    return scale * statistics.mean(num(r, key) for r in rs) if rs else float("nan")


def sd(rs, key, scale=1.0):
    return scale * statistics.stdev(num(r, key) for r in rs) if len(rs) > 1 else float("nan")


def seeds(rs, wanted):
    return [r for r in rs if int(r["seed"]) in wanted]


def spread(rs, key, scale=1.0):
    xs = [num(r, key) for r in rs]
    return scale * (max(xs) - min(xs)) if xs else float("nan")


def fmt(x, d=1):
    return "--" if x != x else "%.*f" % (d, x)


# ------------------------------------------------------------------------------------------------ main table
def main_table(rows):
    out = ["\\begin{tabular}{lrrrrrrrrr}\\toprule",
           " & & & \\multicolumn{5}{c}{Sender backbone} & \\multicolumn{2}{c}{Receiver backbone} \\\\",
           "\\cmidrule(lr){4-8}\\cmidrule(lr){9-10}",
           "condition & eff.\\ vocab. & game acc. & linear & MLP & $k$-NN & rank & colour $R^2$ & linear & $k$-NN \\\\\\midrule"]

    def line(label, rs, game=True):
        return "%s & %s & %s & %.1f $\\pm$ %.1f & %.1f & %.1f & %.1f & %.2f & %.1f & %.1f \\\\" % (
            label, "%.0f" % mean(rs, "exp_H") if game else "--", "%.1f" % mean(rs, "test_acc", 100) if game else "--",
            mean(rs, "sender_linear", 100), sd(rs, "sender_linear", 100), mean(rs, "sender_mlp", 100),
            mean(rs, "sender_knn", 100), mean(rs, "sender_eff_rank"), mean(rs, "sender_color_r2"),
            mean(rs, "receiver_linear", 100), mean(rs, "receiver_knn", 100))

    out.append(line("untrained", sel(rows, "floor"), game=False))
    for v in (4, 10, 32, 128, 512, 2048):
        out.append(line("$V=%d$" % v, sel(rows, "V", V=v)))
    out.append("\\midrule")
    out.append(line("continuous control", sel(rows, "cont"), game=False))
    out.append("\\bottomrule\\end{tabular}")
    return "\n".join(out)


# ------------------------------------------------------------------------------------------------ N-shift
def nshift_table(rows):
    out = ["\\begin{tabular}{rrrrrrr}\\toprule",
           " & \\multicolumn{4}{c}{Sender linear probe (seeds)} & \\multicolumn{2}{c}{$N=32$ / $N=128$} \\\\",
           "\\cmidrule(lr){2-5}\\cmidrule(lr){6-7}",
           "$V$ & $N=16$ & $N=32$ & $N=64$ & $N=128$ & eff.\\ vocab. & game acc. \\\\\\midrule"]
    for v in (10, 32, 128, 512, 2048):
        cells = []
        for n in (16, 32, 64, 128):
            rs = sel(rows, "V", V=v) if n == 128 else sel(rows, "Vn", V=v, N=n)
            cells.append("%.1f (%d)" % (mean(rs, "sender_linear", 100), len(rs)) if rs else "--")
        a, b = sel(rows, "Vn", V=v, N=32), sel(rows, "V", V=v)
        extra = ("%.0f / %.0f & %.1f / %.1f" % (mean(a, "exp_H"), mean(b, "exp_H"), mean(a, "test_acc", 100),
                                              mean(b, "test_acc", 100))) if a else "-- & --"
        out.append("%d & %s & %s \\\\" % (v, " & ".join(cells), extra))
    out.append("\\bottomrule\\end{tabular}")
    return "\n".join(out)


def nshift_errors(rows):
    """Seed-by-seed prediction errors of the Sender's linear probe for N = 32: same V against the same V/N."""
    errs = []
    for r in sel(rows, "Vn", N=32):
        same = sel(rows, "V", V=r["V"], seed=r["seed"])
        ratio = sel(rows, "V", V=int(r["V"]) * 4, seed=r["seed"])
        if same and ratio:
            x = 100 * num(r, "sender_linear")
            errs.append((int(r["V"]), int(r["seed"]), abs(x - 100 * num(same[0], "sender_linear")),
                         abs(x - 100 * num(ratio[0], "sender_linear"))))
    return errs


# ------------------------------------------------------------------------------------------------ what limits the backbone
def arms_table(rows):
    """Interventions on the V-symbol channel, at the three vocabularies where a rank-matched continuous message exists.
    The two-seed arms are read against the main recipe on the same two seeds: the seeds differ by up to 11 points at V = 10."""
    groups = ((4, 3), (10, 9), (32, 31))
    out = ["\\begin{tabular}{lrrrrrrrrrrrr}\\toprule",
           " & \\multicolumn{4}{c}{$V=4$ ($k=3$)} & \\multicolumn{4}{c}{$V=10$ ($k=9$)} & \\multicolumn{4}{c}{$V=32$ ($k=31$)} \\\\",
           "\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}\\cmidrule(lr){10-13}",
           " & lin. & $k$-NN & rank & voc. & lin. & $k$-NN & rank & voc. & lin. & $k$-NN & rank & voc. \\\\\\midrule"]
    spec = (("untrained (5 seeds)", lambda v, k: sel(rows, "floor"), False),
            ("main recipe (5 seeds)", lambda v, k: sel(rows, "V", V=v), True),
            ("main recipe, seeds 0--1", lambda v, k: seeds(sel(rows, "V", V=v), (0, 1)), True),
            None,
            ("no balance loss (seeds 0--1)", lambda v, k: sel(rows, "nobal", V=v), True),
            ("MLP head (seeds 0--1)", lambda v, k: sel(rows, "mlp", V=v), True),
            ("continuous, $k=V-1$ (seeds 0--1)", lambda v, k: sel(rows, "contk", k=k), False))
    for item in spec:
        if item is None:
            out.append("\\midrule")
            continue
        label, fn, discrete = item
        cells = []
        for v, k in groups:
            rs = fn(v, k)
            if not rs:
                cells += ["--"] * 4
                continue
            cells += [fmt(mean(rs, "sender_linear", 100)), fmt(mean(rs, "sender_knn", 100)),
                      fmt(mean(rs, "sender_eff_rank")), fmt(mean(rs, "exp_H"), 0) if discrete else "--"]
        out.append("%s & %s \\\\" % (label, " & ".join(cells)))
    out.append("\\bottomrule\\end{tabular}")
    return "\n".join(out)


def seeds_table(rows):
    """The Sender's linear probe seed by seed: the seed-to-seed spread is large at small V and negligible at large V."""
    out = ["\\begin{tabular}{lrrrrrrr}\\toprule", " & seed 0 & seed 1 & seed 2 & seed 3 & seed 4 & mean & sd \\\\\\midrule"]

    def line(label, rs):
        rs = sorted(rs, key=lambda r: int(r["seed"]))
        return "%s & %s & %.1f & %.1f \\\\" % (label, " & ".join("%.1f" % (100 * num(r, "sender_linear")) for r in rs),
                                              mean(rs, "sender_linear", 100), sd(rs, "sender_linear", 100))

    out.append(line("untrained", sel(rows, "floor")))
    for v in (4, 10, 32, 128, 512, 2048):
        out.append(line("$V=%d$" % v, sel(rows, "V", V=v)))
    out.append(line("continuous control", sel(rows, "cont")))
    out.append("\\bottomrule\\end{tabular}")
    return "\n".join(out)


# ------------------------------------------------------------------------------------------------ bit messages
BIT_LABELS = (("sigk", "bits, softmax gradient + balance"), ("signobal", "bits, softmax gradient"),
              ("quantbal", "bits, identity gradient + balance"), ("quantk", "bits, identity gradient"))
SWEEP_KS = (3, 5, 7, 9, 11, 16, 32, 64, 128)


def quant_blocks(rows):
    """[(k, {kind: runs of that kind}, unquantised runs of the same seeds, [(V, symbol runs)] with a similar number of
    messages)]: one block per message dimension k that has an unquantised partner."""
    blocks = []
    for k in (3, 9, 128):
        bits = {kind: sel(rows, kind, k=k) for kind, _ in BIT_LABELS}
        bits = {kind: rs for kind, rs in bits.items() if rs}
        if not bits:
            continue
        wanted = {int(r["seed"]) for rs in bits.values() for r in rs}
        cont = seeds(sel(rows, "cont") if k == 128 else sel(rows, "contk", k=k), wanted)
        sym = {3: (4, 10), 9: (512,), 128: ()}[k]
        blocks.append((k, bits, cont, [(v, sel(rows, "V", V=v)) for v in sym]))
    return blocks


def quant_table(rows):
    """The bit-message controls at the three dimensions that have an unquantised partner: the k real numbers, the k-bit
    message trained four ways (softmax or identity gradient, with or without the balance loss), and the V-symbol channel
    with about as many messages."""
    out = ["\\begin{tabular}{llrrrrrrr}\\toprule",
           "channel & seeds & messages & game acc. & linear & MLP & $k$-NN & rank & indep.\\ bits \\\\\\midrule"]

    def line(label, rs, messages, game, bits=False):
        n = len({r["seed"] for r in rs})
        indep = "%.0f" % mean(rs, "bits_eff_bits") if bits and rs and rs[0].get("bits_eff_bits", "") != "" else "--"
        return "%s & %d & %s & %s & %.1f & %.1f & %.1f & %.1f & %s \\\\" % (
            label, n, messages, "%.1f" % mean(rs, "test_acc", 100) if game else "--", mean(rs, "sender_linear", 100),
            mean(rs, "sender_mlp", 100), mean(rs, "sender_knn", 100), mean(rs, "sender_eff_rank"), indep)

    for i, (k, bits, cont, sym) in enumerate(quant_blocks(rows)):
        if i:
            out.append("\\midrule")
        if cont:
            out.append(line("%d real numbers" % k, cont, "$\\infty$", False))
        for kind, label in BIT_LABELS:
            if kind in bits:
                out.append(line("%d %s" % (k, label), bits[kind], "$2^{%d}$" % k, True, bits=True))
        for v, rs in sym:
            out.append(line("$V=%d$ symbols" % v, rs, "%d" % v, True))
    out.append("\\bottomrule\\end{tabular}")
    return "\n".join(out)


def sweep_table(rows):
    """The capacity sweep of the symbol recipe on k bits, one line per k, against the V-symbol channel with the same number
    of messages (V = 2^k where the main sweep has it, 8192 and 65536 from the extension)."""
    out = ["\\begin{tabular}{rrrrrrrrrr}\\toprule",
           " & & & & \\multicolumn{4}{c}{Sender, $k$ bits} & \\multicolumn{2}{c}{$V=2^k$ symbols} \\\\",
           "\\cmidrule(lr){5-8}\\cmidrule(lr){9-10}",
           "$k$ & seeds & codes used & game acc. & linear & $k$-NN & rank & indep.\\ bits & linear & $k$-NN \\\\\\midrule"]
    for k in SWEEP_KS:
        rs = sel(rows, "sigk", k=k)
        if not rs:
            continue
        v = 2 ** k
        sym = sel(rows, "V", V=v) or sel(rows, "bigV", V=v)
        out.append("%d & %d & %.0f & %.1f & %.1f & %.1f & %.1f & %.1f & %s & %s \\\\" % (
            k, len(rs), mean(rs, "exp_H"), mean(rs, "test_acc", 100), mean(rs, "sender_linear", 100),
            mean(rs, "sender_knn", 100), mean(rs, "sender_eff_rank"), mean(rs, "bits_eff_bits"),
            "%.1f (%d)" % (mean(sym, "sender_linear", 100), len(sym)) if sym else "--",
            "%.1f" % mean(sym, "sender_knn", 100) if sym else "--"))
    out.append("\\bottomrule\\end{tabular}")
    return "\n".join(out)


def quant_numbers(rows):
    """Numbers the text quotes about the bit messages: the capacity sweep, the offset against the symbol channel at the same
    number of messages, paired differences against the unquantised message of the same seed, and the 2 x 2 at k = 128."""
    n = {"sweep": {}, "paired": {}, "two_by_two_k128": {}, "identity_vs_softmax": {}}
    for k in SWEEP_KS:
        rs = sel(rows, "sigk", k=k)
        if not rs:
            continue
        rs = sorted(rs, key=lambda r: int(r["seed"]))
        sym = sel(rows, "V", V=2 ** k) or sel(rows, "bigV", V=2 ** k)
        n["sweep"]["k%d" % k] = {
            "seeds": [int(r["seed"]) for r in rs], "linear": mean(rs, "sender_linear", 100), "knn": mean(rs, "sender_knn", 100),
            "mlp": mean(rs, "sender_mlp", 100), "rank": mean(rs, "sender_eff_rank"), "colour": mean(rs, "sender_color_r2"),
            "per_seed_linear": [round(100 * num(r, "sender_linear"), 1) for r in rs], "game_acc": mean(rs, "test_acc", 100),
            "codes_used": mean(rs, "used"), "exp_H": mean(rs, "exp_H"), "indep_bits": mean(rs, "bits_eff_bits"),
            "linear_minus_knn": mean(rs, "sender_linear", 100) - mean(rs, "sender_knn", 100),
            "symbols_linear": mean(sym, "sender_linear", 100) if sym else None,
            "symbols_knn": mean(sym, "sender_knn", 100) if sym else None,
            "bits_minus_symbols_linear": (mean(rs, "sender_linear", 100) - mean(sym, "sender_linear", 100)) if sym else None}
    for k, bits, cont, sym in quant_blocks(rows):
        cont_by_seed = {int(r["seed"]): r for r in cont}
        for kind, q in bits.items():
            qs = sorted(q, key=lambda r: int(r["seed"]))
            n["paired"].setdefault("k%d" % k, {})[kind] = {
                "seeds": [int(r["seed"]) for r in qs], "linear": mean(qs, "sender_linear", 100),
                "per_seed_linear": [round(100 * num(r, "sender_linear"), 1) for r in qs],
                "unquantised_linear_same_seeds": mean(cont, "sender_linear", 100),
                "bits_minus_unquantised_per_seed": [round(100 * (num(r, "sender_linear") - num(cont_by_seed[int(r["seed"])], "sender_linear")), 1)
                                                    for r in qs if int(r["seed"]) in cont_by_seed],
                "knn": mean(qs, "sender_knn", 100), "rank": mean(qs, "sender_eff_rank"), "colour": mean(qs, "sender_color_r2"),
                "indep_bits": mean(qs, "bits_eff_bits"), "game_acc": mean(qs, "test_acc", 100), "used": mean(qs, "used")}
    for kind, _ in BIT_LABELS:                                     # the 2 x 2 at k = 128, per seed
        rs = sorted(sel(rows, kind, k=128), key=lambda r: int(r["seed"]))
        if rs:
            n["two_by_two_k128"][kind] = {"per_seed_linear": [round(100 * num(r, "sender_linear"), 1) for r in rs],
                                          "linear": mean(rs, "sender_linear", 100), "indep_bits": mean(rs, "bits_eff_bits"),
                                          "rank": mean(rs, "sender_eff_rank")}
    for k in (3, 9, 128):
        a, b = sel(rows, "sigk", k=k), sel(rows, "quantk", k=k)
        if a and b:
            ws = {int(r["seed"]) for r in b}
            n["identity_vs_softmax"]["k%d" % k] = {
                "softmax_minus_identity": mean([r for r in a if int(r["seed"]) in ws], "sender_linear", 100) - mean(b, "sender_linear", 100),
                "identity_linear": mean(b, "sender_linear", 100)}
    big = {"V%d" % v: {"linear": mean(sel(rows, "bigV", V=v), "sender_linear", 100), "knn": mean(sel(rows, "bigV", V=v), "sender_knn", 100),
                       "exp_H": mean(sel(rows, "bigV", V=v), "exp_H"), "used": mean(sel(rows, "bigV", V=v), "used"),
                       "game_acc": mean(sel(rows, "bigV", V=v), "test_acc", 100), "rank": mean(sel(rows, "bigV", V=v), "sender_eff_rank")}
           for v in (8192, 65536) if sel(rows, "bigV", V=v)}
    if big:
        n["bigV"] = big
    return n


# ------------------------------------------------------------------------------------------------ message format
def format_rows(rows, bits):
    """[(m, v0, runs)] for 2^bits messages: one symbol (the main sweep or bigV), m symbols of v0 values, and bits (sigk)."""
    out = []
    one = sel(rows, "V", V=2 ** bits) or sel(rows, "bigV", V=2 ** bits)
    if one:
        out.append((1, 2 ** bits, one))
    seen = set()
    for r in sorted(sel_kind(rows, "msym"), key=lambda r: int(r["m"])):
        m, v0 = int(r["m"]), int(r["V"])
        if m * v0.bit_length() - m == bits and (m, v0) not in seen and 2 ** (bits // m) == v0:
            seen.add((m, v0))
            out.append((m, v0, [x for x in sel_kind(rows, "msym") if int(x["m"]) == m and int(x["V"]) == v0]))
    two = sel(rows, "sigk", k=bits)
    if two:
        out.append((bits, 2, two))
    return out


def sel_kind(rows, kind):
    return [r for r in rows if r["kind"] == kind]


def first_number(r, *keys):
    for k in keys:
        x = num(r, k)
        if x == x:
            return x
    return float("nan")


def redundancy(rs):
    """(balance, pair NMI) of a message format, averaged over its runs; nan where bitstats.py was not run or the statistic is
    not defined (one symbol, alphabets above 16 values).  Balance: entropy of a symbol as a share of log2 v."""
    bal = [x for x in (first_number(r, "syms_balance", "bits_mean_bit_entropy") for r in rs) if x == x]
    nmi = [x for x in (first_number(r, "syms_pair_nmi", "bits_pair_nmi") for r in rs) if x == x]
    return (statistics.mean(bal) if bal else float("nan")), (statistics.mean(nmi) if nmi else float("nan"))


def msym_table(rows):
    """The same 2^k messages as one symbol, as m symbols and as k bits, for k = 16 and 32 (main recipe on every symbol)."""
    out = ["\\begin{tabular}{rlrrrrrrr}\\toprule",
           "bits & message & seeds & eff.\\ messages & game acc. & linear & $k$-NN & rank & pair NMI \\\\\\midrule"]
    first = True
    for bits in (16, 32):
        fr = format_rows(rows, bits)
        if len(fr) < 2:
            continue
        if not first:
            out.append("\\midrule")
        first = False
        for m, v0, rs in fr:
            label = "1 symbol of %d" % v0 if m == 1 else ("%d bits" % m if v0 == 2 else "%d symbols of %d" % (m, v0))
            out.append("%d & %s & %d & %.0f & %.1f & %.1f & %.1f & %.1f & %s \\\\" % (
                bits, label, len({r["seed"] for r in rs}), mean(rs, "exp_H"), mean(rs, "test_acc", 100),
                mean(rs, "sender_linear", 100), mean(rs, "sender_knn", 100), mean(rs, "sender_eff_rank"),
                fmt(redundancy(rs)[1], 3)))
    out.append("\\bottomrule\\end{tabular}")
    return "\n".join(out)


# ------------------------------------------------------------------------------------------------ augmentation x capacity
AUG_CHANNELS = (("V", {"V": 4}, "$V=4$"), ("V", {"V": 128}, "$V=128$"), ("V", {"V": 2048}, "$V=2048$"),
                ("sigk", {"k": 128}, "128 bits"), ("cont", {}, "continuous"))


def aug_pairs(rows):
    out = []
    for kind, kw, label in AUG_CHANNELS:
        crop = sel(rows, "crop_" + kind, **kw)
        wanted = {int(r["seed"]) for r in crop}
        full = seeds(sel(rows, kind, **kw), wanted)
        if crop and full:
            out.append((label, kind, kw, full, crop))
    return out


def aug_table(rows):
    """Full augmentation against crop and flip only, same seeds: the class probes, the colour the backbone keeps, the game."""
    voc = lambda rs, kind: ("%.0f" % mean(rs, "exp_H")) if kind == "V" else "--"
    out = ["\\begin{tabular}{l rrrrr rrrrr rr}\\toprule",
           " & \\multicolumn{5}{c}{full augmentation} & \\multicolumn{5}{c}{crop and flip only} & \\multicolumn{2}{c}{crop $-$ full} \\\\",
           "\\cmidrule(lr){2-6}\\cmidrule(lr){7-11}\\cmidrule(lr){12-13}",
           "channel & lin. & $k$-NN & col. & game & voc. & lin. & $k$-NN & col. & game & voc. & lin. & col. \\\\\\midrule"]
    for label, kind, kw, full, crop in aug_pairs(rows):
        out.append("%s & %.1f & %.1f & %.2f & %.1f & %s & %.1f & %.1f & %.2f & %.1f & %s & %+.1f & %+.2f \\\\" % (
            label, mean(full, "sender_linear", 100), mean(full, "sender_knn", 100), mean(full, "sender_color_r2"), mean(full, "test_acc", 100), voc(full, kind),
            mean(crop, "sender_linear", 100), mean(crop, "sender_knn", 100), mean(crop, "sender_color_r2"), mean(crop, "test_acc", 100), voc(crop, kind),
            mean(crop, "sender_linear", 100) - mean(full, "sender_linear", 100),
            mean(crop, "sender_color_r2") - mean(full, "sender_color_r2")))
    out.append("\\bottomrule\\end{tabular}")
    return "\n".join(out)


def aug_numbers(rows):
    n = {}
    floor = [num(r, "sender_linear") * 100 for r in sel(rows, "floor")]
    if floor:
        n["floor_linear"] = sum(floor) / len(floor)
    for label, kind, kw, full, crop in aug_pairs(rows):
        key = kind + "".join("_%s%s" % kv for kv in kw.items())
        fb = {int(r["seed"]): r for r in full}
        per_seed = [round(100 * (num(r, "sender_linear") - num(fb[int(r["seed"])], "sender_linear")), 1)
                    for r in sorted(crop, key=lambda r: int(r["seed"])) if int(r["seed"]) in fb]
        n[key] = {"seeds": sorted(int(r["seed"]) for r in crop),
                  "linear_full": mean(full, "sender_linear", 100), "linear_crop": mean(crop, "sender_linear", 100),
                  "knn_full": mean(full, "sender_knn", 100), "knn_crop": mean(crop, "sender_knn", 100),
                  "colour_full": mean(full, "sender_color_r2"), "colour_crop": mean(crop, "sender_color_r2"),
                  "rank_full": mean(full, "sender_eff_rank"), "rank_crop": mean(crop, "sender_eff_rank"),
                  "game_full": mean(full, "test_acc", 100), "game_crop": mean(crop, "test_acc", 100),
                  "effvoc_full": mean(full, "exp_H"), "effvoc_crop": mean(crop, "exp_H"),
                  "linear_crop_minus_full": mean(crop, "sender_linear", 100) - mean(full, "sender_linear", 100),
                  "linear_crop_minus_full_per_seed": per_seed,
                  "per_seed_gap_between_seeds": (max(per_seed) - min(per_seed)) if len(per_seed) > 1 else None}
    return n


def msym_numbers(rows):
    n = {}
    for bits in (16, 32):
        fr = format_rows(rows, bits)
        if len(fr) > 1:
            n["bits%d" % bits] = [{"m": m, "v0": v0, "seeds": sorted(int(r["seed"]) for r in rs), "linear": mean(rs, "sender_linear", 100),
                                   "knn": mean(rs, "sender_knn", 100), "game_acc": mean(rs, "test_acc", 100), "exp_H": mean(rs, "exp_H"),
                                   "rank": mean(rs, "sender_eff_rank"), "balance": redundancy(rs)[0], "pair_nmi": redundancy(rs)[1],
                                   "per_seed_linear": [round(100 * num(r, "sender_linear"), 1) for r in sorted(rs, key=lambda r: int(r["seed"]))]}
                                  for m, v0, rs in fr]
    for k in (9, 128):
        rs = sel(rows, "clipk", k=k)
        if rs:
            n.setdefault("clip", {})["k%d" % k] = {"linear": mean(rs, "sender_linear", 100),
                                                  "per_seed": [round(100 * num(r, "sender_linear"), 1) for r in sorted(rs, key=lambda r: int(r["seed"]))],
                                                  "knn": mean(rs, "sender_knn", 100), "rank": mean(rs, "sender_eff_rank")}
    return n


# ------------------------------------------------------------------------------------------------ CIFAR-100
C100_VS = (10, 32, 128, 512, 2048)


def c100_table(rows):
    """The sweep on CIFAR-100 (100 classes: the semantic cap saturates at V = 100, not 10), with the bit messages at 32 and 128 bits."""
    out = ["\\begin{tabular}{lrrrrrrr}\\toprule",
           "condition & seeds & eff.\\ vocab. & game acc. & linear & MLP & $k$-NN & rank \\\\\\midrule"]

    def line(label, rs, game=True):
        return "%s & %d & %s & %s & %.1f & %.1f & %.1f & %.1f \\\\" % (
            label, len({r["seed"] for r in rs}), "%.0f" % mean(rs, "exp_H") if game else "--",
            "%.1f" % mean(rs, "test_acc", 100) if game else "--", mean(rs, "sender_linear", 100), mean(rs, "sender_mlp", 100),
            mean(rs, "sender_knn", 100), mean(rs, "sender_eff_rank"))
    if sel(rows, "floor"):
        out.append(line("untrained", sel(rows, "floor"), game=False))
    for v in C100_VS:
        if sel(rows, "V", V=v):
            out.append(line("$V=%d$" % v, sel(rows, "V", V=v)))
    bits = [(k, sel(rows, "sigk", k=k)) for k in (32, 128)]
    if any(rs for _, rs in bits):
        out.append("\\midrule")
        for k, rs in bits:
            if rs:
                out.append(line("%d bits" % k, rs))
    if sel(rows, "cont"):
        out.append("\\midrule")
        out.append(line("continuous control", sel(rows, "cont"), game=False))
    out.append("\\bottomrule\\end{tabular}")
    return "\n".join(out)


def c100_numbers(rows):
    """Numbers quoted in the text about the CIFAR-100 sweep: the rise past V = 100 (paired by seed) and bits against one symbol."""
    n = {}
    if not rows:
        return n

    def per_seed(kind, **kw):
        return {int(r["seed"]): num(r, "sender_linear") * 100 for r in sel(rows, kind, **kw)}
    for key, kind, kw in [("floor", "floor", {}), ("cont", "cont", {})] + [("V%d" % v, "V", {"V": v}) for v in C100_VS] + \
            [("bits%d" % k, "sigk", {"k": k}) for k in (32, 128)]:
        ps = per_seed(kind, **kw)
        if ps:
            n[key] = {"per_seed": {str(s_): round(x, 2) for s_, x in sorted(ps.items())}, "mean": round(statistics.mean(ps.values()), 2)}
    for hi, lo in ((2048, 128), (512, 128), (2048, 512), (128, 32), (32, 10)):
        a, b = per_seed("V", V=hi), per_seed("V", V=lo)
        common = sorted(set(a) & set(b))
        if common:
            n["rise_V%d_minus_V%d" % (hi, lo)] = [round(a[s_] - b[s_], 2) for s_ in common]
    for k in (32, 128):
        a, b = per_seed("sigk", k=k), per_seed("V", V=2048)
        common = sorted(set(a) & set(b))
        if common:
            n["bits%d_minus_V2048" % k] = [round(a[s_] - b[s_], 2) for s_ in common]
    a, b = per_seed("cont"), per_seed("V", V=2048)
    common = sorted(set(a) & set(b))
    if common:
        n["cont_minus_V2048"] = [round(a[s_] - b[s_], 2) for s_ in common]
    n["n_runs"] = len([r for r in rows if r["kind"] != "floor"])
    return n


# ------------------------------------------------------------------------------------------------ information actually carried
def used_bits(r):
    """Bits the message carries on the test images: log2 of the effective vocabulary for one symbol, the sum of the entropies of
    the symbols or bits otherwise (bitstats.py).  nan where it was not measured."""
    x = first_number(r, "syms_sum_entropy_bits", "bits_sum_bit_entropy")
    if x == x:
        return x
    if r["kind"] in ("V", "bigV", "bal"):
        e = num(r, "exp_H")
        return math.log2(e) if e == e and e > 0 else float("nan")
    return float("nan")


def bit_curve(rows):
    """[(used bits, Sender linear probe in %)] of the bit messages trained with the symbol recipe, one point per k (mean over
    seeds), sorted by used bits: the reference curve the other message formats are read against."""
    pts = []
    for k in sorted({int(r["k"]) for r in sel_kind(rows, "sigk")}):
        rs = sel(rows, "sigk", k=k)
        pts.append((statistics.mean(used_bits(r) for r in rs), mean(rs, "sender_linear", 100)))
    return sorted(pts)


def on_curve(curve, x):
    """Linear interpolation of the curve in log2 of the used bits; None outside its range."""
    if not curve or x != x or x < curve[0][0] or x > curve[-1][0]:
        return None
    for (x0, y0), (x1, y1) in zip(curve, curve[1:]):
        if x0 <= x <= x1:
            t = (math.log2(x) - math.log2(x0)) / (math.log2(x1) - math.log2(x0)) if x1 > x0 else 0.0
            return y0 + t * (y1 - y0)
    return None


def offset_numbers(rows):
    """How far each other message format lies from the bit curve at the same used information (linear probe, points):
    one symbol (V = 10 ... 65536), m symbols, and the bits trained with the identity gradient."""
    curve = bit_curve(rows)
    out = {"bit_curve": [{"used_bits": round(x, 2), "linear": round(y, 2)} for x, y in curve]}
    groups = [("one symbol V=%d" % v, sel(rows, "V", V=v) or sel(rows, "bigV", V=v)) for v in (4, 10, 32, 128, 512, 2048, 8192, 65536)]
    groups += [("%d symbols of %d" % (m, v0), [r for r in sel_kind(rows, "msym") if int(r["m"]) == m and int(r["V"]) == v0])
               for m, v0 in sorted({(int(r["m"]), int(r["V"])) for r in sel_kind(rows, "msym")})]
    groups += [("identity bits k=%d" % k, sel(rows, "quantk", k=k)) for k in sorted({int(r["k"]) for r in sel_kind(rows, "quantk")})]
    groups += [("clipped-identity bits k=%d" % k, sel(rows, "clipk", k=k)) for k in sorted({int(r["k"]) for r in sel_kind(rows, "clipk")})]
    groups += [("V=%d, balance weight %g" % (v, w), [r for r in sel_kind(rows, "bal") if int(r["V"]) == v and float(r["w"]) == w])
               for v, w in sorted({(int(r["V"]), float(r["w"])) for r in sel_kind(rows, "bal")})]
    groups += [("embedded bits k=%d" % k, sel(rows, "embk", k=k)) for k in sorted({int(r["k"]) for r in sel_kind(rows, "embk")})]
    groups += [("linearly embedded bits k=%d" % k, sel(rows, "emblk", k=k)) for k in sorted({int(r["k"]) for r in sel_kind(rows, "emblk")})]
    for name, rs in groups:
        rs = [r for r in rs if used_bits(r) == used_bits(r)]
        if not rs:
            continue
        x, y = statistics.mean(used_bits(r) for r in rs), mean(rs, "sender_linear", 100)
        ref = on_curve(curve, x)
        out[name] = {"used_bits": round(x, 2), "linear": round(y, 2), "bit_curve_at_used": None if ref is None else round(ref, 2),
                     "offset": None if ref is None else round(y - ref, 2), "seeds": len({r["seed"] for r in rs})}
    return out


# ------------------------------------------------------------------------------------------------ the leak across V
def relaxed_table(rows):
    out = ["\\begin{tabular}{rrrrrrrr}\\toprule",
           " & \\multicolumn{3}{c}{relaxed Gumbel-Softmax (seed 0)} & \\multicolumn{2}{c}{Sender linear} & \\multicolumn{2}{c}{Sender $k$-NN} \\\\",
           "\\cmidrule(lr){2-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-8}",
           "$V$ & train acc. & test acc. & eff.\\ voc. & relaxed & hard & relaxed & hard \\\\\\midrule"]
    for v in (4, 32, 128, 512, 2048):
        a, h = sel(rows, "relaxed", V=v, seed=0)[0], sel(rows, "V", V=v, seed=0)[0]
        out.append("%d & %.1f & %.1f & %.0f & %.1f & %.1f & %.1f & %.1f \\\\" % (
            v, 100 * num(a, "train_acc"), 100 * num(a, "test_acc"), num(a, "exp_H"), 100 * num(a, "sender_linear"),
            100 * num(h, "sender_linear"), 100 * num(a, "sender_knn"), 100 * num(h, "sender_knn")))
    b, h = sel(rows, "relaxedbal", V=2048, seed=0)[0], sel(rows, "V", V=2048, seed=0)[0]
    out.append("\\midrule")
    out.append("2048, relaxed $+$ balance & %.1f & %.1f & %.0f & %.1f & %.1f & %.1f & %.1f \\\\" % (
        100 * num(b, "train_acc"), 100 * num(b, "test_acc"), num(b, "exp_H"), 100 * num(b, "sender_linear"),
        100 * num(h, "sender_linear"), 100 * num(b, "sender_knn"), 100 * num(h, "sender_knn")))
    out.append("\\bottomrule\\end{tabular}")
    return "\n".join(out)


# ------------------------------------------------------------------------------------------------ robustness
def robust_table(rows):
    out = ["\\begin{tabular}{lrrrrrr}\\toprule",
           "setting & eff.\\ vocab. & game acc. & linear & MLP & $k$-NN & rank \\\\\\midrule"]

    def line(label, rs, game=True):
        return "%s & %s & %s & %.1f & %.1f & %.1f & %.1f \\\\" % (
            label, "%.0f" % mean(rs, "exp_H") if game else "--", "%.1f" % mean(rs, "test_acc", 100) if game else "--",
            mean(rs, "sender_linear", 100), mean(rs, "sender_mlp", 100), mean(rs, "sender_knn", 100),
            mean(rs, "sender_eff_rank"))

    out.append(line("$V=128$, balance 0.003 (2 seeds)", sel(rows, "bal", V=128, w=0.003)))
    out.append(line("$V=128$, balance 0.01 (main, 5 seeds)", sel(rows, "V", V=128)))
    out.append(line("$V=128$, balance 0.03 (2 seeds)", sel(rows, "bal", V=128, w=0.03)))
    out.append(line("$V=2048$, balance 0.01 (main, 5 seeds)", sel(rows, "V", V=2048)))
    out.append(line("$V=2048$, balance 0.03 (1 seed)", sel(rows, "bal", V=2048, w=0.03)))
    out.append("\\midrule")
    for v in (4, 32, 512):
        out.append(line("$V=%d$, 100 epochs (seed 0)" % v, sel(rows, "V", V=v, seed=0)))
        out.append(line("$V=%d$, 200 epochs (seed 0)" % v, sel(rows, "e200", V=v, seed=0)))
    out.append(line("continuous, 100 epochs (seed 0)", sel(rows, "cont", seed=0), game=False))
    out.append(line("continuous, 200 epochs (seed 0)", sel(rows, "cont_e200", seed=0), game=False))
    out.append("\\bottomrule\\end{tabular}")
    return "\n".join(out)


# ------------------------------------------------------------------------------------------------ numbers quoted in the text
def average_ranks(xs):
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    ranks, i = [0.0] * len(xs), 0
    while i < len(xs):
        j = i
        while j + 1 < len(xs) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2.0
        i = j + 1
    return ranks


def spearman(xs, ys):
    rx, ry = average_ranks(xs), average_ranks(ys)
    mx, my = statistics.mean(rx), statistics.mean(ry)
    num_ = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
    return num_ / den


def numbers(rows):
    n = {}
    for v in (4, 10, 32, 128, 512, 2048):
        rs = sel(rows, "V", V=v)
        n["V%d" % v] = {
            "sender_linear": mean(rs, "sender_linear", 100), "sender_linear_range": spread(rs, "sender_linear", 100),
            "sender_linear_per_seed": [round(100 * num(r, "sender_linear"), 1) for r in sorted(rs, key=lambda r: r["seed"])],
            "sender_mlp_per_seed": [round(100 * num(r, "sender_mlp"), 1) for r in sorted(rs, key=lambda r: r["seed"])],
            "sender_mlp": mean(rs, "sender_mlp", 100), "sender_knn": mean(rs, "sender_knn", 100),
            "linear_minus_knn": mean(rs, "sender_linear", 100) - mean(rs, "sender_knn", 100),
            "mlp_minus_linear": mean(rs, "sender_mlp", 100) - mean(rs, "sender_linear", 100),
            "receiver_linear": mean(rs, "receiver_linear", 100), "sender_rank": mean(rs, "sender_eff_rank"),
            "exp_H": mean(rs, "exp_H"), "test_acc": mean(rs, "test_acc", 100), "A_phat": mean(rs, "A_phat", 100),
            "symbol_nats": mean(rs, "symbol_nats"), "sender_nats_mlp": mean(rs, "sender_nats_mlp"),
            "sender_color_r2": mean(rs, "sender_color_r2")}
    for kind in ("floor", "cont"):
        rs = sel(rows, kind)
        n[kind] = {k: mean(rs, k, 100 if ("linear" in k or "mlp" in k or "knn" in k) and "nats" not in k else 1.0)
                   for k in ("sender_linear", "sender_mlp", "sender_knn", "sender_eff_rank", "sender_color_r2",
                             "sender_nats_mlp", "receiver_linear")}
        n[kind]["mlp_minus_linear"] = n[kind]["sender_mlp"] - n[kind]["sender_linear"]
        n[kind]["linear_minus_knn"] = n[kind]["sender_linear"] - n[kind]["sender_knn"]
    trained = [r for r in rows if r["kind"] in ("V", "contk", "mlp", "nobal", "relaxed", "relaxedbal", "bal", "e200",
                                                "cont", "cont_e200", "Vn")]
    main = sel(rows, "V")
    gap = lambda rs: [100 * (num(r, "sender_linear") - num(r, "sender_knn")) for r in rs]
    rank = lambda rs: [num(r, "sender_eff_rank") for r in rs]
    n["exploratory"] = {"spearman_gap_vs_rank_main_%d_runs" % len(main): spearman(gap(main), rank(main)),
                        "spearman_gap_vs_rank_all_%d_trained_runs" % len(trained): spearman(gap(trained), rank(trained))}
    n["same_two_seeds_main"] = {                                 # the arms used seeds 0 and 1: compare like with like
        "V%d" % v: {"linear": mean([r for r in sel(rows, "V", V=v) if r["seed"] in ("0", "1")], "sender_linear", 100),
                    "knn": mean([r for r in sel(rows, "V", V=v) if r["seed"] in ("0", "1")], "sender_knn", 100)}
        for v in (4, 10, 32, 128)}
    n["arms"] = {}
    for kind in ("nobal", "mlp"):
        n["arms"][kind] = {"V%d" % v: {"linear": mean(sel(rows, kind, V=v), "sender_linear", 100),
                                       "knn": mean(sel(rows, kind, V=v), "sender_knn", 100),
                                       "exp_H": mean(sel(rows, kind, V=v), "exp_H")} for v in (4, 10, 32, 128)
                           if sel(rows, kind, V=v)}
    n["arms"]["contk"] = {"k%d" % k: {"linear": mean(sel(rows, "contk", k=k), "sender_linear", 100),
                                      "knn": mean(sel(rows, "contk", k=k), "sender_knn", 100),
                                      "rank": mean(sel(rows, "contk", k=k), "sender_eff_rank"),
                                      "colour": mean(sel(rows, "contk", k=k), "sender_color_r2")} for k in (3, 9, 31)}
    n["arms"]["colour"] = {kind: [round(mean(sel(rows, kind, V=v), "sender_color_r2"), 2) for v in (4, 10, 32, 128, 512, 2048)
                                  if sel(rows, kind, V=v)] for kind in ("relaxed", "mlp", "nobal")}
    errs = nshift_errors(rows)
    n["nshift"] = {"errors_same_V_vs_same_VN": errs,
                   "mean_abs_error_same_V": statistics.mean(e[2] for e in errs),
                   "mean_abs_error_same_VN": statistics.mean(e[3] for e in errs),
                   "closer_by_same_V_in": sum(1 for e in errs if e[2] < e[3]), "comparisons": len(errs)}
    n.update(extra_numbers(rows))
    n["quantised"] = quant_numbers(rows)
    n["message_format"] = msym_numbers(rows)
    n["augmentation"] = aug_numbers(rows)
    return n


def pearson(xs, ys):
    mx, my = statistics.mean(xs), statistics.mean(ys)
    num_ = sum((a - mx) * (b - my) for a, b in zip(xs, ys))
    return num_ / (sum((a - mx) ** 2 for a in xs) * sum((b - my) ** 2 for b in ys)) ** 0.5


def extra_numbers(rows):
    """Numbers the text quotes beyond the tables: seed spread, closure of the gap, the rise past V = C, the V = 4
    backbone against its own untrained backbone, probes against each other, the kNN gap against rank within V."""
    n = {}
    main = {v: sorted(sel(rows, "V", V=v), key=lambda r: int(r["seed"])) for v in (4, 10, 32, 128, 512, 2048)}
    floor = {int(r["seed"]): r for r in sel(rows, "floor")}
    n["seed_sd_linear"] = {"V%d" % v: sd(rs, "sender_linear", 100) for v, rs in main.items()}
    gap_closed = {}
    for key in ("sender_linear", "sender_mlp", "sender_knn"):
        lo, hi, top = (mean(sel(rows, "floor"), key, 100), mean(sel(rows, "cont"), key, 100),
                       mean(main[2048], key, 100))
        gap_closed[key] = 100 * (top - lo) / (hi - lo)
    n["gap_closed_by_V2048_percent"] = gap_closed
    n["rise_V2048_minus_V10_per_seed"] = {
        key: [round(100 * (num(a, key) - num(b, key)), 1) for a, b in zip(main[2048], main[10])]
        for key in ("sender_linear", "sender_mlp", "sender_knn")}
    n["rise_V2048_minus_V32_per_seed_linear"] = [round(100 * (num(a, "sender_linear") - num(b, "sender_linear")), 1)
                                                 for a, b in zip(main[2048], main[32])]
    hard_kinds = ("V", "Vn", "nobal", "bal", "mlp", "e200")
    hard = [r for r in rows if r["kind"] in hard_kinds and r["exp_H"] != ""]
    fixed_cap = [100 * num(r, "sender_linear") for r in hard                                   # H >= log C: the cap is log C
                 if r["kind"] != "e200" and num(r, "exp_H") >= 10]                           # (100-epoch runs only)
    n["semantic_cap_constant"] = {"runs": len(fixed_cap), "linear_min": min(fixed_cap), "linear_max": max(fixed_cap),
                                  "symbol_nats_V4": mean(main[4], "symbol_nats"), "symbol_nats_V2048": mean(main[2048], "symbol_nats")}
    n["V4_vs_own_floor"] = {}
    for key, scale in (("sender_linear", 100), ("sender_mlp", 100), ("sender_knn", 100), ("sender_nats_mlp", 1)):
        d = [scale * (num(r, key) - num(floor[int(r["seed"])], key)) for r in main[4]]
        n["V4_vs_own_floor"][key] = {"per_seed_gain": [round(x, 2) for x in d], "mean_gain": statistics.mean(d),
                                     "seeds_below_floor": sum(1 for x in d if x < 0)}
    e200, v4s0 = sel(rows, "e200", V=4, seed=0), sel(rows, "V", V=4, seed=0)
    n["V4_200_epochs_seed0"] = {"nats_mlp_200": mean(e200, "sender_nats_mlp"), "nats_mlp_100": mean(v4s0, "sender_nats_mlp"),
                                "nats_mlp_floor_seed0": mean(sel(rows, "floor", seed=0), "sender_nats_mlp"),
                                "linear_200": mean(e200, "sender_linear", 100), "linear_100": mean(v4s0, "sender_linear", 100),
                                "linear_floor_seed0": mean(sel(rows, "floor", seed=0), "sender_linear", 100)}
    d = [100 * (num(r, "sender_mlp") - num(r, "sender_linear")) for r in hard]
    n["hard_runs_mlp_minus_linear"] = {"runs": len(d), "mlp_better_in": sum(1 for x in d if x > 0), "max": max(d),
                                       "min": min(d), "mean": statistics.mean(d)}
    gap = {id(r): 100 * (num(r, "sender_linear") - num(r, "sender_knn")) for r in sel(rows, "V")}
    g, k, g_in, k_in = [], [], [], []
    for v, rs in main.items():                                    # demean within V: the correlation that V cannot explain
        mg, mk = statistics.mean(gap[id(r)] for r in rs), mean(rs, "sender_eff_rank")
        g_in += [gap[id(r)] - mg for r in rs]
        k_in += [num(r, "sender_eff_rank") - mk for r in rs]
    n["knn_gap_vs_rank_within_V_pearson_30_runs"] = pearson(g_in, k_in)
    relaxed = sel(rows, "relaxed", V=2048)
    n["relaxed_V2048"] = {"train_acc": mean(relaxed, "train_acc", 100), "linear": mean(relaxed, "sender_linear", 100),
                          "test_acc": mean(relaxed, "test_acc", 100), "hard_train_acc": mean(main[2048], "train_acc", 100),
                          "cont_train_acc": mean(sel(rows, "cont"), "train_acc", 100),
                          "seed0_relaxed_bal_linear": mean(sel(rows, "relaxedbal", seed=0), "sender_linear", 100),
                          "seed0_relaxed_linear": mean(sel(rows, "relaxed", V=2048, seed=0), "sender_linear", 100),
                          "seed0_hard_linear": mean(sel(rows, "V", V=2048, seed=0), "sender_linear", 100)}
    n["V2048_game"] = {"test_acc": mean(main[2048], "test_acc", 100), "A_phat": mean(main[2048], "A_phat", 100),
                       "A_V": mean(main[2048], "A_V", 100), "symbols_used": mean(main[2048], "used")}
    n["arm_minus_main_same_seeds_linear"] = {                  # paired: the arm against the main recipe on seeds 0 and 1
        kind: {"V%d" % v: mean(sel(rows, kind, V=v), "sender_linear", 100) - mean(seeds(sel(rows, "V", V=v), (0, 1)), "sender_linear", 100)
               for v in (4, 10, 32, 128) if sel(rows, kind, V=v)} for kind in ("mlp", "nobal")}
    n["contk_minus_main_same_seeds_linear"] = {
        "k%d" % k: mean(sel(rows, "contk", k=k), "sender_linear", 100) - mean(seeds(sel(rows, "V", V=k + 1), (0, 1)), "sender_linear", 100)
        for k in (3, 9, 31)}
    plateau = [100 * num(r, "sender_linear") for r in hard if r["kind"] != "e200" and num(r, "exp_H") >= 99]
    n["plateau_effective_vocab_ge_99"] = {"runs": len(plateau), "linear_min": min(plateau), "linear_max": max(plateau)}
    n["nats"] = {"V%d" % v: {"symbol": mean(main[v], "symbol_nats"), "linear": mean(main[v], "sender_nats_linear"),
                             "mlp": mean(main[v], "sender_nats_mlp"),
                             "mlp_gain_over_floor": mean(main[v], "sender_nats_mlp") - mean(sel(rows, "floor"), "sender_nats_mlp")}
                 for v in main}
    n["nats"]["floor_mlp"] = mean(sel(rows, "floor"), "sender_nats_mlp")
    n["nats"]["cont_mlp"] = mean(sel(rows, "cont"), "sender_nats_mlp")
    n["receiver_colour_main"] = [round(mean(main[v], "receiver_color_r2"), 2) for v in main]
    n["runs"] = {"all": len(rows), "trained": len([r for r in rows if r["kind"] != "floor"]),
                 "untrained_readouts": len(floor),
                 "train_hours_total": sum(num(r, "train_hours") for r in rows if r["kind"] != "floor")}
    return n


def symbol_entropy_numbers():
    """The entropy of a one-symbol message on the 10,000 test images and on the 50,000 clean training images (bitstats.py):
    how much of the test-set figure is the sample (no estimate from n images exceeds log2 n)."""
    out = {}
    for name in sorted(os.listdir(RUNS)):
        path = os.path.join(RUNS, name, "symbol_entropy.json")
        if os.path.exists(path):
            with open(path) as f:
                d = json.load(f)
            out[name] = {"test_bits": round(d["test"]["entropy_bits"], 2), "test_mm_bits": round(d["test"]["entropy_bits_mm"], 2),
                         "train_bits": round(d["train"]["entropy_bits"], 2), "train_mm_bits": round(d["train"]["entropy_bits_mm"], 2),
                         "distinct_test": d["test"]["distinct"], "distinct_train": d["train"]["distinct"],
                         "train_by_n": d["train"]["entropy_by_n"]}
    return out


# ------------------------------------------------------------------------------------------------ what was run
OVERVIEW = (
    # (arm, what is varied, kinds; a kind with a "c100:" prefix is read from the CIFAR-100 rows)
    ("Untrained backbones", "the initialisation of each seed, read out", ("floor",)),
    ("Main sweep", "$V=4,10,32,128,512,2048$", ("V",)),
    ("Continuous control", "128-d real message", ("cont",)),
    ("$N$-shift", "$N=16,32,64$ candidates at $V=10,\\dots,2048$", ("Vn",)),
    ("Rank-matched continuous", "$k=V-1$ real numbers, $V=4,10,32$", ("contk",)),
    ("MLP head", "hidden layer before the softmax, $V=4,10,32,128$", ("mlp",)),
    ("No balance loss", "$V=4,10,32$", ("nobal",)),
    ("Balance weight", "0.003 to 0.3 at $V=128,2048,8192,65536$", ("bal",)),
    ("Relaxed Gumbel-Softmax", "soft message in training, $V=4,\\dots,2048$ (one run with the balance loss)", ("relaxed", "relaxedbal")),
    ("200 epochs", "one symbol ($V=4,\\dots,65536$), 16 bits and the continuous control", ("e200", "cont_e200", "sigk_e200")),
    ("Large vocabularies", "$V=8192,65536$", ("bigV",)),
    ("Bits, softmax Jacobian", "$k=3,\\dots,128$ signs, with and without the balance loss", ("sigk", "signobal")),
    ("Bits, identity gradient", "$k=3,9,128$, with and without the balance loss", ("quantk", "quantbal")),
    ("Bits, clipped identity", "$k=9,128$", ("clipk",)),
    ("Bits through a learned map", "$k$ bits read through a 128-d embedding (MLP or linear)", ("embk", "emblk")),
    ("Several symbols", "$2^{16}$ and $2^{32}$ messages as $m$ symbols", ("msym",)),
    ("Crop and flip only", "no colour jitter or grayscale, five message formats", ("crop_",)),
    ("CIFAR-100", "$V=10,\\dots,2048$, 32 and 128 bits, continuous", ("c100:",)),
)


def seeds_label(rs):
    ss = sorted({int(r["seed"]) for r in rs})
    if not ss:
        return "--"
    if len(ss) > 2 and ss == list(range(ss[0], ss[-1] + 1)):
        return "%d--%d" % (ss[0], ss[-1])
    return ",".join(str(x) for x in ss)


def overview_groups(rows, c100):
    """[(arm, what, runs)]: every run of the study in exactly one arm (the CIFAR-100 rows form their own arm)."""
    out, used = [], set()
    pool = [("", r) for r in rows] + [("c100:", r) for r in c100]
    for arm, what, kinds in OVERVIEW:
        rs = []
        for tag, r in pool:
            key = id(r)
            if key in used:
                continue
            hit = (tag == "c100:" and "c100:" in kinds) or (tag == "" and any(
                (k.endswith("_") and r["kind"].startswith(k)) or r["kind"] == k for k in kinds))
            if hit:
                rs.append(r)
                used.add(key)
        out.append((arm, what, rs))
    left = [r for tag, r in pool if id(r) not in used]
    assert not left, "runs without an arm in OVERVIEW: %s" % sorted({r["kind"] for r in left})
    return out


def overview_table(rows, c100):
    """Appendix table: every arm of the study, what it varies, how many runs and seeds, and the training time."""
    out = ["\\begin{tabular}{p{3.1cm}p{8.3cm}rrr}\\toprule", "arm & what is varied & runs & seeds & GPU-h \\\\\\midrule"]
    tot_runs = tot_hours = 0
    for arm, what, rs in overview_groups(rows, c100):
        if not rs:
            continue
        hours = sum(num(r, "train_hours") for r in rs if r["kind"] != "floor")
        tot_runs += len(rs)
        tot_hours += hours
        out.append("%s & %s & %d & %s & %s \\\\" % (arm, what, len(rs), seeds_label(rs), "%.1f" % hours if hours else "--"))
    out.append("\\midrule")
    out.append("total & & %d & & %.1f \\\\" % (tot_runs, tot_hours))
    out.append("\\bottomrule\\end{tabular}")
    return "\n".join(out)


def count_tests():
    """Number of unit tests in game/tests.py."""
    path = os.path.join(HERE, "..", "..", "game", "tests.py")
    with open(path) as f:
        return sum(1 for line in f if line.startswith("def test_"))


def number_macros(rows, c100):
    """numbers.tex: \\NTrained, \\NAll, \\NHours, \\NTests, \\NCifarHundred for the text of report.tex, so that no count is typed by hand."""
    pool = rows + c100
    trained = [r for r in pool if r["kind"] != "floor"]
    return "\n".join(["%% written by make_tables.py",
                      "\\newcommand{\\NTrained}{%d}" % len(trained),
                      "\\newcommand{\\NAll}{%d}" % len(pool),
                      "\\newcommand{\\NHours}{%d}" % round(sum(num(r, "train_hours") for r in trained)),
                      "\\newcommand{\\NTests}{%d}" % count_tests(),
                      "\\newcommand{\\NCifarHundred}{%d}" % len([r for r in c100 if r["kind"] != "floor"]),
                      ""])


def no_nan(x):
    """numbers.json is read by people and by other tools: a missing number is null, not NaN."""
    if isinstance(x, dict):
        return {k: no_nan(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [no_nan(v) for v in x]
    return None if isinstance(x, float) and x != x else x


def main():
    rows = load()
    for name, fn in (("table_main.tex", main_table), ("table_nshift.tex", nshift_table), ("table_arms.tex", arms_table),
                     ("table_relaxed.tex", relaxed_table), ("table_robust.tex", robust_table),
                     ("table_seeds.tex", seeds_table), ("table_quant.tex", quant_table),
                     ("table_sweep.tex", sweep_table), ("table_msym.tex", msym_table), ("table_aug.tex", aug_table)):
        with open(os.path.join(HERE, name), "w") as f:
            f.write(fn(rows) + "\n")
    c100 = load_c100()
    if c100:
        with open(os.path.join(HERE, "table_c100.tex"), "w") as f:
            f.write(c100_table(c100) + "\n")
    with open(os.path.join(HERE, "table_overview.tex"), "w") as f:
        f.write(overview_table(rows, c100) + "\n")
    with open(os.path.join(HERE, "numbers.tex"), "w") as f:
        f.write(number_macros(rows, c100))
    nums = numbers(rows)
    nums["information"] = offset_numbers(rows)
    nums["symbol_entropy"] = symbol_entropy_numbers()
    if c100:
        nums["cifar100"] = c100_numbers(c100)
    nums["runs_both_datasets"] = {"all": len(rows) + len(c100), "trained": len([r for r in rows + c100 if r["kind"] != "floor"]),
                                  "train_hours_total": sum(num(r, "train_hours") for r in rows + c100 if r["kind"] != "floor")}
    with open(os.path.join(HERE, "numbers.json"), "w") as f:
        json.dump(no_nan(nums), f, indent=1, sort_keys=True)
    print("wrote table_main.tex, table_nshift.tex, table_arms.tex, table_relaxed.tex, table_robust.tex, table_seeds.tex,"
          " table_quant.tex, table_sweep.tex, table_msym.tex, table_aug.tex%s, table_overview.tex, numbers.tex, numbers.json" % (", table_c100.tex" if c100 else ""))


if __name__ == "__main__":
    main()

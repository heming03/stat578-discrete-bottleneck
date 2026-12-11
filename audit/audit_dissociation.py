"""DISSOCIATION AUDIT (descriptive; applies no threshold; written 2026-12-05 for the brief's Priority 0).    python audit/audit_dissociation.py        (from the repository root; numpy and scipy only)

Question: across the recipe (weight 0.01), block CB (weights 0.1 and 0.3 throughout), block BT (weight 0.3 only in the warm-up: EP; only after it: LP) and block BW (a push to 0.3 at epoch 10, 25 or 50), do the
use of the codebook, the stability of the communication code and the quality of the Sender's backbone move together?
Independent of every gate, post hoc and figure script of game/: it reads only the raw per-run files (game/runs/<run>/readouts.json, metrics.csv) and the exports of symbols and Receiver representations
(game/runs_core/stability/{bt_codes,bw_codes,xt_raw,xu_raw,audit_end}.npz), and implements its own information estimate, intelligibility kappa, adjusted Rand index and intervals.
Per run:  used symbols; effective vocabulary exp(H) (readouts: symbol.exp_H) and H in bits; the word's usable information about the class (symbol.nats, bits) and the lookup accuracy; the clean-test game accuracy;
the InfoNCE bound log2 128 - CE/ln 2 on the clean test images (the information, in bits, that the symbol carries about the Receiver's other image; a critic-dependent lower bound; cosine scores / 0.1, the trainer's
three partitions); stability: kappa(25 -> end) as spoken (the accuracy of the epoch-25 symbols with the end Receiver above chance, divided by that Receiver's own, as in blocks XT and XU) and the adjusted Rand index of
the codes at epoch 25 and at the end; the Sender's and the Receiver's linear, MLP and k-NN probes (percent).  Per condition and policy: mean and 95% t interval over the seeds.  Stability is measured on other runs than the
probes for the recipe and for 0.3 throughout (the constant arms of block LG, three seeds; no snapshots exist for block CB's runs) and is marked so.
Contrasts: each condition against the recipe of the same policy, seed by seed (same initial weights; the seed is the unit), the policy gap G = full - crop of the Sender's linear probe, and the interaction
I = (full - crop) - (cont - crop_cont); and (T7, added for the final manuscript review) the full augmentation minus crop-and-flip at the same weight for every measure, paired by seed.
Output: audit/dissociation_audit.txt, audit/dissociation_audit.json, report/paper/tab_audit*.tex (means, differences from the recipe, the policy contrast, the matched seeds) and report/paper/numbers_audit.tex.
"""
import csv
import json
import math
import os
import re
import sys

import numpy as np
from scipy.stats import spearmanr
from scipy.stats import t as student_t

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
G = os.path.join(ROOT, "game")
N_CAND, V = 128, 128
SEEDS5 = range(5)
FILL_WEIGHT = {"CB 0.1": "0.1", "CB 0.3": "0.3"}
out_lines = []


def say(s=""):
    out_lines.append(s)
    print(s)


def J(path):
    return json.load(open(os.path.join(G, path)))


def seed_of(run):
    return int(re.search(r"_s(\d+)$", run).group(1))


def tci(x):
    """mean, lower, upper of the 95% t interval (nan when fewer than two values)"""
    x = np.asarray(x, float)
    m = float(x.mean())
    if len(x) < 2:
        return m, float("nan"), float("nan")
    h = float(student_t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / math.sqrt(len(x)))
    return m, m - h, m + h


def paired_by_seed(runs_a, rows_a, runs_b, rows_b, key):
    """a - b paired by seed over the seeds that the two lists have in common (the order of the lists does not matter): (mean, lower, upper of the 95% t interval, n)"""
    a = {seed_of(r): row[key] for r, row in zip(runs_a, rows_a)}
    b = {seed_of(r): row[key] for r, row in zip(runs_b, rows_b)}
    common = sorted(set(a) & set(b))
    m, lo, hi = tci([a[s] - b[s] for s in common])
    return m, lo, hi, len(common)


# ---------------------------------------------------------------- raw per-run files
def last_metric(run, key):
    rows = [r for r in csv.DictReader(open(os.path.join(G, "runs", run, "metrics.csv"))) if r.get(key) not in ("", None)]
    assert int(rows[-1]["epoch"]) == 99, run
    return float(rows[-1][key])


def probes_of(r):
    return {"s_lin": 100 * r["sender"]["linear"]["acc"], "s_mlp": 100 * r["sender"]["mlp"]["acc"], "s_knn": 100 * r["sender"]["knn"],
            "r_lin": 100 * r["receiver"]["linear"]["acc"], "r_mlp": 100 * r["receiver"]["mlp"]["acc"], "r_knn": 100 * r["receiver"]["knn"]}


def read_run(run):
    r = J("runs/%s/readouts.json" % run)
    s = r["symbol"]
    return {"used": float(s["used"]), "exp_H": float(s["exp_H"]), "H_bits": math.log2(s["exp_H"]), "class_bits": s["nats"] / math.log(2), "lookup_acc": 100 * s["lookup_acc"],
            "acc": last_metric(run, "test_acc"), "eta": last_metric(run, "eta"), "rank_s": last_metric(run, "rank_s"), **probes_of(r)}


# ---------------------------------------------------------------- our own estimators
def unit(a):
    a = np.asarray(a, np.float64)
    return a / np.sqrt((a ** 2).sum(1, keepdims=True))


def blocks_of(perms):
    return [p[i * N_CAND:(i + 1) * N_CAND].astype(np.int64) for p in perms for i in range(len(p) // N_CAND)]


def game_ce_acc(words, rep, emb, perms, tau):
    """words (n,) symbols, rep (n, d) unit rows (the Receiver), emb (d, V) unit columns: the mean cross-entropy of cosine scores / tau over the candidate sets, and the accuracy"""
    msg = emb[:, words].T.astype(np.float64)
    rep = rep.astype(np.float64)
    ce, hits, sets = 0.0, 0, 0
    for idx in blocks_of(perms):
        s = msg[idx] @ rep[idx].T                                  # row i: the message about image i against every candidate
        a = s / tau
        m = a.max(1, keepdims=True)
        lse = (m + np.log(np.exp(a - m).sum(1, keepdims=True)))[:, 0]
        ce += float((lse - np.diag(a)).mean())
        hits += int((s.argmax(1) == np.arange(N_CAND)).sum())
        sets += 1
    return ce / sets, hits / (sets * N_CAND)


def nce_bits(ce):
    return math.log2(N_CAND) - ce / math.log(2)


def accuracy_with(words, rep, emb, perms):
    return game_ce_acc(words, rep, emb, perms, 1.0)[1]


def renamed(frm, to):
    """each symbol of `frm` replaced by the symbol of `to` that it most often shares images with (ties: the smaller symbol)"""
    table = np.zeros((V, V), np.int64)
    np.add.at(table, (frm.astype(int), to.astype(int)), 1)
    return table.argmax(1)[frm.astype(int)]


def kappa(words_a, words_end, rep, emb, perms):
    """kappa(a -> end) as spoken: (accuracy of the symbols of snapshot a with the end Receiver - 1/128) / (accuracy of the end symbols - 1/128)"""
    chance = 1.0 / N_CAND
    return (accuracy_with(words_a, rep, emb, perms) - chance) / (accuracy_with(words_end, rep, emb, perms) - chance)


def ari(a, b):
    """adjusted Rand index of two labelings (Hubert and Arabie)"""
    a, b = np.unique(a, return_inverse=True)[1], np.unique(b, return_inverse=True)[1]
    table = np.zeros((a.max() + 1, b.max() + 1), np.int64)
    np.add.at(table, (a, b), 1)
    c2 = lambda x: x * (x - 1) / 2.0
    n = table.sum()
    sum_ij, sum_a, sum_b = c2(table).sum(), c2(table.sum(1)).sum(), c2(table.sum(0)).sum()
    expected = sum_a * sum_b / c2(n)
    return float((sum_ij - expected) / (0.5 * (sum_a + sum_b) - expected))


# ---------------------------------------------------------------- the conditions
def pol_prefix(policy):
    return "" if policy == "full" else "crop_"


def within_pearson(xs, ys):
    """Pearson correlation of the deviations from the group means, pooled over the groups (xs, ys: one array per condition)."""
    x = np.concatenate([np.asarray(a, dtype=float) - np.mean(a) for a in xs])
    y = np.concatenate([np.asarray(b, dtype=float) - np.mean(b) for b in ys])
    return float(np.corrcoef(x, y)[0, 1]) if x.std() > 0 and y.std() > 0 else float("nan")


def conditions():
    """(label, policy, probe runs, stability source) ; stability source = (kind, runs) with kind in bt, bw, lg"""
    c = []
    for pol in ("full", "crop"):
        c.append(("recipe", pol, ["%sV128_s%d" % (pol_prefix(pol), s) for s in SEEDS5], ("lg", ["lg_V128_%s_s%d" % ("FF" if pol == "full" else "CC", s) for s in range(3)])))
        for lab, w in FILL_WEIGHT.items():
            runs = ["cb_V128_%s_b%s_s%d" % (pol, w, s) for s in SEEDS5]
            c.append((lab, pol, runs, ("lg", ["lg_V128_full_b0.3_s%d" % s for s in range(3)]) if (lab == "CB 0.3" and pol == "full") else None))
        for arm, lab in (("ep", "BT EP"), ("lp", "BT LP")):
            runs = ["bt_V128_%s_%s_s%d" % (pol, arm, s) for s in SEEDS5]
            c.append((lab, pol, runs, ("bt", runs)))
    for p in (10, 25, 50):
        runs = ["bw_V128_full_p%d_s%d" % (p, s) for s in SEEDS5]
        c.append(("BW P=%d" % p, "full", runs, ("bw", runs)))
    runs = ["bw_V128_crop_p25_s%d" % s for s in range(3)]
    c.append(("BW P=25", "crop", runs, ("bw", runs)))
    return c


class Data:
    def __init__(self):
        st = os.path.join(G, "runs_core", "stability")
        self.z = {k: np.load(os.path.join(st, f), allow_pickle=False) for k, f in (("bt", "xu_raw.npz"), ("lg", "xt_raw.npz"), ("bw", "bw_codes.npz"))}
        audit = os.path.join(st, "audit_end.npz")
        self.z["audit"] = np.load(audit, allow_pickle=False) if os.path.exists(audit) else None          # the export of this audit (absent until it has run)
        self.perms = self.z["bt"]["perms"].astype(np.int64)
        assert (self.perms == self.z["lg"]["perms"].astype(np.int64)).all(), "the partitions differ between the exports"
        assert self.z["audit"] is None or (self.perms == self.z["audit"]["perms"]).all(), "the partitions differ between the exports"

    def end_listener(self, run, kind):
        """the end Receiver's unit representations (n, 128), unit symbol embeddings (128, 128) and the end symbols"""
        if kind in ("bt", "lg"):
            z = self.z[kind]
            return z["%s:z:final" % run].astype(np.float64), z["%s:E:final" % run].astype(np.float64), z["%s:codes:final" % run].astype(np.int64)
        a = self.z["audit"]
        return a["%s:z" % run].astype(np.float64), a["%s:E" % run].astype(np.float64), a["%s:codes" % run].astype(np.int64)

    def codes(self, run, kind, epoch):
        if kind in ("bt", "lg"):
            return self.z[kind]["%s:codes:%s" % (run, epoch)].astype(np.int64)
        return self.z["bw"]["%s:%s" % (run, epoch)].astype(np.int64)

    def stability(self, run, kind):
        rep, emb, end = self.end_listener(run, kind)
        rep = unit(rep)
        a25 = self.codes(run, kind, "25")
        end_codes = self.codes(run, kind, "final")
        return {"kappa25": kappa(a25, end_codes, rep, emb, self.perms), "ari25": ari(a25, end_codes), "own_acc": accuracy_with(end_codes, rep, emb, self.perms)}

    def nce(self, run, kind):
        """clean-test InfoNCE bound in bits and the accuracy at the end, from the stored Receiver representations (bt, lg, bw) or the export's own CE (the recipe, block CB)"""
        a = self.z["audit"]
        if kind == "audit" and "%s:ce" % run in a.files:
            return nce_bits(float(a["%s:ce" % run])), float(a["%s:acc" % run])
        rep, emb, end = self.end_listener(run, kind)
        ce, acc = game_ce_acc(end, unit(rep), emb, self.perms, 0.1)
        return nce_bits(ce), acc


def main():
    d = Data()
    cond = conditions()
    per, table = {}, {}
    say("DISSOCIATION AUDIT (descriptive; no threshold; independent of the gates and post hoc scripts)")
    say("")
    for label, pol, runs, stab in cond:
        rows = []
        for run in runs:
            r = read_run(run)
            audit_has = "%s:ce" % run in d.z["audit"].files
            r["nce_bits"], r["audit_acc"] = d.nce(run, "audit" if audit_has else ("bw" if run.startswith("bw_") else "bt"))
            assert abs(r["audit_acc"] - r["acc"]) < 0.005, ("the recomputed game accuracy differs from metrics.csv", run, r["audit_acc"], r["acc"])
            rows.append(r)
            per[run] = r
        sr = []
        if stab is not None:
            kind, sruns = stab
            for run in sruns:
                s = d.stability(run, kind)
                sr.append(s)
                per[run] = dict(per.get(run, {}), **s)
        table[(label, pol)] = {"runs": runs, "rows": rows, "stab": sr, "stab_runs": stab[1] if stab else []}
    # ----- the pipeline check on the information estimate: the Mac's numpy value against the export's own cross-entropy for the BW runs, and the end accuracies against metrics.csv
    worst = 0.0
    for run in [r for r in per if r.startswith("bw_")]:
        worst = max(worst, abs(nce_bits(float(d.z["audit"]["%s:ce" % run])) - d.nce(run, "bw")[0]))
    say("pipeline: the largest difference between the InfoNCE bound of the export (float32) and the one recomputed here from the stored Receiver representations (float16) for the 18 runs of block BW: %.2g bits; the clean-test accuracy of every run is within 0.005 of metrics.csv" % worst)
    assert worst < 5e-3, worst
    cols = [("used", "used", "%.1f"), ("exp_H", "eff.voc", "%.1f"), ("H_bits", "H bits", "%.2f"), ("class_bits", "cls bits", "%.2f"), ("acc", "acc", "%.3f"), ("nce_bits", "NCE bits", "%.2f"),
            ("s_lin", "S lin", "%.2f"), ("s_knn", "S knn", "%.2f"), ("s_mlp", "S mlp", "%.2f"), ("r_lin", "R lin", "%.2f"), ("r_knn", "R knn", "%.2f"), ("r_mlp", "R mlp", "%.2f")]
    say("")
    say("T1. condition means over the seeds (95% t interval in the JSON); stability on the runs named in the last columns: kappa(25 -> end) as spoken, ARI of the codes at epoch 25 and the end")
    say("  %-9s %-5s %s %8s %8s  %s" % ("condition", "pol", " ".join("%8s" % c[1] for c in cols), "kappa25", "ARI25", "stability runs"))
    res = {}
    for (label, pol), v in table.items():
        mean = {k: tci([r[k] for r in v["rows"]]) for k, _, _ in cols}
        st = {k: tci([s[k] for s in v["stab"]]) for k in ("kappa25", "ari25")} if v["stab"] else None
        res["%s|%s" % (label, pol)] = {"n": len(v["rows"]), "means": {k: list(m) for k, m in mean.items()}, "stability": ({k: list(m) for k, m in st.items()} if st else None), "stab_n": len(v["stab"])}
        say("  %-9s %-5s %s %8s %8s  %s" % (label, pol, " ".join(("%8s" % (f % mean[k][0])) for k, _, f in cols), ("%.2f" % st["kappa25"][0]) if st else "-", ("%.2f" % st["ari25"][0]) if st else "-",
            ("n=%d: %s" % (len(v["stab"]), v["stab_runs"][0].rsplit("_s", 1)[0])) if v["stab"] else "not measured"))
    # ----- T2: contrasts against the recipe, seed by seed
    say("")
    say("T2. each condition minus the recipe of the same policy, mean [95% t interval] over the seeds in common (n = 5; stability: seeds 0-2 for the recipe, so n = 3; BW crop n = 3)")
    keys = [("H_bits", "H bits", "%+.2f"), ("exp_H", "eff.voc", "%+.1f"), ("class_bits", "class bits", "%+.2f"), ("acc", "acc", "%+.3f"), ("nce_bits", "NCE bits", "%+.2f"), ("s_lin", "S lin", "%+.2f"), ("s_knn", "S knn", "%+.2f"),
            ("r_lin", "R lin", "%+.2f"), ("r_knn", "R knn", "%+.2f")]
    contrasts = {}
    for (label, pol), v in table.items():
        if label == "recipe":
            continue
        base = table[("recipe", pol)]
        sd = {seed_of(r): row for r, row in zip(v["runs"], v["rows"])}
        bd = {seed_of(r): row for r, row in zip(base["runs"], base["rows"])}
        common = sorted(set(sd) & set(bd))
        cell = {}
        for k, _, _ in keys:
            cell[k] = list(tci([sd[s][k] - bd[s][k] for s in common]))
        if v["stab"] and base["stab"]:
            ssd = {seed_of(r): s for r, s in zip(v["stab_runs"], v["stab"])}
            bsd = {seed_of(r): s for r, s in zip(base["stab_runs"], base["stab"])}
            cs = sorted(set(ssd) & set(bsd))
            if len(cs) >= 2:
                cell["kappa25"] = list(tci([ssd[s]["kappa25"] - bsd[s]["kappa25"] for s in cs]))
                cell["ari25"] = list(tci([ssd[s]["ari25"] - bsd[s]["ari25"] for s in cs]))
        contrasts["%s|%s" % (label, pol)] = {"n": len(common), "d": cell}
        say("  %-9s %-5s n=%d  %s%s" % (label, pol, len(common), "  ".join("%s %s [%s, %s]" % (name, f % cell[k][0], f % cell[k][1], f % cell[k][2]) for k, name, f in keys[:6]),
            ("  kappa %+.2f [%+.2f, %+.2f]" % tuple(cell["kappa25"])) if "kappa25" in cell else ""))
        say("  %-9s %-5s       %s" % ("", "", "  ".join("%s %s [%s, %s]" % (name, f % cell[k][0], f % cell[k][1], f % cell[k][2]) for k, name, f in keys[6:])))
    # ----- T3: the policy gap and the interaction
    say("")
    say("T3. the policy gap G = full - crop of the Sender's linear probe, and the interaction I = (full - crop) - (cont - crop_cont) (points), per seed, mean [95% t interval]; BW has crop at P = 25 only (n = 3)")
    cont = {seed_of(r): probes_of(J("runs/%s/readouts.json" % r))["s_lin"] for r in ["cont_s%d" % s for s in SEEDS5]}
    ccont = {seed_of(r): probes_of(J("runs/%s/readouts.json" % r))["s_lin"] for r in ["crop_cont_s%d" % s for s in SEEDS5]}
    pairs = [("recipe", "recipe", "recipe"), ("CB 0.1", "CB 0.1", "CB 0.1"), ("CB 0.3", "CB 0.3", "CB 0.3"), ("BT EP", "BT EP", "BT EP"), ("BT LP", "BT LP", "BT LP"), ("BW P=25", "BW P=25", "BW P=25")]
    gap = {}
    for lab, fl, cl in pairs:
        f = {seed_of(r): row["s_lin"] for r, row in zip(table[(fl, "full")]["runs"], table[(fl, "full")]["rows"])}
        c = {seed_of(r): row["s_lin"] for r, row in zip(table[(cl, "crop")]["runs"], table[(cl, "crop")]["rows"])}
        common = sorted(set(f) & set(c))
        g = [f[s] - c[s] for s in common]
        i = [(f[s] - c[s]) - (cont[s] - ccont[s]) for s in common]
        gap[lab] = {"n": len(common), "G": list(tci(g)), "I": list(tci(i))}
        say("  %-9s n=%d  G %+6.2f [%+.2f, %+.2f]   I %+6.2f [%+.2f, %+.2f]" % ((lab, len(common)) + tuple(gap[lab]["G"]) + tuple(gap[lab]["I"])))
    # ----- T4: across conditions
    say("")
    say("T4. Spearman correlations across the condition means within a policy (descriptive; 8 full conditions, 6 crop-and-flip; many are the same runs seen through different measures)")
    axes = [("H_bits", "H bits"), ("used", "used"), ("nce_bits", "NCE bits"), ("acc", "acc"), ("class_bits", "class bits")]
    reps = [("s_lin", "S lin"), ("s_knn", "S knn"), ("r_lin", "R lin")]
    corr = {}
    for pol in ("full", "crop"):
        labs = [k for k in table if k[1] == pol]
        for ak, an in axes:
            row = []
            for rk, rn in reps:
                x = [res["%s|%s" % k]["means"][ak][0] for k in labs]
                y = [res["%s|%s" % k]["means"][rk][0] for k in labs]
                rho = float(spearmanr(x, y)[0])
                row.append((rn, rho))
                corr["%s|%s|%s" % (pol, ak, rk)] = rho
            say("  %-5s n=%d  %-10s vs %s" % (pol, len(labs), an, "  ".join("%s %+.2f" % r for r in row)))
    # ----- T4b: stability (kappa) against the probes, across the full-policy conditions where kappa was measured
    kl = [k for k in table if k[1] == "full" and res["%s|%s" % k]["stability"]]
    kcorr = {}
    row = []
    for rk, rn in reps:
        x = [res["%s|%s" % k]["stability"]["kappa25"][0] for k in kl]
        y = [res["%s|%s" % k]["means"][rk][0] for k in kl]
        kcorr[rk] = float(spearmanr(x, y)[0])
        row.append("%s %+.2f" % (rn, kcorr[rk]))
    say("T4b. stability against the probes, across the %d full-policy conditions where kappa(25 -> end) was measured (descriptive): Spearman of kappa25 vs %s" % (len(kl), "  ".join(row)))
    kcorr["n"] = len(kl)
    # ----- T5: how far can utilization go?
    say("")
    say("T5. what a fully used codebook could add (the recipe against 0.3 throughout, the same seeds): the change in the probe per bit of message entropy, and the gain at the 7-bit maximum, against the policy gap and the interaction")
    bound = {}
    for pol in ("full", "crop"):
        a, b = res["recipe|%s" % pol]["means"], res["CB 0.3|%s" % pol]["means"]
        dh = b["H_bits"][0] - a["H_bits"][0]
        dp = b["s_lin"][0] - a["s_lin"][0]
        slope = dp / dh
        gain_max = slope * (math.log2(V) - a["H_bits"][0])
        bound[pol] = {"delta_H": dh, "delta_probe": dp, "points_per_bit": slope, "gain_at_7_bits": gain_max}
        say("  %-5s H %.2f -> %.2f bits (%+.2f), Sender linear probe %.2f -> %.2f (%+.2f): %.2f points per bit; at 7 bits %+.2f points in all" % (pol, a["H_bits"][0], b["H_bits"][0], dh, a["s_lin"][0], b["s_lin"][0], dp, slope, gain_max))
    say("  against the policy gap G = %.2f points and the interaction I = %+.2f points of the recipe" % (gap["recipe"]["G"][0], gap["recipe"]["I"][0]))
    # ----- T6: the same question inside the conditions (run level): residuals from the condition mean, pooled over the conditions of a policy
    say("")
    say("T6. within-condition coupling (descriptive): each run's value minus its condition mean, pooled over the conditions of a policy; Pearson r of use or communication against the representation readouts, with a 95% bootstrap interval that resamples the runs inside each condition (2000 resamples, seed 0)")
    rng = np.random.default_rng(0)
    within = {}
    for pol in ("full", "crop"):
        labs = [k for k in table if k[1] == pol and len(table[k]["rows"]) >= 3]
        for ak, an in axes:
            for rk, rn in reps:
                def pooled(index_sets):
                    return within_pearson([[table[k]["rows"][i][ak] for i in idx] for k, idx in zip(labs, index_sets)],
                                          [[table[k]["rows"][i][rk] for i in idx] for k, idx in zip(labs, index_sets)])
                base = [list(range(len(table[k]["rows"]))) for k in labs]
                r0 = pooled(base)
                boots = []
                for _ in range(2000):
                    boots.append(pooled([rng.integers(0, len(b), len(b)).tolist() for b in base]))
                lo, hi = np.nanpercentile(boots, [2.5, 97.5])
                within["%s|%s|%s" % (pol, ak, rk)] = [r0, float(lo), float(hi), sum(len(b) for b in base)]
            row = ["%s %+.2f [%+.2f, %+.2f]" % (rn, *within["%s|%s|%s" % (pol, ak, rk)][:3]) for rk, rn in reps]
            say("  %-5s %-10s (n=%d runs in %d conditions)  %s" % (pol, an, within["%s|%s|%s" % (pol, ak, reps[0][0])][3], len(labs), "   ".join(row)))
    # ----- T3b: the interaction on every readout
    say("")
    say("T3b. the interaction I_m = (full - crop) - (cont - crop_cont) on each readout m (points), mean [95% t interval] over the seeds in common")
    cont_all = {r: probes_of(J("runs/%s/readouts.json" % r)) for r in ["cont_s%d" % s for s in SEEDS5] + ["crop_cont_s%d" % s for s in SEEDS5]}
    rname = {"s_lin": "Sender linear", "s_mlp": "Sender MLP", "s_knn": "Sender kNN", "r_lin": "Receiver linear", "r_mlp": "Receiver MLP", "r_knn": "Receiver kNN"}
    inter = {}
    for lab, fl, cl in pairs:
        f = {seed_of(r): row for r, row in zip(table[(fl, "full")]["runs"], table[(fl, "full")]["rows"])}
        c = {seed_of(r): row for r, row in zip(table[(cl, "crop")]["runs"], table[(cl, "crop")]["rows"])}
        common = sorted(set(f) & set(c))
        inter[lab] = {m: list(tci([(f[s][m] - c[s][m]) - (cont_all["cont_s%d" % s][m] - cont_all["crop_cont_s%d" % s][m]) for s in common])) for m in rname}
        say("  %-9s n=%d  %s" % (lab, len(common), "  ".join("%s %+.2f [%+.2f, %+.2f]" % ((rname[m],) + tuple(inter[lab][m])) for m in rname)))
    # ----- T7: full minus crop-and-flip at the same weight, paired by seed (the comparison of Section 4)
    say("")
    say("T7. full minus crop-and-flip at the same usage-balance weight, paired by seed (same initial weights and batches under both policies), mean [95% t interval]; BW P=25 has three crop seeds")
    pkeys = [("used", "used", "%+.1f"), ("exp_H", "eff.voc", "%+.1f"), ("H_bits", "H bits", "%+.2f"), ("nce_bits", "NCE bits", "%+.2f"), ("acc", "acc", "%+.3f"), ("class_bits", "class bits", "%+.2f"),
             ("s_lin", "S lin", "%+.1f"), ("s_knn", "S knn", "%+.1f"), ("r_lin", "R lin", "%+.1f")]
    policy = {}
    for lab in ("recipe", "CB 0.1", "CB 0.3", "BT EP", "BT LP", "BW P=25"):
        f, c = table[(lab, "full")], table[(lab, "crop")]
        cell, n = {}, 0
        for k, _, _ in pkeys:
            m, lo, hi, n = paired_by_seed(f["runs"], f["rows"], c["runs"], c["rows"], k)
            cell[k] = [m, lo, hi]
        fs = {seed_of(r): row for r, row in zip(f["runs"], f["rows"])}
        cs = {seed_of(r): row for r, row in zip(c["runs"], c["rows"])}
        common = sorted(set(fs) & set(cs))
        sign = {"acc_crop_higher": sum(1 for s in common if cs[s]["acc"] > fs[s]["acc"]), "nce_crop_higher": sum(1 for s in common if cs[s]["nce_bits"] > fs[s]["nce_bits"]), "n": len(common),
                "probe_gap_min": min(fs[s]["s_lin"] - cs[s]["s_lin"] for s in common), "probe_gap_max": max(fs[s]["s_lin"] - cs[s]["s_lin"] for s in common), "dH_absmax": max(abs(fs[s]["H_bits"] - cs[s]["H_bits"]) for s in common)}
        policy[lab] = {"n": n, "d": cell, "sign": sign}
        say("  %-8s n=%d  %s" % (lab, n, "  ".join("%s %s [%s, %s]" % (name, fm % cell[k][0], fm % cell[k][1], fm % cell[k][2]) for k, name, fm in pkeys)))
        say("  %-8s      seeds in which the crop-only word has the higher game accuracy: %d of %d; the higher InfoNCE bound: %d of %d" % ("", sign["acc_crop_higher"], sign["n"], sign["nce_crop_higher"], sign["n"]))
    # ----- R: recomputation against the values stored by the earlier scripts
    say("")
    say("R. recomputation against the values stored by earlier scripts (posthoc_bt.json, posthoc_bt_readouts.json, posthoc_bw.json, xu_verdict.json)")
    mism = []

    def chk(label, mine, stored, tol):
        ok = abs(mine - stored) <= tol
        out_lines.append("  %-9s %-74s recomputed %10.4f  stored %10.4f  (tol %.0e)" % ("OK" if ok else "MISMATCH", label, mine, stored, tol))
        print(out_lines[-1])
        if not ok:
            mism.append(label)

    cmap = {"0.01 throughout (recipe)": "recipe", "0.01, then 0.3 from epoch 5 (LP)": "BT LP", "0.1 throughout (CB)": "CB 0.1", "0.3, then 0.01 from epoch 5 (EP)": "BT EP", "0.3 throughout (CB)": "CB 0.3"}
    hist = J("runs_core/posthoc_bt.json")["history"]
    for lab, key in cmap.items():
        h = hist[lab]
        chk("%s: interaction mean" % key, gap[key]["I"][0], h["interaction"]["mean"], 1e-6)
        chk("%s: interaction, lower end of the 95%% interval" % key, gap[key]["I"][1], h["interaction"]["ci95"][0], 2e-3)
        chk("%s: symbols used, full" % key, res["%s|full" % key]["means"]["used"][0], h["full"]["used"], 1e-9)
        chk("%s: Sender linear probe, crop" % key, res["%s|crop" % key]["means"]["s_lin"][0], h["crop"]["probe"], 1e-6)
        chk("%s: game accuracy, full" % key, res["%s|full" % key]["means"]["acc"][0], h["full"]["acc"], 1e-9)
    rd = J("runs_core/posthoc_bt_readouts.json")
    sname = {"s_lin": "sender linear (registered)", "s_mlp": "sender MLP", "s_knn": "sender kNN", "r_lin": "receiver linear", "r_mlp": "receiver MLP", "r_knn": "receiver kNN"}
    for m, nm in sname.items():
        for key, stored_key in (("recipe", "0.01"), ("CB 0.3", "0.3"), ("BT EP", "ep"), ("BT LP", "lp")):
            chk("%s on %s: mean" % (key, nm), inter[key][m][0], rd[nm][stored_key]["mean"], 1e-6)
    bw = J("runs_core/posthoc_bw.json")["crop_p25_interaction"]
    chk("BW P=25 crop-and-flip: interaction mean", gap["BW P=25"]["I"][0], bw["mean"], 1e-6)
    chk("BW P=25 crop-and-flip: lower end of the interval", gap["BW P=25"]["I"][1], bw["ci95"][0], 1e-6)
    xd = J("runs_core/xu_verdict.json")["XU-D"]["runs"]
    for label, pol, runs, stab in cond:
        if stab is not None and stab[0] in ("bt", "lg"):
            for run, sv in zip(stab[1], table[(label, pol)]["stab"]):
                chk("kappa(25 -> end), %s" % run, sv["kappa25"], xd[run]["kappa_25"], 1e-4)
    say("  recomputation: %d value(s) differ" % len(mism))
    cont_drop = float(np.mean([cont[k] - ccont[k] for k in sorted(set(cont) & set(ccont))]))
    say("the continuous message loses %.2f points of the Sender linear probe when the colour jitter is removed (mean over the seeds in common)" % cont_drop)
    out = {"conditions": res, "contrasts": contrasts, "gap_and_interaction": gap, "interaction_by_readout": inter, "spearman": corr, "bound": bound, "pipeline_bits": worst, "continuous_drop": cont_drop, "within_condition": within, "kappa_spearman": kcorr,
           "policy_contrast": policy, "mismatches": mism}
    json.dump(out, open(os.path.join(ROOT, "audit", "dissociation_audit.json"), "w"), indent=1)
    write_table(res, gap)
    write_main_table(res, gap)
    write_diff_tables(contrasts)
    write_policy_table(res, policy)
    write_seed_table(table)
    nrecomp = len([l for l in out_lines if l.lstrip().startswith(("OK", "MISMATCH"))])
    write_macros(res, gap, inter, bound, contrasts, corr, nrecomp, len(mism), cont_drop, within, kcorr, policy)
    open(os.path.join(ROOT, "audit", "dissociation_audit.txt"), "w").write("\n".join(out_lines) + "\n")


def write_table(res, gap):
    """report/paper/tab_audit.tex: the condition means that the appendix quotes"""
    path = os.path.join(ROOT, "report", "paper")
    if not os.path.isdir(path):
        return
    rows = [r"\begin{tabular}{llrrrrrrrr}", r"\toprule", r"condition & policy & used & eff.\ voc. & class bits & game acc. & NCE bits & $\kappa_{25}$ & Sender probe & Receiver probe \\", r"\midrule"]
    order = ["recipe", "CB 0.1", "CB 0.3", "BT EP", "BT LP", "BW P=10", "BW P=25", "BW P=50"]
    for pol in ("full", "crop"):
        for lab in order:
            key = "%s|%s" % (lab, pol)
            if key not in res:
                continue
            m = res[key]["means"]
            k = res[key]["stability"]
            rows.append("%s & %s & %.0f & %.0f & %.2f & %.3f & %.2f & %s & %.1f & %.1f \\\\" % (lab.replace("BW P=", "BW $P{=}$"), pol, m["used"][0], m["exp_H"][0], m["class_bits"][0], m["acc"][0], m["nce_bits"][0],
                        ("%.2f" % k["kappa25"][0]).replace("-", "$-$") if k else "--", m["s_lin"][0], m["r_lin"][0]))
        if pol == "full":
            rows.append(r"\midrule")
    rows += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(path, "tab_audit.tex"), "w").write("\n".join(rows) + "\n")


def write_diff_tables(contrasts):
    """report/paper/tab_audit_diff_a.tex and _b.tex: each condition minus the recipe of the same policy (paired by seed), mean and 95% t interval"""
    path = os.path.join(ROOT, "report", "paper")
    if not os.path.isdir(path):
        return
    order = ["CB 0.1", "CB 0.3", "BT EP", "BT LP", "BW P=10", "BW P=25", "BW P=50"]

    def cell(c, k, f):
        if k not in c["d"]:
            return "--"
        m, lo, hi = c["d"][k]
        sgn = lambda v: (f % v).replace("-", "$-$")
        return "%s [%s, %s]" % (("%+" + f[1:]) % m if m >= 0 else sgn(m), sgn(lo), sgn(hi))

    def table(cols, header):
        rows = [r"\setlength{\tabcolsep}{4pt}\begin{tabular}{llr%s}" % ("r" * len(cols)), r"\toprule", "condition & policy & $n$ & " + " & ".join(header) + r" \\", r"\midrule"]
        for pol in ("full", "crop"):
            for lab in order:
                key = "%s|%s" % (lab, pol)
                if key not in contrasts:
                    continue
                c = contrasts[key]
                rows.append("%s & %s & %d & %s \\\\" % (lab.replace("BW P=", "BW $P{=}$"), pol, c["n"], " & ".join(cell(c, k, f) for k, f in cols)))
            if pol == "full":
                rows.append(r"\midrule")
        rows += [r"\bottomrule", r"\end{tabular}"]
        return "\n".join(rows) + "\n"

    open(os.path.join(path, "tab_audit_diff_a.tex"), "w").write(table([("H_bits", "%.2f"), ("class_bits", "%.2f"), ("acc", "%.3f"), ("nce_bits", "%.2f"), ("kappa25", "%.2f")], ["$H$ (bit)", "class (bit)", "game acc.", "NCE (bit)", "$\\kappa_{25}$"]))
    open(os.path.join(path, "tab_audit_diff_b.tex"), "w").write(table([("s_lin", "%.2f"), ("s_knn", "%.2f"), ("r_lin", "%.2f"), ("r_knn", "%.2f")], ["Sender linear", "Sender kNN", "Receiver linear", "Receiver kNN"]))


def write_policy_table(res, policy):
    """report/paper/tab_audit_policy.tex: the full augmentation against crop-and-flip at 0.3 throughout and at the recipe's weight; the difference is paired by seed (Section 4)"""
    path = os.path.join(ROOT, "report", "paper")
    if not os.path.isdir(path):
        return

    def sgn(f, v, plus=False):
        t = f % v
        if t.startswith("-"):
            return "$-$" + t[1:]
        return ("+" + t) if plus else t

    meas = [("used", "symbols used (of 128)", "%.1f"), ("exp_H", "effective vocabulary $e^{H}$", "%.1f"), ("H_bits", "message entropy $H$ (bit)", "%.2f"), ("nce_bits", "InfoNCE bound (bit)", "%.2f"),
            ("acc", "clean-image game accuracy", "%.3f"), ("class_bits", "word's class information (bit)", "%.2f"), ("s_lin", "Sender linear probe (\\%)", "%.1f"), ("s_knn", "Sender $k$-NN probe (\\%)", "%.1f"),
            ("r_lin", "Receiver linear probe (\\%)", "%.1f")]
    rows = [r"\setlength{\tabcolsep}{2.8pt}\begin{tabular}{lrrr@{\hspace{10pt}}rrr}", r"\toprule",
            r" & \multicolumn{3}{c}{0.3 throughout} & \multicolumn{3}{c}{0.01 throughout (the recipe)} \\", r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
            r" & full & crop-and-flip & full $-$ crop-and-flip [95\% $t$] & full & crop-and-flip & full $-$ crop-and-flip [95\% $t$] \\", r"\midrule"]
    for mk, name, f in meas:
        cells = []
        for lab in ("CB 0.3", "recipe"):
            m_full = res["%s|full" % lab]["means"][mk][0]
            m_crop = res["%s|crop" % lab]["means"][mk][0]
            d, lo, hi = policy[lab]["d"][mk]
            cells += [f % m_full, f % m_crop, "%s [%s, %s]" % (sgn(f, d, True), sgn(f, lo), sgn(f, hi))]
        rows.append("%s & %s \\\\" % (name, " & ".join(cells)))
    rows += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(path, "tab_audit_policy.tex"), "w").write("\n".join(rows) + "\n")


def write_seed_table(table):
    """report/paper/tab_audit_seeds.tex: the matched seeds of Table 1 at weight 0.3 throughout, 'full / crop-and-flip' in a cell (every seed, so that 'in every seed' can be read off)"""
    path = os.path.join(ROOT, "report", "paper")
    if not os.path.isdir(path):
        return
    f, c = table[("CB 0.3", "full")], table[("CB 0.3", "crop")]
    fs = {seed_of(r): row for r, row in zip(f["runs"], f["rows"])}
    cs = {seed_of(r): row for r, row in zip(c["runs"], c["rows"])}
    rows = [r"\setlength{\tabcolsep}{4pt}\begin{tabular}{rrrrrrr}", r"\toprule", r"seed & symbols used & $H$ (bit) & InfoNCE (bit) & game acc. & class (bit) & Sender probe (\%) \\", r" & \multicolumn{6}{c}{full / crop-and-flip} \\", r"\midrule"]
    for sd in sorted(set(fs) & set(cs)):
        cells = ["%s / %s" % (fm % fs[sd][k], fm % cs[sd][k]) for k, fm in (("used", "%.0f"), ("H_bits", "%.2f"), ("nce_bits", "%.2f"), ("acc", "%.3f"), ("class_bits", "%.2f"), ("s_lin", "%.1f"))]
        rows.append("%d & %s \\\\" % (sd, " & ".join(cells)))
    rows += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(path, "tab_audit_seeds.tex"), "w").write("\n".join(rows) + "\n")


CODES = {"recipe": "rec", "CB 0.1": "cba", "CB 0.3": "cbb", "BT EP": "ep", "BT LP": "lp", "BW P=10": "pa", "BW P=25": "pb", "BW P=50": "pc"}
MEASURES = {"used": ("Used", "%.0f"), "exp_H": ("Eff", "%.0f"), "H_bits": ("Hb", "%.2f"), "class_bits": ("Cls", "%.2f"), "acc": ("Acc", "%.3f"), "nce_bits": ("Nce", "%.2f"), "s_lin": ("Slin", "%.1f"),
            "s_knn": ("Sknn", "%.1f"), "s_mlp": ("Smlp", "%.1f"), "r_lin": ("Rlin", "%.1f"), "r_knn": ("Rknn", "%.1f"), "r_mlp": ("Rmlp", "%.1f")}


def write_macros(res, gap, inter, bound, contrasts, corr, nrecomp, nmism, cont_drop, within, kcorr, policy):
    """report/paper/numbers_audit.tex: every number of this audit that the text quotes, named N AU <condition> <policy> <measure>; generated, not typed"""
    path = os.path.join(ROOT, "report", "paper")
    if not os.path.isdir(path):
        return
    out = ["% GENERATED by audit/audit_dissociation.py from game/runs and game/runs_core/stability: do not edit.  Names: \\NAU<condition><F|C policy><measure>; conditions rec, cba, cbb, ep, lp, pa (push at 10), pb (25), pc (50).", ""]
    for lab, code in CODES.items():
        for pol, letter in (("full", "F"), ("crop", "C")):
            key = "%s|%s" % (lab, pol)
            if key not in res:
                continue
            for mk, (mn, f) in MEASURES.items():
                out.append("\\newcommand{\\NAU%s%s%s}{%s}" % (code, letter, mn, f % res[key]["means"][mk][0]))
            if res[key]["stability"]:
                out.append("\\newcommand{\\NAU%s%sKap}{%.2f}" % (code, letter, res[key]["stability"]["kappa25"][0]))
                out.append("\\newcommand{\\NAU%s%sAri}{%.2f}" % (code, letter, res[key]["stability"]["ari25"][0]))
    for lab, code in (("recipe", "rec"), ("CB 0.1", "cba"), ("CB 0.3", "cbb"), ("BT EP", "ep"), ("BT LP", "lp"), ("BW P=25", "pb")):
        g = gap[lab]
        out.append("\\newcommand{\\NAUg%s}{%.1f}" % (code, g["G"][0]))
        for k, nm in (("I", "i"),):
            out.append("\\newcommand{\\NAU%s%s}{%.1f}" % (nm, code, g[k][0]))
            out.append("\\newcommand{\\NAU%s%sLo}{%.1f}" % (nm, code, g[k][1]))
            out.append("\\newcommand{\\NAU%s%sHi}{%.1f}" % (nm, code, g[k][2]))
        for m, mn in (("s_knn", "Sknn"), ("r_lin", "Rlin"), ("r_knn", "Rknn"), ("s_mlp", "Smlp"), ("r_mlp", "Rmlp")):
            out.append("\\newcommand{\\NAUi%s%s}{%.1f}" % (code, mn, inter[lab][m][0]))
    # the probe gap of the filled codebooks and the bound of T5
    out.append("\\newcommand{\\NAUcbbGap}{%.1f}" % gap["CB 0.3"]["G"][0])
    out.append("\\newcommand{\\NAUrecGap}{%.1f}" % gap["recipe"]["G"][0])
    for pol, letter in (("full", "F"), ("crop", "C")):
        b = bound[pol]
        out.append("\\newcommand{\\NAUbound%s}{%.1f}" % (letter, b["gain_at_7_bits"]))
        out.append("\\newcommand{\\NAUslope%s}{%.1f}" % (letter, b["points_per_bit"]))
        out.append("\\newcommand{\\NAUdH%s}{%.1f}" % (letter, b["delta_H"]))
        out.append("\\newcommand{\\NAUdProbe%s}{%.1f}" % (letter, b["delta_probe"]))
    # paired differences from the recipe of the same policy (T2): mean and 95% t interval, named \NAUd<condition><policy><measure>[Lo|Hi]
    dmeasures = {"H_bits": "Hb", "exp_H": "Eff", "class_bits": "Cls", "acc": "Acc", "nce_bits": "Nce", "s_lin": "Slin", "s_knn": "Sknn", "r_lin": "Rlin", "r_knn": "Rknn", "kappa25": "Kap"}
    fmt = {"H_bits": "%.2f", "exp_H": "%.0f", "class_bits": "%.2f", "acc": "%.3f", "nce_bits": "%.2f", "s_lin": "%.1f", "s_knn": "%.1f", "r_lin": "%.1f", "r_knn": "%.1f", "kappa25": "%.2f"}

    def signed(f, v):
        t = f % v
        return ("\\ensuremath{-}" + t[1:]) if t.startswith("-") else t

    for lab, code in CODES.items():
        for pol, letter in (("full", "F"), ("crop", "C")):
            key = "%s|%s" % (lab, pol)
            if key not in contrasts:
                continue
            for mk, mn in dmeasures.items():
                if mk not in contrasts[key]["d"]:
                    continue
                m, lo, hi = contrasts[key]["d"][mk]
                out.append("\\newcommand{\\NAUd%s%s%s}{%s}" % (code, letter, mn, signed(fmt[mk], m)))
                out.append("\\newcommand{\\NAUd%s%s%sLo}{%s}" % (code, letter, mn, signed(fmt[mk], lo)))
                out.append("\\newcommand{\\NAUd%s%s%sHi}{%s}" % (code, letter, mn, signed(fmt[mk], hi)))
    # T7: full minus crop-and-flip at the same weight, paired by seed: \NAUpol<condition><measure>[Lo|Hi], and the seeds in which the crop-only word is ahead on accuracy and on the InfoNCE bound
    pmeasures = {"used": ("Used", "%.1f"), "exp_H": ("Eff", "%.1f"), "H_bits": ("Hb", "%.2f"), "nce_bits": ("Nce", "%.2f"), "acc": ("Acc", "%.3f"), "class_bits": ("Cls", "%.2f"), "s_lin": ("Slin", "%.1f"),
                 "s_knn": ("Sknn", "%.1f"), "r_lin": ("Rlin", "%.1f")}
    for lab, code in CODES.items():
        if lab not in policy:
            continue
        for mk, (mn, f) in pmeasures.items():
            m, lo, hi = policy[lab]["d"][mk]
            out.append("\\newcommand{\\NAUpol%s%s}{%s}" % (code, mn, signed(f, m)))
            out.append("\\newcommand{\\NAUpol%s%sLo}{%s}" % (code, mn, signed(f, lo)))
            out.append("\\newcommand{\\NAUpol%s%sHi}{%s}" % (code, mn, signed(f, hi)))
        out.append("\\newcommand{\\NAUpol%sN}{%d}" % (code, policy[lab]["sign"]["n"]))
        out.append("\\newcommand{\\NAUpol%sAccAhead}{%d}" % (code, policy[lab]["sign"]["acc_crop_higher"]))
        out.append("\\newcommand{\\NAUpol%sNceAhead}{%d}" % (code, policy[lab]["sign"]["nce_crop_higher"]))
        out.append("\\newcommand{\\NAUpol%sGapLo}{%.1f}" % (code, policy[lab]["sign"]["probe_gap_min"]))
        out.append("\\newcommand{\\NAUpol%sGapHi}{%.1f}" % (code, policy[lab]["sign"]["probe_gap_max"]))
        out.append("\\newcommand{\\NAUpol%sHMax}{%.2f}" % (code, policy[lab]["sign"]["dH_absmax"]))
    # the Spearman coefficients of T4 (descriptive; across condition means) and the size of the recomputation R
    out.append("\\newcommand{\\NAUrhoLo}{%.2f}" % min(corr.values()))
    out.append("\\newcommand{\\NAUrhoHi}{%.2f}" % max(corr.values()))
    out.append("\\newcommand{\\NAUrhoN}{%d}" % len(corr))
    out.append("\\newcommand{\\NAUkapN}{%d}" % kcorr["n"])
    for rk, rn in (("s_lin", "Slin"), ("s_knn", "Sknn"), ("r_lin", "Rlin")):
        out.append("\\newcommand{\\NAUkapRho%s}{%.2f}" % (rn, kcorr[rk]))
    aris = [res[k]["stability"]["ari25"][0] for k in res if res[k]["stability"]]
    out.append("\\newcommand{\\NAUariLo}{%.2f}" % min(aris))
    out.append("\\newcommand{\\NAUariHi}{%.2f}" % max(aris))
    out.append("\\newcommand{\\NAUcontDrop}{%.1f}" % cont_drop)
    # T6: within-condition correlations (run level): the range over the four message-level measures, and the class information of the word
    def r2(v):
        t = "%.2f" % v
        return ("\\ensuremath{-}" + t[1:]) if t.startswith("-") else t

    for pol, L in (("full", "F"), ("crop", "C")):
        for rk, rn in (("s_lin", "Slin"), ("s_knn", "Sknn"), ("r_lin", "Rlin")):
            vals = [within["%s|%s|%s" % (pol, ak, rk)] for ak in ("H_bits", "used", "nce_bits", "acc")]
            out.append("\\newcommand{\\NAUw%s%sLo}{%s}" % (L, rn, r2(min(v[0] for v in vals))))
            out.append("\\newcommand{\\NAUw%s%sHi}{%s}" % (L, rn, r2(max(v[0] for v in vals))))
            out.append("\\newcommand{\\NAUw%s%sExcl}{%d}" % (L, rn, sum(1 for v in vals if v[1] > 0 or v[2] < 0)))
        c = within["%s|class_bits|s_lin" % pol]
        out.append("\\newcommand{\\NAUw%sCls}{%s}" % (L, r2(c[0])))
        out.append("\\newcommand{\\NAUw%sClsLo}{%s}" % (L, r2(c[1])))
        out.append("\\newcommand{\\NAUw%sClsHi}{%s}" % (L, r2(c[2])))
        out.append("\\newcommand{\\NAUw%sn}{%d}" % (L, within["%s|used|s_lin" % pol][3]))
    out.append("\\newcommand{\\NAUrecompN}{%d}" % nrecomp)
    out.append("\\newcommand{\\NAUrecompDiff}{%d}" % nmism)
    # the ratio of effective vocabulary to the count, over every run-level condition mean
    ratios = [res[k]["means"]["exp_H"][0] / res[k]["means"]["used"][0] for k in res]
    out.append("\\newcommand{\\NAUratioLo}{%.2f}" % min(ratios))
    out.append("\\newcommand{\\NAUratioHi}{%.2f}" % max(ratios))
    open(os.path.join(path, "numbers_audit.tex"), "w").write("\n".join(x for x in out if x != "") + "\n")


def write_main_table(res, gap):
    """report/paper/tab_audit_main.tex: the compact table of Section 5, 'full / crop' in a cell"""
    path = os.path.join(ROOT, "report", "paper")
    if not os.path.isdir(path):
        return
    rows = [r"\setlength{\tabcolsep}{3.5pt}\begin{tabular}{lrrrrrrr}", r"\toprule", r"usage-balance weight & symbols used & $H$ (bit) & class (bit) & game acc. & $\kappa_{25}$ & Sender probe (\%) & interaction \\", r" & \multicolumn{5}{c}{full / crop-and-flip} & full / crop & \\", r"\midrule"]
    labels = [("recipe", "0.01 throughout (recipe)", "rec"), ("CB 0.1", "0.1 throughout", "cba"), ("CB 0.3", "0.3 throughout", "cbb"), ("BT EP", "0.3 in the warm-up only", "ep"), ("BT LP", "0.3 from epoch 5", "lp"),
              ("BW P=10", "0.3 from epoch 10", "pa"), ("BW P=25", "0.3 from epoch 25", "pb"), ("BW P=50", "0.3 from epoch 50", "pc")]
    for lab, text, code in labels:
        cells = []
        for mk, f in (("used", "%.0f"), ("H_bits", "%.1f"), ("class_bits", "%.2f"), ("acc", "%.2f")):
            parts = []
            for pol in ("full", "crop"):
                key = "%s|%s" % (lab, pol)
                parts.append(f % res[key]["means"][mk][0] if key in res else "--")
            cells.append(" / ".join(parts))
        kap = res.get("%s|full" % lab, {}).get("stability")
        kc = res.get("%s|crop" % lab, {}).get("stability")
        cells.append((("%.2f" % kap["kappa25"][0]).replace("-", "$-$") if kap else "--") + ((" / %.2f" % kc["kappa25"][0]).replace("-", "$-$") if kc else ""))
        cells.append(" / ".join(("%.1f" % res["%s|%s" % (lab, pol)]["means"]["s_lin"][0]) if "%s|%s" % (lab, pol) in res else "--" for pol in ("full", "crop")))
        cells.append(("%+.1f" % gap[lab]["I"][0]) if lab in gap else "--")
        rows.append("%s & %s \\\\" % (text, " & ".join(cells)))
    rows += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(path, "tab_audit_main.tex"), "w").write("\n".join(rows) + "\n")


if __name__ == "__main__":
    main()

"""Power and minimum detectable effects of the seed-based designs of this project (exploratory description, 2026-11-22; no new data).

    python audit/power_analysis.py          (from the repository root; reads game/runs_core/core_summary.json and game/runs/*/readouts.json; writes audit/power_analysis.txt)

The unit of replication is the seed.  For a paired per-seed difference d_s with standard deviation sigma over seeds, the two-sided 95% t test on n seeds (n - 1 degrees of freedom) has power
P(|T'| > t_{0.975, n-1}) with T' non-central t with non-centrality delta sqrt(n) / sigma; the MINIMUM DETECTABLE EFFECT at 80% power is the delta for which that power is 0.80.  sigma is estimated from the
seed-to-seed spread of the per-seed interactions that the project already has (five seeds of V = 128, blocks first gate and G): an estimate from five numbers, so it is itself uncertain (the interval
of a standard deviation from five values is wide), and the table is a description of the designs, not a proof that any claim has power.
Second part: where a pre-registered threshold sits relative to the sampling distribution of a mean.  A rule 'mean >= threshold' passes with probability P(mean_hat >= threshold); with a true mean mu and
standard error se = sigma / sqrt(n) the pass probability is about Phi((mu - threshold) / se), so a threshold placed AT the expected value is a coin flip (section c lists three near misses of this project in standard errors of their cell means: 0.5, 1.3 and 0.5).
"""
import itertools
import json
import math
import os

import numpy as np
from scipy import integrate, stats
from scipy.optimize import brentq

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
G = os.path.join(ROOT, "game")


def power(delta_over_sigma, n, alpha=0.05):
    """P(|T'| > t_crit) for T' = (Z + lam) / sqrt(V / df), Z standard normal, V chi-square with df = n - 1 degrees of freedom, lam = delta sqrt(n) / sigma;
    computed by integrating over V (scipy's non-central t returns NaN for large non-centrality at one degree of freedom)."""
    df = n - 1
    tcrit = float(stats.t.ppf(1 - alpha / 2, df))
    lam = delta_over_sigma * math.sqrt(n)

    def integrand(v):
        sc = math.sqrt(v / df)
        return (stats.norm.sf(tcrit * sc - lam) + stats.norm.cdf(-tcrit * sc - lam)) * stats.chi2.pdf(v, df)
    hi = float(stats.chi2.ppf(1 - 1e-12, df))
    val, _ = integrate.quad(integrand, 0.0, hi, limit=200)
    return float(val)


def mde_in_sd(n, alpha=0.05, target=0.8):
    """The minimum detectable effect, in units of the standard deviation of the per-seed differences."""
    return float(brentq(lambda d: power(d, n, alpha) - target, 1e-6, 15.0))


def seed_sd(values):
    return float(np.std(values, ddof=1))


def main():
    lines = ["POWER AND MINIMUM DETECTABLE EFFECTS (two-sided 95% t test on n seeds, power 0.80); described, not a proof of power", ""]
    lines.append("a) minimum detectable effect in units of the standard deviation of the per-seed differences")
    for n in (2, 3, 4, 5, 10):
        lines.append("   n = %2d seeds: t_crit(%d df) = %.3f, MDE = %.2f sd" % (n, n - 1, stats.t.ppf(0.975, n - 1), mde_in_sd(n)))
    cs = None
    try:
        cs = json.load(open(os.path.join(G, "runs_core", "core_summary.json")))
    except (OSError, ValueError):
        pass
    lines += ["", "b) the interaction of the first gate and block G (raw points of the Sender probe): per-seed values, their sd, and the MDE for 3 and 5 seeds"]
    if cs and cs.get("interaction"):
        for lab, inter in cs["interaction"].items():
            per = inter.get("per_seed", {}).get("raw", {})
            if len(per) >= 3:
                v = [x for _, x in sorted(per.items())]
                sd = seed_sd(v)
                lines.append("   %-16s n = %d  values %s  mean %+.2f  sd %.2f  MDE(3 seeds) %.2f  MDE(5 seeds) %.2f points" % (lab, len(v), " ".join("%+.1f" % x for x in v), np.mean(v), sd, mde_in_sd(3) * sd, mde_in_sd(5) * sd))
    lines += ["", "c) the pass probability of a rule 'mean >= threshold' as a function of the margin (true mean minus threshold) in standard errors of the mean (normal approximation)"]
    for k in (-2, -1, -0.5, 0, 0.5, 1, 2, 3):
        lines.append("   margin %+.1f se: P(pass) = %.2f" % (k, stats.norm.cdf(k)))
    lines.append("   so a rule whose threshold sits at the expected value is a coin flip.  Near misses of this project, in standard errors of the mean over seeds (computed from the raw synthetic runs):")

    def phi(name, f):
        try:
            return np.array([json.load(open(os.path.join(G, "runs_synth", "%s_s%d" % (name, s), "eval.json")))["word"]["mi_frac"][f] for s in range(5)])
        except (OSError, ValueError, KeyError):
            return None
    cases = [("SE1  phi_colour, CS, V = 8 (threshold 0.60)", phi("syn_cs_V8", "colour"), 0.60, False),
             ("ES1  phi_colour, V = 4, c = 0.05 (threshold 0.50)", phi("syn2_cs_V4_c05", "colour"), 0.50, False)]
    a_, b_ = phi("syn3_w3_V8_c05", "shape"), phi("syn3_w3_V8_c100", "shape")
    cases.append(("EC3  phi_shape(c = 0.05) - phi_shape(c = 1), W3, V = 8 (needed 0.30)", None if a_ is None or b_ is None else a_ - b_, 0.30, False))
    for lab, x, thr, _ in cases:
        if x is not None:
            se = float(np.std(x, ddof=1)) / math.sqrt(len(x))
            lines.append("   %-72s mean %.3f, sd over seeds %.3f, se %.3f: missed by %.3f = %.1f se" % (lab, float(np.mean(x)), float(np.std(x, ddof=1)), se, thr - float(np.mean(x)), (thr - float(np.mean(x))) / se))
    lines.append("   (Rule F1 of the planted-tag block F, not the SimCLR block F1, missed its threshold by 0.0004 bit.)  In the three cases above the seed-to-seed sd of the quantity is 0.03 to 0.34, so a rule on one cell mean has little power when the sd is at the high end: a miss of one half standard error says nothing about the true mean.")
    lines += ["", "d) Spearman correlation over n = 9 attributes: the two-sided 5% critical value of |rho| (exact permutation distribution)"]
    perms = np.array(list(itertools.permutations(range(9))), dtype=np.int32)            # all 9! = 362,880 rankings (no ties): the exact null distribution
    rho = 1 - 6 * ((perms - np.arange(9)) ** 2).sum(1) / (9 * 80)
    absr = np.abs(rho)
    levels = np.unique(np.round(absr, 12))[::-1]
    crit = next(c for c in levels[::-1] if (absr >= c - 1e-12).mean() <= 0.05)
    lines.append("   |rho| >= %.3f is needed for a two-sided exact permutation p <= 0.05 (all 9! rankings); rho = 0.6 has p = %.3f and rho = 0.8 has p = %.4f, so the thresholds 0.6 (BC2, F1c) are below the 5%% level" % (crit, float((absr >= 0.6 - 1e-12).mean()), float((absr >= 0.8 - 1e-12).mean())))
    out = "\n".join(lines)
    print(out)
    open(os.path.join(HERE, "power_analysis.txt"), "w").write(out + "\n")


if __name__ == "__main__":
    main()

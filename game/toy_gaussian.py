"""A linear-Gaussian toy model of information selection through a capacity-limited channel.   python toy_gaussian.py     (numpy only, seconds)

Purpose: an EXPLANATORY model with explicit assumptions, not a proof about CNNs.  Latent factors z are split into families: class-relevant factors, and
nuisance factors (colour, layout).  Two augmented views x1 = z + noise, x2 = z + noise; an augmentation sets, family by family, how much of a factor survives
in both views, i.e. its canonical correlation rho between the views (a factor that the augmentation randomises has rho^2 near 0, one it leaves alone near 1).
Because the factors are independent, the canonical correlations between x1 and x2 are exactly the rho_i.
The Sender sends a message T of R bits about x1; the Receiver can use it only for what it says about x2.  For jointly Gaussian variables the optimal
trade-off is the Gaussian information bottleneck (Chechik, Globerson, Tishby, Weiss 2005): for a trade-off beta, component i is used only when beta > 1/rho_i^2 and
then carries R_i = 0.5 log2( (beta - 1) rho_i^2 / (1 - rho_i^2) ) bits of the message; beta is set by the total rate R = sum R_i.  So the channel spends its bits first
on the components that are MOST PREDICTABLE ACROSS THE VIEWS, whatever they mean.  Nothing in the model knows which factors are semantic.
Measures (the analogues of the empirical ones): eta = (bits on class factors) / R, the exchange rate; a planted tag = a component whose information is capped at b bits
and whose rho is close to 1 (a perfectly shared code of b bits).  The model is calibrated to nothing: the numbers of factors and the rhos below are plausible choices,
fixed before looking at the output, and the figure shows what follows from them, not a fit.
"""
import json
import os

import numpy as np

FAMILIES = {"class": 6, "colour": 4, "layout": 12}                      # numbers of factors (a choice: layout is the richest)
RHO2 = {"full": {"class": 0.5, "colour": 0.15, "layout": 0.15},         # what each augmentation leaves shared (a choice)
        "crop only": {"class": 0.5, "colour": 0.90, "layout": 0.15},
        "no crop (colour + flip)": {"class": 0.5, "colour": 0.15, "layout": 0.90}}


def component_rate(beta, rho2):
    """bits of the message carried by one component at trade-off beta (0 while beta <= 1 / rho2)."""
    active = beta > 1.0 / rho2
    return np.where(active, 0.5 * np.log2(np.maximum((beta - 1.0) * rho2 / (1.0 - rho2), 1e-300)), 0.0)


def allocate(rho2, total_rate, caps=None):
    """bits per component for a message of total_rate bits: bisection on beta; component i carries at most caps[i] bits."""
    rho2 = np.asarray(rho2, float)
    caps = np.full(rho2.shape, np.inf) if caps is None else np.asarray(caps, float)

    def total(beta):
        return float(np.minimum(component_rate(beta, rho2), caps).sum())

    lo, hi = 1.0 + 1e-12, 2.0
    while total(hi) < total_rate:
        hi *= 2.0
        if hi > 1e30:
            raise ValueError("rate %g cannot be carried (caps too small)" % total_rate)
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if total(mid) < total_rate else (lo, mid)
    return np.minimum(component_rate(0.5 * (lo + hi), rho2), caps)


BETA = {"full": {"class": (3, 3), "colour": (1.5, 8), "layout": (1.5, 8)},                    # (a, b) of the Beta distribution of rho^2 of each family
        "crop only": {"class": (3, 3), "colour": (8, 1.5), "layout": (1.5, 8)},
        "no crop (colour + flip)": {"class": (3, 3), "colour": (1.5, 8), "layout": (8, 1.5)}}
SPECTRUM = "beta"


def beta_quantiles(a, b, n):
    """n deterministic quantiles ((i + 0.5) / n) of Beta(a, b), by bisection on the regularised incomplete beta function (numpy only)."""
    from math import lgamma
    xs = np.linspace(0.0, 1.0, 20001)[1:-1]
    pdf = np.exp((a - 1) * np.log(xs) + (b - 1) * np.log(1 - xs) + lgamma(a + b) - lgamma(a) - lgamma(b))
    cdf = np.cumsum(pdf) * (xs[1] - xs[0])
    cdf /= cdf[-1]
    return np.interp([(i + 0.5) / n for i in range(n)], cdf, xs)


def setup(policy, tag_bits=0.0):
    rho2, fam = [], []
    for f, n in FAMILIES.items():
        rho2 += list(beta_quantiles(*BETA[policy][f], n)) if SPECTRUM == "beta" else [RHO2[policy][f]] * n
        fam += [f] * n
    caps = [np.inf] * len(rho2)
    if tag_bits > 0:
        rho2.append(0.999)
        fam.append("tag")
        caps.append(tag_bits)
    return np.array(rho2), np.array(fam), np.array(caps)


def shares(policy, rate, tag_bits=0.0):
    rho2, fam, caps = setup(policy, tag_bits)
    r = allocate(rho2, rate, caps)
    out = {f: float(r[fam == f].sum()) for f in ("class", "colour", "layout", "tag")}
    out["eta"] = out["class"] / rate
    return out


def run(spectrum):
    global SPECTRUM
    SPECTRUM = spectrum
    out = {"by_rate": {}, "tag": {}}
    rates = (1, 2, 4, 7, 11, 20, 40)
    print("\n=== spectrum: %s ===" % ("every factor of a family has the same rho (version 1)" if spectrum == "constant" else "rho^2 of a family spread as quantiles of a Beta distribution (version 2)"))
    print("bits on the class factors by augmentation and rate R (bits):")
    print("%-26s" % "" + "".join("R=%-7g" % r for r in rates))
    for pol in RHO2:
        out["by_rate"][pol] = {str(r): shares(pol, r) for r in rates}
        print("%-26s" % pol + "".join("%-9.2f" % out["by_rate"][pol][str(r)]["class"] for r in rates))
    print("exchange rate eta = class bits / R:")
    for pol in RHO2:
        print("%-26s" % pol + "".join("%-9.3f" % out["by_rate"][pol][str(r)]["eta"] for r in rates))
    print("interaction analogue: class bits under full minus under crop only (the narrow channel is more sensitive to the augmentation):")
    print("%-26s" % "" + "".join("%-9.2f" % (out["by_rate"]["full"][str(r)]["class"] - out["by_rate"]["crop only"][str(r)]["class"]) for r in rates))
    eta0 = shares("full", 7)["eta"]
    print("planted tag at R = 7 bits, full augmentation: class bits against tag bits b, and the budget model eta0 x (R - b) with eta0 = %.3f" % eta0)
    for b in (0, 1, 2, 3, 4, 5, 6):
        s_ = shares("full", 7, tag_bits=b)
        out["tag"][str(b)] = dict(s_, budget=eta0 * (7 - b))
        print("  b=%d  class %.3f  tag %.2f  colour %.2f  layout %.2f   | eta0 x (R - b) = %.3f" % (b, s_["class"], s_["tag"], s_["colour"], s_["layout"], eta0 * (7 - b)))
    return out


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    res = {"assumptions": {"families": FAMILIES, "rho2_constant": RHO2, "beta": BETA, "tag": "rho2 = 0.999, information capped at b bits"}}
    res["constant"] = run("constant")
    res["beta"] = run("beta")
    json.dump(res, open(os.path.join(here, "runs_core", "toy_gaussian.json"), "w"), indent=1)


if __name__ == "__main__":
    main()

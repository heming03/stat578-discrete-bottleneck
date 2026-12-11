"""Validation of the information metrics against channels whose answer is known analytically.   python tests_metrics.py

Pure-torch part (runs anywhere): logarithm bases, positive indices, candidate groups, the InfoNCE bound against a perfect critic and a
symmetric channel with a closed-form mutual information, a critic that is wrong, entropy and effective vocabulary, Cohen's kappa,
the shuffled-baseline mutual information of a word and an attribute, the model-free view-shared information, bootstrap intervals.
Server part (needs torchvision through readouts.py; skipped elsewhere): probes on random labels (no leakage), on Gaussian classes
(linear probe near the Bayes accuracy), the train/validation split and standardisation, and the channel-information function on a
randomly initialised Game (hard recipe: the training message equals the test message; relaxed: it does not).
"""
import math

import numpy as np
import torch

import attr_lib as A
import capacity


def check(name, cond):
    print(("ok   " if cond else "FAIL ") + name)
    assert cond, name


def expected_bits_perfect_critic(n, v):
    """E[log2 N - log2 K] with K = 1 + Binomial(N - 1, 1/V): the InfoNCE bound of a critic that sees the type of every candidate."""
    p, tot = 1.0 / v, 0.0
    for k in range(0, n):
        log_pmf = math.lgamma(n) - math.lgamma(k + 1) - math.lgamma(n - k) + k * math.log(p) + (n - 1 - k) * math.log1p(-p)
        tot += math.exp(log_pmf) * (math.log(n) - math.log(1 + k))
    return tot / math.log(2)


def close(d1, d2, tol=1e-4):
    return all(abs(d1[k] - d2[k]) < tol for k in d1)


def perfect_critic_scores(types, s=30.0):
    return s * (types.unsqueeze(1) == types.unsqueeze(0)).double()


def test_infonce_bases_and_indices():
    n = 256
    target = torch.arange(n)
    zero = A.infonce_bits(torch.zeros(n, n), target)
    check("InfoNCE of constant scores is exactly 0 bits", float(zero.abs().max()) < 1e-6)
    oracle = A.infonce_bits(60.0 * torch.eye(n), target)
    check("InfoNCE of a perfect one-to-one critic is log2 N bits", abs(float(oracle.mean()) - math.log2(n)) < 1e-6)
    shifted = A.infonce_bits(60.0 * torch.eye(n), (target + 1) % n)
    check("a wrong positive index is detected (very negative bound)", float(shifted.mean()) < -50)
    check("the bound is in bits: 7 bits for N = 128", abs(float(A.infonce_bits(60.0 * torch.eye(128), torch.arange(128)).mean()) - 7.0) < 1e-6)


def test_infonce_perfect_critic_matches_the_binomial_expectation():
    g = torch.Generator().manual_seed(0)
    for n, v in ((2000, 16), (2000, 4)):
        types = torch.randint(0, v, (n,), generator=g)
        bits = float(A.infonce_bits(perfect_critic_scores(types), torch.arange(n)).mean())
        exact = expected_bits_perfect_critic(n, v)
        check("N=%d V=%d: estimator %.3f vs exact expectation %.3f bits" % (n, v, bits, exact), abs(bits - exact) < 0.03)
        check("N=%d V=%d: lower bound on the true MI log2 V = %.1f" % (n, v, math.log2(v)), bits <= math.log2(v) + 0.03)
    big = float(A.infonce_bits(perfect_critic_scores(torch.randint(0, 16, (5000,), generator=g)), torch.arange(5000)).mean())
    check("the bound grows with N towards log2 V (N = 5000, V = 16: %.3f)" % big, 3.9 < big <= 4.03)


def test_group_scores_use_the_right_indices():
    g = torch.Generator().manual_seed(1)
    n, v, m = 1024, 16, 128
    types = torch.randint(0, v, (n,), generator=g)
    s = perfect_critic_scores(types)
    idx = torch.randperm(n, generator=g)[: (n // m) * m].view(-1, m)
    sub = A.group_scores(s, idx)
    check("group_scores: shape (G * m, m)", sub.shape == (idx.size(0) * m, m))
    ok = all(torch.equal(sub[gi * m + i], s[idx[gi, i], idx[gi]]) for gi in range(idx.size(0)) for i in range(0, m, 17))
    check("group_scores: row (g, i) = message idx[g, i] against candidates idx[g, :]", ok)
    check("group_scores: the positive of row (g, i) sits in column i", float(sub.diagonal().mean()) == float(s.diagonal().mean()) or bool((sub.view(-1, m, m).diagonal(dim1=1, dim2=2) == 30.0).all()))
    bits = float(A.infonce_bits(sub, torch.arange(m).repeat(idx.size(0))).mean())
    exact = expected_bits_perfect_critic(m, v)
    check("N = 128 groups: estimator %.3f vs exact %.3f bits" % (bits, exact), abs(bits - exact) < 0.08)


def test_infonce_on_a_symmetric_channel_is_a_lower_bound_of_the_closed_form_mi():
    g = torch.Generator().manual_seed(2)
    n, v, eps = 5000, 8, 0.3
    types = torch.randint(0, v, (n,), generator=g)
    wrong = (types + torch.randint(1, v, (n,), generator=g)) % v                 # a uniformly chosen wrong type
    msg = torch.where(torch.rand(n, generator=g) < eps, wrong, types)
    mi = math.log2(v) + (1 - eps) * math.log2(1 - eps) + eps * math.log2(eps / (v - 1))
    def scores(e):                                                                # log P(message | candidate type) under error rate e
        return torch.where(msg.unsqueeze(1) == types.unsqueeze(0), math.log(1 - e), math.log(e / (v - 1))).double()
    bayes = float(A.infonce_bits(scores(eps), torch.arange(n)).mean())
    off = float(A.infonce_bits(scores(0.6), torch.arange(n)).mean())
    check("closed-form MI of the symmetric channel is %.3f bits" % mi, abs(mi - 1.276) < 0.01)
    check("InfoNCE with the exact likelihood critic (%.3f) does not exceed the MI (%.3f)" % (bayes, mi), bayes <= mi + 0.03)
    check("... and is close to it at N = 5000", mi - bayes < 0.1)
    check("a mismatched critic (%.3f) gives a smaller bound than the exact one" % off, off < bayes - 0.1)
    check("InfoNCE is not clipped at 0 (a very wrong critic gives a negative value)", float(A.infonce_bits(-scores(0.001), torch.arange(n)).mean()) < 0)


def test_bootstrap_interval():
    g = torch.Generator().manual_seed(3)
    x = torch.randn(4000, generator=g) * 2 + 1.0
    mean, lo, hi = A.bootstrap_mean_ci(x)
    check("bootstrap interval contains the mean and is narrow", lo < mean < hi and (hi - lo) < 0.3 and lo < 1.0 < hi)


def test_entropy_effective_vocabulary_and_capacity():
    p, h, eff, used = capacity.usage([10, 10, 10, 10, 10, 10, 10, 10])
    check("uniform over 8: H = ln 8 nats = 3 bits, effective vocabulary 8", abs(h - math.log(8)) < 1e-12 and abs(h / math.log(2) - 3.0) < 1e-12 and abs(eff - 8) < 1e-9 and used == 8)
    p, h, eff, used = capacity.usage([50, 25, 25, 0])
    check("p = (.5, .25, .25, 0): H = 1.5 bits, effective vocabulary 2^1.5, 3 symbols used", abs(h / math.log(2) - 1.5) < 1e-12 and abs(eff - 2 ** 1.5) < 1e-9 and used == 3)
    check("nominal capacity log2 V: V = 128 is 7 bits, V = 2048 is 11 bits", math.log2(128) == 7.0 and math.log2(2048) == 11.0)
    check("collision ceiling for V = 128, N = 128 is 63.4%", abs(capacity.uniform_bound(128, 128) - 0.634) < 0.001)


def test_kappa_and_agreement_on_a_planted_channel():
    g = torch.Generator().manual_seed(4)
    n, v, eps = 200000, 10, 0.35
    w1 = torch.randint(0, v, (n,), generator=g)
    w2 = torch.where(torch.rand(n, generator=g) < eps, torch.randint(0, v, (n,), generator=g), w1)     # resampled w.p. eps (may hit the same value)
    kappa, p_o = A.kappa(w1, w2, v)
    check("kappa of a channel that keeps the word w.p. 1 - eps is 1 - eps (%.3f vs %.3f)" % (kappa, 1 - eps), abs(kappa - (1 - eps)) < 0.01)
    check("observed agreement is (1 - eps) + eps / V (%.3f)" % p_o, abs(p_o - ((1 - eps) + eps / v)) < 0.01)
    skew = torch.multinomial(torch.tensor([0.9] + [0.1 / 9] * 9), n, replacement=True, generator=g)
    k_skew, p_skew = A.kappa(skew, skew.clone(), v)
    check("kappa corrects for chance on a skewed marginal: identical labelings give 1", abs(k_skew - 1) < 1e-9 and p_skew == 1.0)
    k_ind, p_ind = A.kappa(skew, torch.multinomial(torch.tensor([0.9] + [0.1 / 9] * 9), n, replacement=True, generator=g), v)
    check("independent skewed labelings agree often (%.2f) but have kappa ~ 0 (%.3f)" % (p_ind, k_ind), p_ind > 0.8 and abs(k_ind) < 0.02)


def test_word_attribute_information_and_its_bias():
    g = torch.Generator().manual_seed(5)
    n, v = 500, 256
    word = torch.randint(0, v, (n,), generator=g)
    attr = torch.randint(0, 5, (n,), generator=g)
    plain, excess = A.mi_bits(word, attr, v, 5), A.excess_mi_bits(word, attr, v, 5)
    check("plug-in MI of independent variables is biased upwards (%.2f bits) ..." % plain, plain > 1.0)
    check("... the shuffled-baseline excess removes it (%.3f bits)" % excess, abs(excess) < 0.15)
    word2 = torch.arange(5000) % 16
    attr2 = word2 // 4
    check("a word that determines a 4-valued attribute carries 2 bits", abs(A.excess_mi_bits(word2, attr2, 16, 4) - 2.0) < 0.05)
    attr3 = torch.where(torch.rand(5000, generator=g) < 0.5, attr2, torch.randint(0, 4, (5000,), generator=g))
    half = A.excess_mi_bits(word2, attr3, 16, 4)
    check("a half-noisy attribute carries less (%.2f bits) than a deterministic one" % half, 0.3 < half < 1.7)


def test_view_shared_information():
    g = torch.Generator().manual_seed(6)
    v1 = torch.rand(4000, generator=g)
    same, top = A.shared_attribute_info(v1, v1.clone())
    check("an attribute shared perfectly by two views carries log2(bins) = %.2f bits (%.2f)" % (top, same), abs(same - top) < 0.02)
    ind, _ = A.shared_attribute_info(v1, torch.rand(4000, generator=g))
    check("independent views share ~0 bits (%.3f)" % ind, abs(ind) < 0.05)
    vals = [A.shared_attribute_info(v1, v1 + s * torch.randn(4000, generator=g))[0] for s in (0.05, 0.2, 0.5, 2.0)]
    check("shared information falls as the views' noise grows: %s" % ", ".join("%.2f" % x for x in vals), all(a > b for a, b in zip(vals, vals[1:])))


def test_pixel_attributes_on_known_images():
    grey = torch.full((1, 3, 32, 32), 0.5)
    a = A.pixel_attribute_values(grey)
    check("a grey image has contrast, saturation and edges 0", all(abs(float(a[k])) < 1e-6 for k in ("contrast", "saturation", "edges")) and abs(float(a["brightness"]) - 0.5) < 1e-6)
    half = torch.zeros(1, 3, 32, 32)
    half[:, :, :, :16] = 1.0                                   # left half white, right half black
    a = A.pixel_attribute_values(half)
    check("left white / right black: left_minus_right = 1, top_minus_bottom = 0, mean 0.5", abs(float(a["left_minus_right"]) - 1) < 1e-6 and abs(float(a["top_minus_bottom"])) < 1e-6 and abs(float(a["mean_r"]) - 0.5) < 1e-6)
    red = torch.zeros(1, 3, 32, 32)
    red[:, 0] = 1.0
    a = A.pixel_attribute_values(red)
    check("a pure red image has saturation 1, mean_r 1, mean_g 0", abs(float(a["saturation"]) - 1) < 1e-6 and abs(float(a["mean_r"]) - 1) < 1e-6 and float(a["mean_g"]) == 0)


# ----------------------------------------------------------------------------------------------------------------------
def test_probe_protocol():
    import readouts as R
    g = torch.Generator().manual_seed(7)
    n_tr, n_te, d, c = 20000, 5000, 32, 10
    x_tr, x_te = torch.randn(n_tr, d, generator=g), torch.randn(n_te, d, generator=g)
    y_tr, y_te = torch.randint(0, c, (n_tr,), generator=g), torch.randint(0, c, (n_te,), generator=g)
    ia, iv = R.split(n_tr, 0)
    check("split: train and validation indices are disjoint and cover the set", len(set(ia.tolist()) & set(iv.tolist())) == 0 and ia.numel() + iv.numel() == n_tr)
    xa, xv, xt = R.standardize(x_tr[ia], x_tr[iv], x_te + 3.0)
    check("standardize uses the reference statistics only (a shifted test set stays shifted)", abs(float(xa.mean())) < 1e-4 and float(xt.mean()) > 2.5)
    lin, _ = R.fit_linear(xa, y_tr[ia], xv, y_tr[iv], c)
    acc_lin = float((lin(xt - 3.0).argmax(1) == y_te).float().mean())
    mlp = R.fit_mlp(xa, y_tr[ia], xv, y_tr[iv], c, epochs=10)
    acc_mlp = float((mlp(xt - 3.0).argmax(1) == y_te).float().mean())
    acc_knn = R.knn_acc(x_tr, y_tr, x_te, y_te, classes=c)
    check("random labels: linear %.3f, MLP %.3f, kNN %.3f probes are at chance (0.10): no leakage between train and test" % (acc_lin, acc_mlp, acc_knn), all(abs(a - 0.1) < 0.025 for a in (acc_lin, acc_mlp, acc_knn)))
    means = torch.randn(c, d, generator=g) * 0.25
    yy = torch.randint(0, c, (n_tr + n_te,), generator=g)
    xx = means[yy] + torch.randn(n_tr + n_te, d, generator=g)
    bayes = float(((xx[n_tr:].unsqueeze(1) - means.unsqueeze(0)).pow(2).sum(-1).argmin(1) == yy[n_tr:]).float().mean())   # equal isotropic covariances: nearest mean
    ia, iv = R.split(n_tr, 0)
    xa, xv, xt = R.standardize(xx[:n_tr][ia], xx[:n_tr][iv], xx[n_tr:])
    lin, _ = R.fit_linear(xa, yy[:n_tr][ia], xv, yy[:n_tr][iv], c)
    acc = float((lin(xt).argmax(1) == yy[n_tr:]).float().mean())
    mlp = R.fit_mlp(xa, yy[:n_tr][ia], xv, yy[:n_tr][iv], c, epochs=15)
    acc_m = float((mlp(xt).argmax(1) == yy[n_tr:]).float().mean())
    acc_k = R.knn_acc(xx[:n_tr], yy[:n_tr], xx[n_tr:], yy[n_tr:], classes=c)
    check("Gaussian classes: Bayes %.3f, linear %.3f, MLP %.3f, kNN %.3f (a hard problem; linear within 1.5 points of Bayes; kNN below it)" % (bayes, acc, acc_m, acc_k), 0.4 < bayes < 0.9 and abs(bayes - acc) < 0.015 and bayes - acc_m < 0.03 and acc_k < bayes - 0.02)


def test_channel_information_on_a_random_game():
    import attributes as AT
    from game import Game
    g = torch.Generator().manual_seed(8)
    views = [torch.randn(256, 3, 32, 32, generator=g), torch.randn(256, 3, 32, 32, generator=g)]
    torch.manual_seed(0)
    hard = Game("discrete", 4, emit="argmax", tau=1.0, balance=0.01, balance_mode="all")
    out = AT.channel_information(hard, "cpu", views)
    n = 256
    check("random game: values are finite and capped (bits <= log2 N)", all(math.isfinite(v) for t in out.values() for v in t.values()) and out["test"]["bits_all"] <= math.log2(n) + 1e-6 and out["test"]["bits_128"] <= 7 + 1e-6)
    check("hard recipe: the training message and the test message give the same numbers (up to float rounding of hard + soft - soft)", close(out["train"], out["test"]))
    torch.manual_seed(0)
    relaxed = Game("discrete", 4, emit="relaxed", tau=5.0)
    out = AT.channel_information(relaxed, "cpu", views)
    check("relaxed recipe: the training message differs from the hard test message", not close(out["train"], out["test"], 1e-3))
    torch.manual_seed(0)
    cont = Game("continuous")
    out = AT.channel_information(cont, "cpu", views)
    check("continuous message: training and test messages coincide", close(out["train"], out["test"]))


if __name__ == "__main__":
    for t in (test_infonce_bases_and_indices, test_infonce_perfect_critic_matches_the_binomial_expectation, test_group_scores_use_the_right_indices,
              test_infonce_on_a_symmetric_channel_is_a_lower_bound_of_the_closed_form_mi, test_bootstrap_interval,
              test_entropy_effective_vocabulary_and_capacity, test_kappa_and_agreement_on_a_planted_channel,
              test_word_attribute_information_and_its_bias, test_view_shared_information, test_pixel_attributes_on_known_images):
        t()
    try:
        import readouts  # noqa: F401  (needs torchvision through cifar_data)
        import attributes  # noqa: F401
        have_server = True
    except Exception as e:
        print("skip  probe and Game tests (%s: %s)" % (type(e).__name__, e))
        have_server = False
    if have_server:
        test_probe_protocol()
        test_channel_information_on_a_random_game()
    print("all metric tests passed" + ("" if have_server else " (pure-torch part only)"))

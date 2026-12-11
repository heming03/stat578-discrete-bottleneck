"""Checks for the pieces the proposal relies on.   python tests.py   (CPU only, a few seconds)

  capacity     A(V, N) matches the numbers in the proposal and IS the Bayes accuracy of the collision game
  channel      the message is one symbol; dL/dh has rank <= V - 1 (the 'shadow' behind hypothesis H2)
  seeds        a seed fixes both backbones whatever V and the mode are (so one untrained floor per seed)
  readouts     the probes recover what is planted in synthetic features
"""
import math

import numpy as np
import torch

import capacity
import readouts
from game import Game, candidate_mask
from metrics import effective_rank


# ---------------------------------------------------------------- capacity
def bayes_accuracy(p, n, trials, rng):
    """Monte-Carlo accuracy of the Bayes Receiver: candidate symbols i.i.d. ~ p, the target uniform among them."""
    syms = rng.choice(len(p), size=(trials, n), p=p)
    target = rng.integers(0, n, size=trials)
    msg = syms[np.arange(trials), target]
    matches = (syms == msg[:, None]).sum(1)                 # candidates that carry the message
    return float(np.mean(1.0 / matches))                    # it guesses uniformly among them


def test_capacity_values():
    got = [capacity.uniform_bound(v, 128) for v in (4, 10, 32, 128, 512, 2048)]
    want = [0.031, 0.078, 0.246, 0.634, 0.886, 0.970]       # the numbers printed in the proposal
    assert all(abs(g - w) < 6e-4 for g, w in zip(got, want)), got
    assert abs(capacity.collision_bound(np.full(32, 1 / 32), 128) - capacity.uniform_bound(32, 128)) < 1e-12


def test_capacity_is_the_bayes_accuracy():
    rng = np.random.default_rng(0)
    p = np.full(32, 1 / 32)
    assert abs(bayes_accuracy(p, 128, 20000, rng) - capacity.uniform_bound(32, 128)) < 0.01
    p = rng.dirichlet(np.ones(16))                           # a lopsided symbol distribution
    assert abs(bayes_accuracy(p, 64, 20000, rng) - capacity.collision_bound(p, 64)) < 0.01


def test_uniform_symbols_maximise_the_bound():
    rng = np.random.default_rng(1)
    for _ in range(50):
        p = rng.dirichlet(np.ones(20) * rng.uniform(0.2, 5))
        assert capacity.collision_bound(p, 128) <= capacity.uniform_bound(20, 128) + 1e-12


# ---------------------------------------------------------------- channel
def test_candidate_mask():
    m = candidate_mask(64, 16, "cpu")
    assert m.shape == (64, 64) and (m.sum(1) == 16).all() and m.diagonal().all()


def test_message_is_one_symbol():
    torch.manual_seed(0)
    g = Game("discrete", vocab=8)
    h = torch.randn(32, 512)
    cols = g.embed.weight.T                                  # (V, d): the embedding of each symbol
    for sample in (True, False):
        msg = g.message(h, sample=sample)
        gap = (msg[:, None, :] - cols[None, :, :]).abs().amax(-1)      # (B, V): worst coordinate, exact
        assert gap.min(1).values.max() < 1e-5, "the message is not a single column of E"


def test_eval_symbols_are_deterministic():
    torch.manual_seed(0)
    g = Game("discrete", vocab=8)
    h = torch.randn(32, 512)
    assert torch.equal(g.symbols(h), g.symbols(h))
    assert torch.equal(g.message(h, sample=False), g.message(h, sample=False))


def test_argmax_emit_is_noise_free_and_one_symbol():
    torch.manual_seed(0)
    g = Game("discrete", vocab=8, emit="argmax")
    h = torch.randn(32, 512)
    msg = g._emit(g.send_head(h), train=True)[0]
    assert torch.equal(msg, g._emit(g.send_head(h), train=True)[0])           # no Gumbel noise
    gap = (msg[:, None, :] - g.embed.weight.T[None]).abs().amax(-1)
    assert gap.min(1).values.max() < 1e-5                                     # a single symbol


def test_balance_loss_penalises_collapse():
    torch.manual_seed(0)
    g = Game("discrete", vocab=16, emit="argmax", balance=1.0)
    with torch.no_grad():
        g.send_head.weight.zero_()
        g.send_head.bias.zero_()
        g.send_head.bias[0] = 5.0                                             # every image picks symbol 0
    h_s, h_r = torch.randn(64, 512), torch.randn(64, 512)
    g.balance = 1.0
    with_balance, _ = g.loss(h_s, h_r)
    g.balance = 0.0
    plain, _ = g.loss(h_s, h_r)
    assert with_balance.item() - plain.item() > 10                            # V * f_0 * P_0, f_0 = 1, P_0 ~ 0.9
    g.zero_grad()
    (with_balance - plain).backward()                                         # the CE parts cancel: only balance is left
    assert g.send_head.bias.grad[0] > 0                                       # descent lowers the over-used symbol


def test_forward_runs_end_to_end():
    torch.manual_seed(0)
    g = Game("discrete", vocab=8, emit="argmax", balance=0.1)
    loss, acc = g(torch.randn(8, 3, 32, 32), torch.randn(8, 3, 32, 32))
    assert loss.dim() == 0 and 0.0 <= acc.item() <= 1.0
    loss.backward()
    assert g.sender.conv1.weight.grad is not None and g.receiver.conv1.weight.grad is not None


def test_bias_balance_leaves_the_backbone_alone():
    torch.manual_seed(0)
    h_r = torch.randn(64, 512)
    reach = {}
    for mode in ("bias", "all"):
        g = Game("discrete", vocab=16, emit="argmax", balance=1.0, balance_mode=mode)
        h_s = torch.randn(64, 512, requires_grad=True)
        with_balance, _ = g.loss(h_s, h_r)
        g.balance = 0.0
        plain, _ = g.loss(h_s, h_r)
        (with_balance - plain).backward()                                     # the CE parts cancel exactly
        reach[mode] = h_s.grad.abs().max().item()
    assert reach["bias"] == 0.0 and reach["all"] > 0, reach


def grad_rank(game, batch):
    """Numerical rank of dL/dh_S for a batch of random features."""
    torch.manual_seed(1)
    h_s = torch.randn(batch, 512, requires_grad=True)
    loss, _ = game.loss(h_s, torch.randn(batch, 512))
    loss.backward()
    s = torch.linalg.svdvals(h_s.grad)
    return int((s > 1e-5 * s[0]).sum())


def test_gradient_shadow():
    # logits = W h, so dL/dh = W^T dL/dlogits; the softmax Jacobian kills the all-ones direction,
    # hence the gradient lives in the span of the DIFFERENCES between the V rows of W.
    torch.manual_seed(0)
    for v in (4, 16):
        r = grad_rank(Game("discrete", vocab=v), batch=64)
        assert 1 <= r <= v - 1, (v, r)
    assert grad_rank(Game("discrete", vocab=2048), batch=64) == 64        # not limited by V: limited by the batch
    assert grad_rank(Game("continuous", msg_dim=128), batch=200) <= 128   # the control's head has 128 rows


def test_mlp_head_escapes_the_rank_bound():
    # one hidden layer between the backbone and the V-way softmax: dL/dh is no longer confined to V - 1 directions
    torch.manual_seed(0)
    g = Game("discrete", vocab=4, emit="argmax", balance=0.01, balance_mode="all", head="mlp")
    assert grad_rank(g, batch=64) > 3


def test_relaxed_channel_obeys_the_same_rank_bound():
    # the Jacobian of the relaxed vector softmax((logits + g) / tau) is (diag(m) - m m^T) / tau, which also kills the all-ones
    # direction: leaking more than log V nats does not lift the bound.  A continuous message of k dimensions has bound k.
    torch.manual_seed(0)
    assert 1 <= grad_rank(Game("discrete", vocab=4, emit="relaxed", tau=5.0), batch=64) <= 3
    assert 1 <= grad_rank(Game("continuous", msg_dim=3), batch=64) <= 3


def test_sign_message_is_k_bits_with_an_identity_gradient():
    # quantised-message control: forward = the k signs, backward = the unquantised message's gradient (identity)
    torch.manual_seed(0)
    g = Game("continuous", msg_dim=5, quant="sign")
    h = torch.randn(32, 512, requires_grad=True)
    z = g.send_head(h)
    for train in (True, False):
        msg = g._emit(z, train)[0]
        assert set(msg.unique().tolist()) <= {-1.0, 1.0}                       # a corner of {-1, +1}^5
        assert torch.equal(msg > 0, g.codes(h))                                # the bits are the signs of the head output
    w = torch.randn(32, 5)
    grad_q = torch.autograd.grad((g._emit(z, True)[0] * w).sum(), h, retain_graph=True)[0]
    grad_c = torch.autograd.grad((z * w).sum(), h)[0]
    assert torch.allclose(grad_q, grad_c, atol=1e-6)                           # identity straight-through
    assert torch.equal(g.message(h, sample=True), g.message(h, sample=False))  # no noise: train and test see the same bits


def test_sign_message_obeys_the_rank_bound_and_runs_end_to_end():
    torch.manual_seed(0)
    assert 1 <= grad_rank(Game("continuous", msg_dim=3, quant="sign"), batch=64) <= 3
    g = Game("continuous", msg_dim=9, quant="sign")
    loss, acc = g(torch.randn(8, 3, 32, 32), torch.randn(8, 3, 32, 32))
    assert loss.dim() == 0 and 0.0 <= acc.item() <= 1.0
    loss.backward()
    assert g.sender.conv1.weight.grad is not None and g.sender.conv1.weight.grad.abs().sum() > 0
    assert Game("continuous", msg_dim=9).quant == "none"
    try:
        Game("discrete", vocab=4, quant="sign")
    except AssertionError:
        pass
    else:
        raise AssertionError("quant needs the continuous mode")


def test_bit_embed_reads_the_bits_through_a_learned_map():
    torch.manual_seed(0)
    plain = Game("continuous", msg_dim=5, quant="sigmoid", balance=0.01, balance_mode="all")
    assert plain.bit_net is None and plain.recv_head.out_features == 5 and plain.bit_embed == "none"
    for kind in ("linear", "mlp"):
        g = Game("continuous", msg_dim=5, quant="sigmoid", balance=0.01, balance_mode="all", bit_embed=kind)
        assert g.recv_head.out_features == 128 and g.bit_net is not None
        h = torch.randn(16, 512, requires_grad=True)
        z = g.send_head(h)
        bits = (z >= 0).float() * 2 - 1
        msg = g._emit(z, True)[0]
        assert msg.shape == (16, 128) and torch.allclose(msg, g.bit_net(bits), atol=1e-6)      # forward: the embedding of exact bits
        assert torch.allclose(msg, g._emit(z, False)[0], atol=1e-6)                           # train and test read the same bits
        msg.sum().backward()
        assert h.grad is not None and h.grad.abs().sum() > 0                                  # the gradient still reaches the Sender
        assert g.scores(msg.detach(), torch.randn(16, 512)).shape == (16, 16)
        loss, acc = g(torch.randn(8, 3, 32, 32), torch.randn(8, 3, 32, 32))
        assert loss.dim() == 0 and 0.0 <= acc.item() <= 1.0
    for bad in (dict(mode="discrete", vocab=4), dict(mode="continuous", msg_dim=3)):
        try:
            Game(bit_embed="mlp", **bad)
        except AssertionError:
            pass
        else:
            raise AssertionError("bit_embed needs a quantised message: %s" % bad)


def test_sigmoid_bits_use_the_softmax_jacobian_and_a_balance_loss():
    # quant="sigmoid": the same bits as "sign", but the gradient is that of a two-way softmax symbol, d tanh(z/2) / dz
    torch.manual_seed(0)
    g = Game("continuous", msg_dim=5, quant="sigmoid", balance=0.5, balance_mode="all")
    h = torch.randn(32, 512, requires_grad=True)
    z = g.send_head(h)
    assert torch.equal(g._emit(z, True)[0], g._emit(z, False)[0])              # train and test send the same bits
    assert set(g._emit(z, True)[0].unique().tolist()) <= {-1.0, 1.0}
    w = torch.randn(32, 5)
    grad_q = torch.autograd.grad((g._emit(z, True)[0] * w).sum(), z, retain_graph=True)[0]
    assert torch.allclose(grad_q, w * (1 - torch.tanh(z / 2) ** 2) / 2, atol=1e-6)   # w * 2 p (1 - p)
    # a bit stuck at 1 for every image is penalised, and descent pulls its logit down
    with torch.no_grad():
        g.send_head.weight.zero_()
        g.send_head.bias[:] = torch.tensor([5.0, -5.0, 0.0, 0.0, 0.0])
    h_s, h_r = torch.randn(64, 512), torch.randn(64, 512)
    g.balance = 0.5
    with_balance, _ = g.loss(h_s, h_r)
    g.balance = 0.0
    plain, _ = g.loss(h_s, h_r)
    assert with_balance.item() - plain.item() > 0.1
    g.zero_grad()
    (with_balance - plain).backward()                                         # the game's own terms cancel: only balance is left
    assert g.send_head.bias.grad[0] > 0 > g.send_head.bias.grad[1]            # stuck-at-1 pulled down, stuck-at--1 pushed up
    assert 1 <= grad_rank(Game("continuous", msg_dim=3, quant="sigmoid", balance=0.01, balance_mode="all"), batch=64) <= 3
    Game("continuous", msg_dim=3, quant="sigmoid", balance=0.0, balance_mode="all")      # the cell without the balance loss
    # the balance loss is independent of the gradient: identity bits with it are allowed and penalise a stuck bit too
    gi = Game("continuous", msg_dim=5, quant="sign", balance=0.5, balance_mode="all")
    with torch.no_grad():
        gi.send_head.weight.zero_()
        gi.send_head.bias[:] = torch.tensor([5.0, -5.0, 0.0, 0.0, 0.0])
    gi.balance = 0.5
    with_balance, _ = gi.loss(h_s, h_r)
    gi.balance = 0.0
    plain, _ = gi.loss(h_s, h_r)
    assert with_balance.item() - plain.item() > 0.1
    gi.zero_grad()
    (with_balance - plain).backward()
    assert gi.send_head.bias.grad[0] > 0 > gi.send_head.bias.grad[1]
    for bad in (dict(balance=0.01, balance_mode="bias"), dict(mode="discrete", vocab=4)):
        try:
            Game(**dict(dict(mode="continuous", msg_dim=3, quant="sigmoid"), **bad))
        except AssertionError:
            pass
        else:
            raise AssertionError(bad)


def test_bit_statistics():
    import bitstats
    rng = np.random.default_rng(0)
    fair = rng.random((4000, 16)) < 0.5
    s = bitstats.bit_statistics(fair)                                          # independent fair bits: all of them count
    assert s["dead_bits"] == 0 and s["mean_bit_entropy"] > 0.99 and s["eff_bits"] > 14 and s["distinct_codes"] > 3700
    s = bitstats.bit_statistics(np.repeat(fair[:, :1], 16, axis=1))            # sixteen copies of one bit: worth one bit
    assert s["eff_bits"] < 1.5 and s["distinct_codes"] == 2 and s["mean_abs_corr"] > 0.99
    s = bitstats.bit_statistics(rng.random((4000, 16)) < 0.02)                 # almost always 0: unbalanced
    assert s["dead_bits"] == 16 and s["mean_bit_entropy"] < 0.2
    assert bitstats.bit_statistics(np.zeros((100, 3), dtype=bool))["sum_bit_entropy"] == 0.0


def test_symbol_statistics():
    import bitstats
    rng = np.random.default_rng(1)
    s = bitstats.symbol_statistics(rng.integers(0, 4, size=(8000, 8)), 4)             # independent, uniform symbols
    assert s["balance"] > 0.99 and s["pair_nmi"] < 0.01 and s["distinct_codes"] > 7000
    copies = np.repeat(rng.integers(0, 4, size=(8000, 1)), 6, axis=1)                  # six copies of one symbol
    s = bitstats.symbol_statistics(copies, 4)
    assert s["pair_nmi"] > 0.99 and s["distinct_codes"] == 4
    skew = (rng.random((8000, 3)) < 0.03).astype(int)                                 # nearly constant symbols
    assert bitstats.symbol_statistics(skew, 2)["balance"] < 0.3
    big = bitstats.symbol_statistics(rng.integers(0, 256, size=(8000, 2)), 256)          # large alphabets: no pairwise statistic
    assert big["pair_nmi"] is None and big["balance"] > 0.97


def test_single_symbol_statistics_and_the_sample_size_limit():
    import bitstats
    rng = np.random.default_rng(2)
    s = bitstats.single_symbol_statistics(rng.integers(0, 8, size=8000), 8)             # uniform over 8 symbols
    assert abs(s["entropy_bits"] - 3.0) < 0.01 and s["distinct"] == 8 and set(s["entropy_by_n"]) == {"1000", "2000", "5000"}
    assert s["entropy_bits_mm"] >= s["entropy_bits"]                                    # the correction only adds
    assert bitstats.single_symbol_statistics(np.full(500, 3), 10)["entropy_bits"] == 0.0
    wide = bitstats.single_symbol_statistics(rng.integers(0, 65536, size=20000), 65536)  # 65536 equally likely symbols
    assert wide["entropy_by_n"]["1000"] <= np.log2(1000) + 1e-9                          # no estimate beats log2 n
    assert wide["entropy_by_n"]["20000"] > wide["entropy_by_n"]["1000"] > 9.0 and wide["entropy_bits"] < 16.0
    assert wide["entropy_bits_mm"] > wide["entropy_bits"]                                # large alphabets: the plug-in is low


def test_several_symbols_are_independent_one_hot_blocks():
    torch.manual_seed(0)
    g = Game("discrete", vocab=6, emit="argmax", balance=0.1, balance_mode="all", n_symbols=3)
    h = torch.randn(16, 512)
    for train in (True, False):
        msg, m = g._emit(g.send_head(h), train)
        assert m.shape == (16, 3, 6) and msg.shape == (16, 128)
        assert torch.allclose(m.sum(-1), torch.ones(16, 3), atol=1e-5)             # exactly one symbol in each block
    assert g.symbols(h).shape == (16, 3) and g.joint_codes(h).shape == (16,) and int(g.joint_codes(h).max()) < 6 ** 3
    assert len(set(g.joint_codes(h).tolist())) <= 16
    h_s = torch.randn(32, 512, requires_grad=True)
    loss, acc = g.loss(h_s, torch.randn(32, 512))
    loss.backward()
    assert h_s.grad.abs().sum() > 0 and 0.0 <= acc.item() <= 1.0
    # one symbol with n_symbols = 1 is the old game: the same shapes and the same message
    torch.manual_seed(0)
    a = Game("discrete", vocab=8, emit="argmax")
    torch.manual_seed(0)
    b = Game("discrete", vocab=8, emit="argmax", n_symbols=1)
    assert torch.equal(a.message(h, sample=False), b.message(h, sample=False)) and a.symbols(h).shape == (16,)
    # the balance loss of a block that every image sends to the same symbol is penalised, block by block
    with torch.no_grad():
        g.send_head.weight.zero_()
        g.send_head.bias.zero_()
        g.send_head.bias[0] = 5.0                                                  # block 0: every image picks symbol 0
    g.balance = 1.0
    h_s, h_r = torch.randn(64, 512), torch.randn(64, 512)
    with_balance, _ = g.loss(h_s, h_r)
    g.balance = 0.0
    plain, _ = g.loss(h_s, h_r)
    assert with_balance.item() - plain.item() > 0.5                                 # V f_0 P_0 / 3 with f_0 = 1, P_0 ~ 0.9


def test_several_symbols_obey_the_summed_rank_bound():
    # n_symbols blocks of V values: the head has n_symbols * V rows and each block's softmax Jacobian kills its own ones
    torch.manual_seed(0)
    assert 1 <= grad_rank(Game("discrete", vocab=3, emit="argmax", n_symbols=2), batch=64) <= 4


def test_clipped_gradient_is_zero_outside_the_unit_box():
    g = Game("continuous", msg_dim=4, quant="clip")
    z = torch.tensor([[0.3, -0.7, 2.5, -3.0]], requires_grad=True)
    msg = g._emit(z, True)[0]
    assert msg.tolist() == [[1.0, -1.0, 1.0, -1.0]]
    msg.backward(torch.ones_like(msg))
    assert z.grad.tolist() == [[1.0, 1.0, 0.0, 0.0]]


def test_crop_only_augmentation_keeps_the_colours():
    from PIL import Image
    import cifar_data
    x = Image.new("RGB", (32, 32), (200, 30, 30))
    a, b = cifar_data.ssl_transform("crop")(x), cifar_data.ssl_transform("crop")(x)
    assert torch.allclose(a, b)                                                    # no jitter, no grayscale: only the crop moves
    assert len(cifar_data.ssl_transform("full").transforms) > len(cifar_data.ssl_transform("crop").transforms)


def test_color_only_augmentation_keeps_the_layout_and_moves_the_colours():
    from PIL import Image
    import cifar_data
    t = cifar_data.ssl_transform("color")
    names = [type(m).__name__ for m in t.transforms]
    assert "RandomResizedCrop" not in names and "RandomApply" in names and "RandomGrayscale" in names       # no crop; jitter and grayscale stay
    # a white left half on black: whichever way the view is drawn, one half is brighter; only the horizontal flip (p = 0.5) swaps them
    x = Image.new("RGB", (32, 32), (0, 0, 0))
    x.paste((255, 255, 255), (0, 0, 16, 32))
    torch.manual_seed(0)
    flips = 0
    for _ in range(60):
        a = t(x)
        left, right = a[:, :, :16].mean().item(), a[:, :, 16:].mean().item()
        assert left != right
        flips += int(left < right)
    assert 15 < flips < 45
    # the colours of a red image do move between two views (jitter with p = 0.8, grayscale with p = 0.2)
    red = Image.new("RGB", (32, 32), (200, 30, 30))
    assert any(not torch.allclose(t(red), t(red)) for _ in range(20))


def test_the_planted_tag_reaches_every_data_set_that_cifar_data_builds():
    import cifar_data
    import tagdata
    from game import MP1_DATA
    tagdata.set_tag(5, 2, True)
    try:
        tr, te = cifar_data.get_eval_datasets("cifar10", MP1_DATA)
        x_te, _ = te[3]
        assert tagdata.read(x_te, 5) == int(tagdata.tag_values(len(te), 1)[3])
        x_tr, _ = tr[7]
        assert tagdata.read(x_tr, 5) == int(tagdata.tag_values(len(tr), 0)[7])
        ssl = cifar_data.get_ssl_dataset("cifar10", MP1_DATA, train=True, aug="full")
        (a, b), _ = ssl[7]
        assert tagdata.read(a, 5) == tagdata.read(b, 5) == tagdata.read(x_tr, 5)         # clean image and both augmented views: one code
    finally:
        tagdata.set_tag(0)
    tr0, _ = cifar_data.get_eval_datasets("cifar10", MP1_DATA)
    assert not isinstance(tr0, tagdata.Tagged)                                          # no tag set: the plain data set, as before


def test_fixed_views_split_the_image_into_luminance_and_colour_differences():
    from game import FixedView
    import data
    mean = torch.tensor(data.CIFAR_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(data.CIFAR_STD).view(1, 3, 1, 1)
    gray = torch.full((2, 3, 32, 32), 0.3)                                   # a gray picture: R = G = B
    x = (gray - mean) / std
    ident = torch.nn.Identity()
    lum, chroma = FixedView(ident, "lum"), FixedView(ident, "chroma")
    assert torch.allclose(chroma(x), torch.zeros_like(x), atol=1e-6)         # no colour: the colour-difference image is zero
    yl = lum(x)
    assert torch.allclose(yl[:, 0], yl[:, 1]) and torch.allclose(yl[:, 0], yl[:, 2])              # luminance repeated on the three channels
    assert torch.allclose(yl[:, 0], torch.full((2, 32, 32), (0.3 - FixedView.MEAN_Y) / FixedView.STD_Y), atol=1e-5)
    red = torch.zeros(1, 3, 32, 32)
    red[:, 0] = 0.8                                                           # a red picture: the luminance is 0.299 * 0.8, R - Y > 0 > G - Y
    c = chroma((red - mean) / std)
    assert (c[:, 0] > 0).all() and (c[:, 1] < 0).all() and (c[:, 2] < 0).all()
    assert abs(float(lum((red - mean) / std)[0, 0, 0, 0]) - (0.299 * 0.8 - FixedView.MEAN_Y) / FixedView.STD_Y) < 1e-5


def test_a_game_with_split_views_trains_and_its_checkpoint_roundtrips():
    from game import Game, build_game
    torch.manual_seed(0)
    cfg = {"mode": "continuous", "vocab": 4, "msg_dim": 16, "tau": 5.0, "temperature": 0.1, "views": "lumchroma"}
    g = Game(cfg["mode"], cfg["vocab"], cfg["msg_dim"], cfg["tau"], cfg["temperature"], views="lumchroma")
    x1, x2 = torch.randn(8, 3, 32, 32), torch.randn(8, 3, 32, 32)
    loss, acc = g(x1, x2)
    loss.backward()
    assert g.sender.backbone.conv1.weight.grad is not None and g.receiver.backbone.conv1.weight.grad is not None
    assert not any(k.endswith(".mean") or k.endswith(".std") for k in g.state_dict())         # the fixed constants are not parameters
    g2 = build_game(cfg)
    g2.load_state_dict(g.state_dict())
    g.eval(), g2.eval()
    assert torch.allclose(g.sender(x1), g2.sender(x1)) and torch.allclose(g.receiver(x2), g2.receiver(x2))
    plain = Game(cfg["mode"], cfg["vocab"], cfg["msg_dim"], cfg["tau"], cfg["temperature"])
    assert not hasattr(plain.sender, "backbone")                                               # rgb: the backbones are not wrapped (old checkpoints load)
    assert not torch.allclose(g.sender.convert(x1), g.receiver.convert(x1))                    # the two agents see different things


def test_k_bit_ceiling_is_stable_for_huge_codebooks():
    # A(2^k, N): 8 codes cannot be told apart for 128 candidates, 2^31 or 2^128 codes can (the old closed form gave 0 at 2^128)
    assert abs(capacity.uniform_bound(8.0, 128) - 8 / 128) < 1e-6
    assert abs(capacity.uniform_bound(2.0 ** 9, 128) - capacity.uniform_bound(512, 128)) < 1e-12
    assert capacity.uniform_bound(2.0 ** 31, 128) > 0.99999
    assert abs(capacity.uniform_bound(2.0 ** 128, 128) - 1.0) < 1e-12


def test_a_seed_fixes_both_backbones():
    torch.manual_seed(0)
    a = Game("discrete", vocab=4)
    torch.manual_seed(0)
    b = Game("continuous")
    for name in ("sender", "receiver"):
        for pa, pb in zip(getattr(a, name).parameters(), getattr(b, name).parameters()):
            assert torch.equal(pa, pb)


# ---------------------------------------------------------------- readouts
def blobs(n, d, k, sep, seed):
    g = torch.Generator().manual_seed(seed)
    centers = torch.randn(k, d, generator=g) * sep
    y = torch.randint(0, k, (n,), generator=g)
    return centers[y] + torch.randn(n, d, generator=g), y


def test_probes_recover_separable_classes():
    x, y = blobs(4000, 20, 4, sep=3.0, seed=0)
    xa, xv, xt = readouts.standardize(x[:2500], x[2500:3000], x[3000:])
    lin, _ = readouts.fit_linear(xa, y[:2500], xv, y[2500:3000], classes=4)
    assert readouts.report(lin(xt), y[3000:], classes=4)["acc"] > 0.95
    assert readouts.knn_acc(x[:3000], y[:3000], x[3000:], y[3000:], classes=4) > 0.95


def test_mlp_beats_linear_on_xor():
    g = torch.Generator().manual_seed(0)
    x = torch.randn(6000, 20, generator=g)
    y = ((x[:, 0] > 0) ^ (x[:, 1] > 0)).long()               # two classes a linear readout cannot separate
    xa, xv, xt = readouts.standardize(x[:4000], x[4000:5000], x[5000:])
    lin, _ = readouts.fit_linear(xa, y[:4000], xv, y[4000:5000], classes=2)
    mlp = readouts.fit_mlp(xa, y[:4000], xv, y[4000:5000], classes=2, hidden=128, epochs=60)
    acc_lin = readouts.report(lin(xt), y[5000:], classes=2)["acc"]
    acc_mlp = readouts.report(mlp(xt), y[5000:], classes=2)["acc"]
    assert acc_lin < 0.6 and acc_mlp > 0.9, (acc_lin, acc_mlp)


def test_effective_rank():
    g = torch.Generator().manual_seed(0)
    iso = torch.randn(5000, 64, generator=g)
    line = torch.randn(5000, 1, generator=g) @ torch.randn(1, 64, generator=g) + 1e-3 * torch.randn(5000, 64, generator=g)
    assert effective_rank(iso)[0] > 60 and effective_rank(line)[0] < 1.1


def test_ridge_r2_recovers_a_linear_target():
    g = torch.Generator().manual_seed(0)
    x = torch.randn(3000, 30, generator=g)
    y = x @ torch.randn(30, 3, generator=g) + 0.1 * torch.randn(3000, 3, generator=g)
    xa, xv, xt = readouts.standardize(x[:2000], x[2000:2500], x[2500:])
    assert readouts.ridge_r2(xa, y[:2000], xv, y[2000:2500], xt, y[2500:]) > 0.99


def test_symbol_readouts_on_a_planted_code():
    g = torch.Generator().manual_seed(0)
    y = torch.randint(0, 10, (6000,), generator=g)
    sym = y.clone()                                          # a symbol that names the class exactly
    out = readouts.symbol_readouts(sym[:5000], y[:5000], sym[5000:], y[5000:], vocab=10)
    assert out["lookup_acc"] == 1.0 and abs(out["nats"] - math.log(10)) < 0.05


def test_short_bit_codes_are_read_as_symbols():
    # readouts.extract turns a k-bit code (k <= 16) into the integer sum_i bit_i 2^i; a code that names the class is recovered
    g = Game("continuous", msg_dim=4, quant="sigmoid", balance=0.01, balance_mode="all")
    with torch.no_grad():
        g.send_head.weight.zero_()
        g.send_head.bias[:] = torch.tensor([1.0, -1.0, 1.0, -1.0])             # bits 1, 0, 1, 0 for every input
    h = torch.randn(7, 512)
    bits = g.codes(h).long()
    code = (bits << torch.arange(4)).sum(1)
    assert code.tolist() == [5] * 7 and g.codes(h).shape == (7, 4)             # 1 + 4
    y = torch.randint(0, 10, (3000,), generator=torch.Generator().manual_seed(0))
    out = readouts.symbol_readouts(y[:2000], y[:2000], y[2000:], y[2000:], vocab=2 ** 4)
    assert out["lookup_acc"] == 1.0 and abs(out["cap_nats"] - math.log(10)) < 1e-9


# ---------------------------------------------------------------- analysis
def test_analysis_runs_on_a_synthetic_sweep():
    import contextlib
    import io
    import json
    import os
    import tempfile

    import analysis

    header = "epoch,loss,train_acc,lr,sec,test_acc,A_V,A_phat,eta,exp_H,used,H_pol,rank_s,rank_r\n"

    def write(root, name, acc, rank, v=None, n=128, seed=0, classes=10):
        d = os.path.join(root, name)
        os.makedirs(d)
        bb = {"linear": {"acc": acc, "ce": 1.2, "nats": 1.1, "wd": 1e-4}, "mlp": {"acc": acc + 0.01, "ce": 1.2, "nats": 1.1},
              "knn": acc - 0.05, "knn_std": acc - 0.04, "eff_rank": rank, "color_r2": 0.8}
        rec = {"sender": bb, "receiver": bb, "seed": seed, "classes": classes}
        if v:
            eff = min(v, 300)
            rec["symbol"] = {"lookup_acc": 0.3, "lookup_ce": 1.9, "nats": 0.4, "cap_nats": capacity.label_cap(v, classes),
                             "exp_H": eff, "used": eff}
            row = "99,1.0,0.3,0.0,10,%f,%f,%f,0.9,%f,%d,2.0,%f,%f\n" % (
                0.5 * capacity.uniform_bound(eff, n), capacity.uniform_bound(v, n), capacity.uniform_bound(eff, n),
                eff, eff, rank, rank)
            with open(os.path.join(d, "metrics.csv"), "w") as f:
                f.write(header + row)
        with open(os.path.join(d, "readouts.json"), "w") as f:
            json.dump(rec, f)

    acc = lambda v: 0.43 + 0.05 * math.log(v)
    with tempfile.TemporaryDirectory() as root:
        for seed in (0, 1, 2):                                                       # the main sweep, three seeds
            write(root, "floor_s%d" % seed, 0.43, 3.0, seed=seed)
            write(root, "cont_s%d" % seed, 0.78, 60.0, seed=seed)
            for v in (4, 10, 32, 128, 512, 2048):
                write(root, "V%d_s%d" % (v, seed), acc(v), 5.0 + math.log(v), v=v, seed=seed)
        for n in (16, 32, 64):                                                       # the N-shift
            for v in (32, 128, 512):
                for seed in ((0, 1) if n == 32 else (0,)):
                    write(root, "V%d_N%d_s%d" % (v, n, seed), acc(v) - 0.01, 6.0, v=v, n=n, seed=seed)
        for k in (3, 9, 31):                                                         # the rank-matched control
            write(root, "contk%d_s0" % k, 0.5 + 0.01 * k, 4.0 + k)
        for k in (3, 9, 31, 128):                                                    # the quantised-message control
            for seed in (0, 1):
                write(root, "quantk%d_s%d" % (k, seed), 0.45 + 0.02 * math.log(k), 4.0 + k / 4, v=2 ** k, seed=seed)
                if k != 31:
                    write(root, "sigk%d_s%d" % (k, seed), 0.44 + 0.02 * math.log(k), 4.0 + k / 4, v=2 ** k, seed=seed)
        for name, k in (("bigV65536_s0", 16), ("msym2x256_s0", 16), ("msym4x16_s0", 16), ("sigk16_s0", 16)):   # message format
            write(root, name, 0.70 + 0.004 * k, 6.0, v=2 ** k)
        write(root, "clipk128_s0", 0.72, 20.0, v=2 ** 128)
        for name in ("crop_cont_s0", "crop_V4_s0", "crop_V128_s0", "crop_V2048_s0", "crop_sigk128_s0"):         # augmentation
            write(root, name, 0.5, 6.0, v=2 ** 7 if "V" in name else None)
        write(root, "sigk128_nobal_s0", 0.7, 30.0, v=2 ** 128)                       # the other two cells of the 2 x 2
        write(root, "quantk128_bal_s0", 0.71, 31.0, v=2 ** 128)
        for k in (3, 9, 31):                                                         # the unquantised partners of seed 1
            write(root, "contk%d_s1" % k, 0.5 + 0.01 * k, 4.0 + k, seed=1)
        for arm, v in (("nobal", 4), ("mlp", 4), ("relaxed", 128), ("relaxedbal", 2048), ("e200", 32)):
            write(root, "V%d_%s_s0" % (v, arm), acc(v) + 0.02, 9.0, v=v)
        write(root, "V128_bal0.03_s0", acc(128), 9.0, v=128)
        write(root, "cont_e200_s0", 0.8, 62.0)
        write(root, "c100_floor_s0", 0.12, 3.0, classes=100)                         # CIFAR-100
        write(root, "c100_cont_s0", 0.45, 60.0, classes=100)
        for v in (32, 128, 512, 2048):
            write(root, "c100_V%d_s0" % v, 0.12 + 0.03 * math.log(v), 8.0, v=v, classes=100)
        with contextlib.redirect_stdout(io.StringIO()) as out:
            analysis.main(root)
        text = out.getvalue()
        for name in ("results.csv", "fig1_readouts.png", "fig2_geometry.png", "fig3_information.png",
                     "fig4_capacity.png", "fig5_nshift.png", "fig6_arms.png", "fig7_quant.png", "fig8_msym.png", "fig9_aug.png"):
            assert os.path.exists(os.path.join(root, "analysis", name)), name
        assert os.path.exists(os.path.join(root, "analysis_c100", "results.csv"))
        for needle in ("V50", "keep rising past V = 10", "Pearson R^2", "N-shift", "mean absolute error",
                       "Ablation arms", "Rank-matched control", "Bit-message controls", "Message format", "Augmentation x capacity",
                       "relaxed", "CIFAR100",
                       "up to C = 10", "up to C = 100"):
            assert needle in text, needle
        assert analysis.parse_name("V128_bal0.003_s1")["w"] == 0.003 and analysis.parse_name("c100_V32_s0")["dataset"] == "cifar100"
        assert analysis.parse_name("something_else") is None
        assert analysis.parse_name("quantk9_s1")["k"] == 9 and analysis.parse_name("quantk9_s1")["kind"] == "quantk"
        assert analysis.parse_name("bigV65536_s0")["kind"] == "bigV" and analysis.parse_name("bigV65536_s0")["V"] == 65536
        p = analysis.parse_name("msym4x256_s1")
        assert p["kind"] == "msym" and p["m"] == 4 and p["V"] == 256 and p["seed"] == 1
        assert analysis.parse_name("clipk128_s0")["kind"] == "clipk" and analysis.parse_name("crop_V4_s1")["kind"] == "crop_V"
        assert analysis.parse_name("crop_sigk128_s0")["aug"] == "crop" and analysis.parse_name("V4_s0")["aug"] == "full"
        assert analysis.parse_name("sigk128_s0")["kind"] == "sigk" and analysis.parse_name("sigk128_s0")["k"] == 128
        assert analysis.parse_name("sigk128_nobal_s1")["kind"] == "signobal" and analysis.parse_name("quantk9_bal_s0")["kind"] == "quantbal"


if __name__ == "__main__":
    torch.set_num_threads(4)
    failed = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print("ok    ", name)
            except Exception as e:                           # report every failure, not just the first
                failed += 1
                print("FAILED", name, "->", repr(e))
    print("all tests passed" if not failed else "%d test(s) failed" % failed)
    raise SystemExit(1 if failed else 0)

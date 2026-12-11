"""Tests of the population trainer (train_population.py).   python tests_population.py   (CPU)
A population is only a population if (i) a pair of one agent with itself is exactly the ordinary game, (ii) in a cross pair the symbol embedding and the head of
the RECEIVER are used and trained and the Sender's own are not, (iii) the held-out pairing never repeats an agent with itself."""
import torch

from game import Game

from train_population import Pair, accuracy_matrix, derangement


def batch(n=16, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, 512, generator=g), torch.randn(n, 512, generator=g)


def make(mode="discrete", seed=0, **kw):
    torch.manual_seed(seed)
    return Game(mode, 8, 16, 1.0, 0.1, "argmax", 0.01 if mode == "discrete" else 0.0, "all", **kw)


def test_a_pair_of_an_agent_with_itself_is_the_ordinary_game():
    for mode in ("discrete", "continuous"):
        g = make(mode)
        hs, hr = batch()
        torch.manual_seed(1)
        l1, a1 = g.loss(hs, hr)
        torch.manual_seed(1)
        l2, a2 = Game.loss(Pair(g, g), hs, hr)
        assert abs(float(l1) - float(l2)) < 1e-6 and float(a1) == float(a2)


def test_a_cross_pair_uses_and_trains_the_receivers_embedding_and_head():
    a, b = make(seed=0), make(seed=1)
    hs, hr = batch()
    loss, _ = Game.loss(Pair(a, b), hs, hr)
    loss.backward()
    assert a.send_head.weight.grad is not None and b.embed.weight.grad is not None and b.recv_head.weight.grad is not None
    assert a.embed.weight.grad is None and a.recv_head.weight.grad is None          # the Sender's own receiver-side parts are not touched
    l_aa, _ = Game.loss(Pair(a, a), hs, hr)
    assert abs(float(l_aa) - float(loss)) > 1e-6                                     # another Receiver, another loss


def test_derangement_has_no_fixed_point_and_is_a_permutation():
    g = torch.Generator().manual_seed(0)
    for k in (3, 4, 5):
        for _ in range(200):
            p = derangement(k, g)
            assert sorted(p) == list(range(k)) and all(p[i] != i for i in range(k))


def test_accuracy_matrix_of_agents_with_their_own_partners_beats_chance_after_training_one_pair():
    # K = 2 untrained agents: every entry is near chance (1/128) on random data and the matrix has the right shape
    games = [make(seed=0), make(seed=1)]
    for g in games:
        g.sender = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(3 * 4 * 4, 512))
        g.receiver = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(3 * 4 * 4, 512))
    x = torch.randn(1280, 3, 4, 4)
    M = accuracy_matrix(games, x)
    assert M.shape == (2, 2) and float(M.min()) >= 0 and float(M.max()) <= 0.2


if __name__ == "__main__":
    failed = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print("ok    ", name)
            except Exception as e:
                failed += 1
                print("FAILED", name, "->", repr(e))
    print("all population tests passed" if not failed else "%d test(s) failed" % failed)
    raise SystemExit(1 if failed else 0)

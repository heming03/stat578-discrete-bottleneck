"""Tests of the ladder from SimCLR to the referential game (train_simclr.py, block L).   python tests_ladder.py   (CPU)
The point of the ladder is that each rung changes ONE thing, so the last rung must be the continuous game itself: with separate encoders,
linear heads, the one-sided loss and temperature 0.1, SimCLRBits gives the same loss as Game('continuous') on the same weights and inputs."""
import torch
import torch.nn.functional as F

from game import Game                       # first: it puts Mini-Project 1 on the path

from methods import nt_xent
from train_simclr import SimCLRBits


def batch(n=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, 3, 32, 32, generator=g), torch.randn(n, 3, 32, 32, generator=g)


def test_the_last_rung_is_the_continuous_game():
    torch.manual_seed(0)
    m = SimCLRBits(128, 0.1, 0, "sign", separate=True, head="linear", loss="onesided")
    g = Game("continuous", 4, 128, 5.0, 0.1)
    g.sender.load_state_dict(m.encoder.state_dict())
    g.receiver.load_state_dict(m.encoder2.state_dict())
    g.send_head.load_state_dict(m.projector.state_dict())
    g.recv_head.load_state_dict(m.projector2.state_dict())
    x1, x2 = batch()
    m.train(), g.train()
    loss_m = m(x1, x2)
    loss_g, acc = g(x1, x2)
    assert abs(float(loss_m) - float(loss_g)) < 1e-4, (float(loss_m), float(loss_g))


def test_the_default_is_still_mini_project_1_simclr():
    torch.manual_seed(0)
    m = SimCLRBits(128, 0.5)
    x1, x2 = batch(8, 1)
    m.train()
    expected = nt_xent(m.projector(m.encoder(x1)), m.projector(m.encoder(x2)), 0.5)
    assert abs(float(m(x1, x2)) - float(expected)) < 1e-5
    assert not m.separate and not hasattr(m, "encoder2")


def test_separate_encoders_are_two_networks_and_the_views_use_their_own():
    m = SimCLRBits(128, 0.1, separate=True, head="linear", loss="onesided")
    n1 = sum(p.numel() for p in m.encoder.parameters())
    assert sum(p.numel() for p in m.parameters()) > 2 * n1
    assert all(a is not b for a, b in zip(m.encoder.parameters(), m.encoder2.parameters()))
    x1, _ = batch(4, 2)
    m.train()
    assert not torch.allclose(m.embed(x1, 0), m.embed(x1, 1))                       # same image, two networks: two embeddings
    ms = SimCLRBits(128, 0.5)
    assert torch.allclose(ms.embed(x1, 0), ms.embed(x1, 1))                          # shared: one network, the view index does not matter


def test_one_sided_loss_is_the_row_cross_entropy_of_the_cosine_scores():
    m = SimCLRBits(128, 0.1, separate=True, head="linear", loss="onesided")
    x1, x2 = batch(6, 3)
    m.train()
    z1, z2 = m.embed(x1, 0), m.embed(x2, 1)
    scores = F.normalize(z1, dim=-1) @ F.normalize(z2, dim=-1).T / 0.1
    assert abs(float(m(x1, x2)) - float(F.cross_entropy(scores, torch.arange(6)))) < 1e-4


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
    print("all ladder tests passed" if not failed else "%d test(s) failed" % failed)
    raise SystemExit(1 if failed else 0)
